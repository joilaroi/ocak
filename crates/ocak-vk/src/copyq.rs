//! Second (async compute) queue for bulk copies that run alongside the main queue's work, ordered against it with
//! two timeline semaphores: `copy` counts finished copy submissions, `main` counts the points main-queue submissions
//! signal (`Recorder::consume_stage`).

use crate::*;
use ash::vk;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;

pub(crate) struct CopyQueue {
    pub(crate) queue: vk::Queue,
    pub(crate) family: u32,
    pool: vk::CommandPool,
    /// Command buffers with the fence of their last submission.
    ring: Mutex<Vec<(vk::CommandBuffer, vk::Fence, bool)>>,
    pub(crate) copy_sem: vk::Semaphore,
    pub(crate) main_sem: vk::Semaphore,
    copy_val: AtomicU64,
    /// Highest main point handed to a main-queue submission (what the queue itself will still signal).
    pub(crate) main_submitted: AtomicU64,
}

/// Queue family for the copy queue: a compute-capable family other than the main one, unless
/// `OCAK_VK_COPY_QUEUE=0`.
pub(crate) fn pick_copy_family(qfs: &[vk::QueueFamilyProperties], main: u32) -> Option<u32> {
    if std::env::var("OCAK_VK_COPY_QUEUE").is_ok_and(|v| v == "0") {
        return None;
    }
    qfs.iter()
        .enumerate()
        .find(|&(i, q)| i as u32 != main && q.queue_count > 0 && q.queue_flags.contains(vk::QueueFlags::COMPUTE))
        .map(|(i, _)| i as u32)
}

fn copyq_groups() -> u32 {
    static V: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        std::env::var("OCAK_COPYQ_GROUPS")
            .ok()
            .and_then(|v| v.parse::<u32>().ok())
            .unwrap_or(3)
    })
}

impl CopyQueue {
    pub(crate) unsafe fn new(device: &ash::Device, family: u32) -> Result<Self, VkError> {
        let queue = device.get_device_queue(family, 0);
        let pool = device.create_command_pool(
            &vk::CommandPoolCreateInfo::default()
                .queue_family_index(family)
                .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
            None,
        )?;
        let mk_sem = || {
            let mut ti = vk::SemaphoreTypeCreateInfo::default()
                .semaphore_type(vk::SemaphoreType::TIMELINE)
                .initial_value(0);
            device.create_semaphore(&vk::SemaphoreCreateInfo::default().push_next(&mut ti), None)
        };
        let copy_sem = mk_sem()?;
        let main_sem = mk_sem()?;
        Ok(Self {
            queue,
            family,
            pool,
            ring: Mutex::new(Vec::new()),
            copy_sem,
            main_sem,
            copy_val: AtomicU64::new(0),
            main_submitted: AtomicU64::new(0),
        })
    }

    pub(crate) unsafe fn destroy(&self, device: &ash::Device) {
        let ring = self.ring.lock().unwrap_or_else(|e| e.into_inner());
        for &(_, f, _) in ring.iter() {
            device.destroy_fence(f, None);
        }
        device.destroy_command_pool(self.pool, None);
        device.destroy_semaphore(self.copy_sem, None);
        device.destroy_semaphore(self.main_sem, None);
    }
}

const RETIRED: u8 = 1;
pub(crate) const UNCERTAIN: u8 = 2;
const LOST: u8 = 3;

// Failure identity is immutable. Resource disposition can still escalate.
#[derive(Clone, Copy, Debug)]
enum Failure {
    Numeric(u32),
    Queue(vk::Result),
    Lost,
    Cache,
}

#[derive(Default)]
pub(crate) struct Health {
    state: std::sync::atomic::AtomicU8,
    first: std::sync::OnceLock<Failure>,
    cleanup: std::sync::OnceLock<vk::Result>,
}

impl Health {
    pub(crate) fn load(&self, order: Ordering) -> u8 { self.state.load(order) }

    fn remember(&self, cause: Failure, state: u8, idle: Option<vk::Result>) -> VkError {
        let _ = self.first.set(cause);
        if let Some(e) = idle { let _ = self.cleanup.set(e); }
        self.state.fetch_max(state, Ordering::AcqRel);
        self.error()
    }

    fn error(&self) -> VkError {
        let idle = self.cleanup.get().copied();
        match self.first.get().expect("cause precedes retirement") {
            Failure::Numeric(bits) => VkError::Numerical(*bits, idle),
            Failure::Queue(e) => VkError::Retired(*e, idle),
            Failure::Lost => VkError::Vk(vk::Result::ERROR_DEVICE_LOST),
            Failure::Cache => VkError::Load(format!("vulkan context retired: incomplete expert cache fill, cleanup {idle:?}")),
        }
    }

    fn check(&self) -> Result<(), VkError> {
        if self.load(Ordering::Acquire) == 0 { Ok(()) } else { Err(self.error()) }
    }
}

#[test]
fn pe_retirement_is_sticky() {
    let h = Health::default();
    let loss = vk::Result::ERROR_DEVICE_LOST;
    h.check().unwrap();
    h.remember(Failure::Numeric(17), UNCERTAIN, Some(vk::Result::TIMEOUT));
    assert_eq!(h.load(Ordering::Acquire), UNCERTAIN);
    h.remember(Failure::Lost, LOST, Some(loss));
    assert_eq!(h.load(Ordering::Acquire), LOST);
    assert!(matches!(h.check(), Err(VkError::Numerical(17, Some(vk::Result::TIMEOUT)))));
    for cause in [Failure::Queue(vk::Result::TIMEOUT), Failure::Lost] {
        let h = Health::default();
        let initial = h.remember(cause, RETIRED, None).to_string();
        h.remember(Failure::Numeric(3), RETIRED, None);
        assert_eq!(initial, h.check().unwrap_err().to_string());
    }
}

impl VkContext {
    pub(crate) fn numerical_failure(&self, bits: u32) -> VkError {
        self.settle_locked(Failure::Numeric(bits))
    }

    pub fn check_health(&self) -> Result<(), VkError> { self.health.check() }

    pub(crate) fn submit_error(&self, e: vk::Result) -> VkError {
        if e == vk::Result::ERROR_DEVICE_LOST {
            return self.health.remember(Failure::Lost, LOST, None);
        }
        VkError::Vk(e)
    }

    pub(crate) fn retire_locked(&self, cause: vk::Result) -> VkError {
        if cause == vk::Result::ERROR_DEVICE_LOST { return self.submit_error(cause); }
        self.settle_locked(Failure::Queue(cause))
    }

    #[doc(hidden)]
    pub fn reject_cache_error(&self, cause: VkError) {
        eprintln!("polaris: cache creation failed: {cause}");
        let _exec = self.exec.lock().unwrap_or_else(|e| e.into_inner());
        if let VkError::Vk(code) = cause { let _ = self.retire_locked(code); }
        else { self.incomplete_cache_locked(); }
    }

    pub(crate) fn incomplete_cache_locked(&self) {
        if self.health.check().is_ok() { let _ = self.settle_locked(Failure::Cache); }
    }

    fn settle_locked(&self, cause: Failure) -> VkError {
        let _ = self.health.first.set(cause);
        let idle = unsafe { self.device.device_wait_idle() }.err();
        let state = match idle {
            None => RETIRED,
            Some(vk::Result::ERROR_DEVICE_LOST) => LOST,
            Some(_) => UNCERTAIN,
        };
        if state == UNCERTAIN { self.hold_admission(); }
        self.health.remember(cause, state, idle)
    }

    pub fn drain_failed_work(&self) -> Result<(), VkError> {
        let _exec = self.exec.lock().unwrap_or_else(|e| e.into_inner());
        self.check_health()?;
        unsafe { self.device.device_wait_idle() }.map_err(|e| self.retire_locked(e))
    }

    /// Whether `copy_async` runs copies on a queue of their own (else there is none and it must not be used).
    pub fn has_copy_queue(&self) -> bool {
        self.copyq.is_some()
    }

    /// Standalone clients cannot escape with a raw queue ticket.
    pub fn copy_and_wait(&self, copies: &[(&Buffer, &Buffer, u64)], groups: Option<u32>) -> Result<(), VkError> {
        let mut exec = self.exec.lock().unwrap_or_else(|e| e.into_inner());
        self.drain_async(&mut exec)?;
        let point = self.copy_async_groups(copies, 0, groups.unwrap_or_else(copyq_groups))?;
        self.wait_copy(point)
    }

    pub(crate) fn wait_copy(&self, value: u64) -> Result<(), VkError> {
        let q = self.copyq.as_ref().ok_or(VkError::InvalidCopy("queue unavailable"))?;
        if value > q.copy_val.load(Ordering::Acquire) { return Err(VkError::InvalidCopy("unknown point")); }
        self.check_health()?;
        let sems = [q.copy_sem];
        let vals = [value];
        unsafe {
            self.device
                .wait_semaphores(&vk::SemaphoreWaitInfo::default().semaphores(&sems).values(&vals), u64::MAX).map_err(|e| self.retire_locked(e))?;
        }
        Ok(())
    }

    /// Submits `copies` (src, dst, bytes; offset 0) on the copy queue once main sync point `wait_main` is reached (0:
    /// right away). Returns the copy point a main-queue submission waits for (`consume_stage`).
    pub(crate) fn copy_async(&self, copies: &[(&Buffer, &Buffer, u64)], wait_main: u64) -> Result<u64, VkError> {
        self.copy_async_groups(copies, wait_main, copyq_groups())
    }

    /// `copy_async` with the shader copy's workgroup count given (0 = driver copy). `ocak hw --measure` uses it to
    /// time host-memory reads at full width, which is the rate kernels reading host-resident weights get.
    fn copy_async_groups(&self, copies: &[(&Buffer, &Buffer, u64)], wait_main: u64, groups: u32) -> Result<u64, VkError> {
        let q = self.copyq.as_ref().ok_or(VkError::InvalidCopy("no copy queue"))?;
        self.check_health()?;
        if wait_main > q.main_submitted.load(Ordering::Acquire) || copies.is_empty() {
            return Err(VkError::InvalidCopy("empty batch or unsubmitted wait"));
        }
        for (i, &(s, d, n)) in copies.iter().enumerate() {
            if !std::ptr::eq(self, s.ctx.as_ref()) || !std::ptr::eq(self, d.ctx.as_ref())
                || n == 0 || n > s.size().min(d.size()) || n % 4 != 0 {
                return Err(VkError::InvalidCopy("context or extent"));
            }
            if copies.iter().enumerate().any(|(j, &(source, dst, _))| {
                source.buf == d.buf || (i != j && dst.buf == d.buf)
            }) { return Err(VkError::InvalidCopy("aliased staging buffers")); }
        }
        let dev = &self.device;
        unsafe {
            let mut ring = q.ring.lock().unwrap_or_else(|e| e.into_inner());
            let mut free = None;
            for (i, &(_, f, busy)) in ring.iter().enumerate() {
                if !busy || dev.get_fence_status(f).map_err(|e| self.retire_locked(e))? {
                    free = Some(i);
                    break;
                }
            }
            let index = match free {
                Some(i) => {
                    let (c, f, busy) = ring[i];
                    if busy {
                        dev.reset_fences(&[f]).map_err(|e| self.retire_locked(e))?;
                        ring[i].2 = false;
                    }
                    dev.reset_command_buffer(c, vk::CommandBufferResetFlags::empty())?;
                    i
                }
                None => {
                    let c = dev.allocate_command_buffers(
                        &vk::CommandBufferAllocateInfo::default()
                            .command_pool(q.pool)
                            .level(vk::CommandBufferLevel::PRIMARY)
                            .command_buffer_count(1),
                    )?[0];
                    let f = match dev.create_fence(&vk::FenceCreateInfo::default(), None) {
                        Ok(f) => f,
                        Err(err) => {
                            dev.free_command_buffers(q.pool, &[c]);
                            return Err(err.into());
                        }
                    };
                    ring.push((c, f, false));
                    ring.len() - 1
                }
            };
            let (cmd, fence, _) = ring[index];
            dev.begin_command_buffer(
                cmd,
                &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )?;
            // Copies run as a strided shader on a few workgroups (`OCAK_COPYQ_GROUPS`, default 3; 0 = driver copy). At
            // full PCIe speed (driver copy or 8+ workgroups: ~28 GB/s on an RX 6700 XT) the host reads slow the main
            // queue's kernels about as much as the overlap saves; 3 workgroups (~14 GB/s) keep pace with a 1024-token
            // prefill chunk's compute and leave it mostly alone (Qwen4 2K-token prefill 653 -> 841 tok/s).
            for &(s, d, n) in copies {
                if n == 0 {
                    continue;
                }
                match &self.push_desc {
                    Some(pd) if groups > 0 && groups <= self.copy_limits.0 && n % 16 == 0 && n <= self.copy_limits.1 => {
                        let pipe = &self.pipelines.copy_v4;
                        dev.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pipe.pipeline);
                        let infos = [
                            vk::DescriptorBufferInfo::default().buffer(s.buf).offset(0).range(n),
                            vk::DescriptorBufferInfo::default().buffer(d.buf).offset(0).range(n),
                        ];
                        let writes = [
                            vk::WriteDescriptorSet::default()
                                .dst_binding(0)
                                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                                .buffer_info(std::slice::from_ref(&infos[0])),
                            vk::WriteDescriptorSet::default()
                                .dst_binding(1)
                                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                                .buffer_info(std::slice::from_ref(&infos[1])),
                        ];
                        pd.cmd_push_descriptor_set(cmd, vk::PipelineBindPoint::COMPUTE, pipe.layout, 0, &writes);
                        let pc = [0u32, 0, (n / 16) as u32];
                        dev.cmd_push_constants(cmd, pipe.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::cast_slice(&pc));
                        dev.cmd_dispatch(cmd, groups, 1, 1);
                    }
                    _ => dev.cmd_copy_buffer(cmd, s.buf, d.buf, &[vk::BufferCopy::default().size(n)]),
                }
            }
            dev.end_command_buffer(cmd)?;
            let val = q.copy_val.load(Ordering::Relaxed).checked_add(1)
                .ok_or(VkError::InvalidCopy("timeline exhausted"))?;
            let waits = [q.main_sem];
            let wait_vals = [wait_main];
            let wait_stages = [vk::PipelineStageFlags::ALL_COMMANDS];
            let sigs = [q.copy_sem];
            let sig_vals = [val];
            let n_wait = usize::from(wait_main > 0);
            let mut ts = vk::TimelineSemaphoreSubmitInfo::default()
                .wait_semaphore_values(&wait_vals[..n_wait])
                .signal_semaphore_values(&sig_vals);
            let bufs = [cmd];
            let si = vk::SubmitInfo::default()
                .wait_semaphores(&waits[..n_wait])
                .wait_dst_stage_mask(&wait_stages[..n_wait])
                .command_buffers(&bufs)
                .signal_semaphores(&sigs)
                .push_next(&mut ts);
            dev.queue_submit(q.queue, &[si], fence).map_err(|e| self.submit_error(e))?;
            ring[index].2 = true;
            q.copy_val.store(val, Ordering::Release);
            Ok(val)
        }
    }
}
