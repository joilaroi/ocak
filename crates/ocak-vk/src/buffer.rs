//! Device memory: buffer allocation and `Buffer`.
use crate::*;
use ash::{vk, Device};
use std::sync::atomic::Ordering;
use std::sync::Arc;

/// Memory type for `flags`, preferring one without unrequested DEVICE_LOCAL / HOST_VISIBLE bits:
/// with ReBAR (or on APUs) the first type that merely *contains* HOST_VISIBLE can be
/// DEVICE_LOCAL VRAM, which would put "spill to system RAM" buffers (GTT KV cache, offloaded MoE
/// experts, staging) back into VRAM, and plain device buffers should not use up the BAR window.
pub(crate) unsafe fn find_mem_type(mp: &vk::PhysicalDeviceMemoryProperties, type_bits: u32, flags: vk::MemoryPropertyFlags) -> Option<u32> {
    let avoid = (vk::MemoryPropertyFlags::DEVICE_LOCAL | vk::MemoryPropertyFlags::HOST_VISIBLE) & !flags;
    let ok = |i: u32| (type_bits & (1 << i)) != 0 && mp.memory_types[i as usize].property_flags.contains(flags);
    (0..mp.memory_type_count)
        .find(|&i| ok(i) && !mp.memory_types[i as usize].property_flags.intersects(avoid))
        .or_else(|| (0..mp.memory_type_count).find(|&i| ok(i)))
}

pub(crate) unsafe fn alloc_raw_buffer(
    dev: &Device,
    mp: &vk::PhysicalDeviceMemoryProperties,
    size: u64,
    usage: vk::BufferUsageFlags,
    flags: vk::MemoryPropertyFlags,
    families: &[u32],
) -> Result<(vk::Buffer, vk::DeviceMemory), VkError> {
    let (b, m, _) = alloc_tracked(dev, mp, size, usage, flags, families, None)?;
    Ok((b, m))
}

pub(crate) unsafe fn alloc_tracked(
    dev: &Device,
    mp: &vk::PhysicalDeviceMemoryProperties,
    size: u64,
    usage: vk::BufferUsageFlags,
    flags: vk::MemoryPropertyFlags,
    families: &[u32],
    owner: Option<&VkContext>,
) -> Result<(vk::Buffer, vk::DeviceMemory, Option<(usize, u64)>), VkError> {
    // 16 bytes of tail padding: shaders read packed bytes as 32-bit words and may touch the word
    // after the last byte they use (e.g. `bytes4` in dequant_i8.glsl at the end of a tensor).
    // Descriptors bind WHOLE_SIZE, so the padding is in range.
    // Buffers the copy queue may touch are shared by both queue families (no ownership transfers).
    let ci = vk::BufferCreateInfo::default().size(size.checked_add(16).ok_or(VkError::InvalidCopy("buffer padding overflow"))?).usage(usage);
    let ci = if families.len() >= 2 {
        ci.sharing_mode(vk::SharingMode::CONCURRENT).queue_family_indices(families)
    } else {
        ci.sharing_mode(vk::SharingMode::EXCLUSIVE)
    };
    // Even an optional allocation whose caller only needs an Option must latch
    // device loss at the point of failure. No queue lock or wait in this path.
    let record = |e| owner.map_or_else(|| VkError::Vk(e), |ctx| ctx.submit_error(e));
    let buf = dev.create_buffer(&ci, None).map_err(record)?;
    let req = dev.get_buffer_memory_requirements(buf);
    let Some(mem_type) = find_mem_type(mp, req.memory_type_bits, flags) else {
        dev.destroy_buffer(buf, None);
        return Err(VkError::NoMemoryType);
    };
    let heap = mp.memory_types[mem_type as usize].heap_index as usize;
    // Keep an in-flight marker until allocation and bind (or cleanup)
    // return. No transition mutex is held across vkAllocateMemory.
    let _pending = match owner.map(|ctx| ctx.debit_transition(heap, req.size)).transpose() {
        Ok(pending) => pending,
        Err(e) => {
            dev.destroy_buffer(buf, None);
            eprintln!("polaris op=admission heap={heap} logical={size} req.size={} error={e:?}", req.size);
            return Err(e);
        }
    };
    // Out-of-memory here is routine (VRAM -> GTT fallback), so release the buffer on failure.
    let mem = match dev.allocate_memory(
        &vk::MemoryAllocateInfo::default()
            .allocation_size(req.size)
            .memory_type_index(mem_type),
        None,
    ) {
        Ok(m) => m,
        Err(e) => {
            dev.destroy_buffer(buf, None);
            eprintln!("polaris op=alloc heap={heap} logical={size} req.size={} error={e:?}", req.size);
            return Err(record(e));
        }
    };
    if let Err(e) = dev.bind_buffer_memory(buf, mem, 0) {
        dev.destroy_buffer(buf, None);
        dev.free_memory(mem, None);
        eprintln!("polaris op=bind heap={heap} logical={size} req.size={} error={e:?}", req.size);
        return Err(record(e));
    }
    Ok((buf, mem, Some((heap, req.size))))
}

pub struct Buffer {
    pub(crate) ctx: Arc<VkContext>,
    pub(crate) buf: vk::Buffer,
    pub(crate) mem: vk::DeviceMemory,
    pub(crate) size: u64,
    pub(crate) allocation: Option<(usize, u64)>,
}

impl Buffer {
    /// Actual selected heap and VkMemoryRequirements::size. Borrowed handles carry no charge.
    pub fn allocation_on(&self, owner: &VkContext) -> Option<(usize, u64)> {
        if std::ptr::eq(self.ctx.as_ref(), owner) { self.allocation } else { None }
    }

    pub fn size(&self) -> u64 {
        self.size
    }
}

/// See `VkContext::create_shared_buffer`. Whoever uses `bytes` / `bytes_mut` makes sure the GPU is not writing (or, for
/// `bytes_mut`, using) that memory at the time.
pub struct SharedBuffer {
    pub(crate) buf: Arc<Buffer>,
    pub(crate) ptr: *mut u8,
    pub(crate) len: usize,
}

// SAFETY: the mapping lives as long as `buf` and is plain memory; access is coordinated by the callers.
unsafe impl Send for SharedBuffer {}
unsafe impl Sync for SharedBuffer {}

impl SharedBuffer {
    // Public replacement of the owning Arc would leave ptr dangling.
    pub fn buffer(&self) -> &Arc<Buffer> { &self.buf }
    pub fn into_buffer(self) -> Arc<Buffer> { self.buf }

    pub fn bytes(&self) -> &[u8] {
        // SAFETY: mapped for `len` bytes while `buf` lives.
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }
    /// The 32-bit word at `off`, read only after host visibility and completion.
    pub fn word(&self, off: usize) -> u32 {
        assert!(off.checked_add(4).is_some_and(|end| end <= self.len) && off.is_multiple_of(4));
        // SAFETY: in range and aligned; AtomicU32 has u32's layout.
        unsafe { &*(self.ptr.add(off) as *const std::sync::atomic::AtomicU32) }.load(Ordering::Acquire)
    }
    pub fn bytes_mut(&mut self) -> &mut [u8] {
        // SAFETY: as above, and `&mut self` keeps other CPU users out.
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
    }
}

// A recorder may embed raw handles long before submit. Buffer::drop must
// never acquire exec (the calling thread can already own it). The recorder
// closes its lifetime only after both queues have settled. Uploads outside
// a recording pin the exact destination of each staging half independently.
#[derive(Default)]
pub(crate) struct Lifetimes {
    pub(crate) recording: bool,
    pub(crate) upload: [Option<vk::Buffer>; 2],
    pub(crate) deferred: Vec<(vk::Buffer, vk::DeviceMemory)>,
}

impl Lifetimes {
    fn pinned(&self, buf: vk::Buffer) -> bool {
        self.recording || self.upload.contains(&Some(buf))
    }

    fn collect(&mut self, uncertain: bool) -> Vec<(vk::Buffer, vk::DeviceMemory)> {
        if uncertain || self.recording || self.deferred.is_empty() { return Vec::new(); }
        if self.upload == [None; 2] { return std::mem::take(&mut self.deferred); }
        let mut ready = Vec::new();
        let mut i = 0;
        while i < self.deferred.len() {
            if self.pinned(self.deferred[i].0) { i += 1; }
            else { ready.push(self.deferred.swap_remove(i)); }
        }
        ready
    }
}

impl VkContext {
    pub(crate) fn update_lifetimes(&self, change: impl FnOnce(&mut Lifetimes)) {
        let ready = {
            let mut life = self.lifetimes.lock().unwrap_or_else(|e| e.into_inner());
            change(&mut life);
            life.collect(self.health.load(Ordering::Acquire) == crate::copyq::UNCERTAIN)
        };
        // Do not call into the driver under the lifetime lock.
        for (buf, mem) in ready {
            unsafe {
                self.device.destroy_buffer(buf, None);
                self.device.free_memory(mem, None);
            }
        }
    }
}

impl Drop for Buffer {
    fn drop(&mut self) {
        self.ctx.frees.fetch_add(1, Ordering::Release);
        let mut life = self.ctx.lifetimes.lock().unwrap_or_else(|e| e.into_inner());
        if life.pinned(self.buf) || self.ctx.health.load(Ordering::Acquire) == crate::copyq::UNCERTAIN {
            life.deferred.push((self.buf, self.mem));
            return;
        }
        drop(life);
        unsafe {
            self.ctx.device.destroy_buffer(self.buf, None);
            self.ctx.device.free_memory(self.mem, None);
        }
    }
}

#[test]
fn pe_recording_and_two_upload_halves_pin_independently() {
    use ash::vk::Handle;
    let a = vk::Buffer::from_raw(1);
    let b = vk::Buffer::from_raw(2);
    let mut l = Lifetimes { recording:true, upload:[Some(a), Some(a)], ..Default::default() };
    l.deferred.extend([(a,vk::DeviceMemory::null()),(b,vk::DeviceMemory::null())]);
    assert!(l.collect(false).is_empty());
    l.recording = false;
    l.upload[0] = None;
    assert_eq!(l.collect(false), [(b,vk::DeviceMemory::null())]);
    l.upload[1] = None;
    assert!(l.collect(true).is_empty());
    assert_eq!(l.collect(false), [(a,vk::DeviceMemory::null())]);
    assert!(l.collect(false).is_empty());
}
