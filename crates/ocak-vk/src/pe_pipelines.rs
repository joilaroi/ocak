// Adapted from Claude PE-AUD-02, test-only CPU dispatch stubs.
// Harness de auditoria adaptado. Executa Pipelines::create real com um
// ash::Device cujas funções são stubs em CPU: sem driver, sem GPU, sem dispositivo.
use super::*;
use ash::vk::{self, Handle};
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};
use std::ffi::{c_void, CStr};

static SEEN: Mutex<Vec<Vec<u8>>> = Mutex::new(Vec::new());
static N: AtomicU64 = AtomicU64::new(1);
fn h() -> u64 { N.fetch_add(1, Ordering::Relaxed) }

unsafe extern "system" fn csm(_: vk::Device, ci: *const vk::ShaderModuleCreateInfo, _: *const vk::AllocationCallbacks, out: *mut vk::ShaderModule) -> vk::Result {
    let ci = &*ci;
    SEEN.lock().unwrap().push(std::slice::from_raw_parts(ci.p_code as *const u8, ci.code_size).to_vec());
    *out = vk::ShaderModule::from_raw(h()); vk::Result::SUCCESS
}
unsafe extern "system" fn cdsl(_: vk::Device, _: *const vk::DescriptorSetLayoutCreateInfo, _: *const vk::AllocationCallbacks, o: *mut vk::DescriptorSetLayout) -> vk::Result { *o = vk::DescriptorSetLayout::from_raw(h()); vk::Result::SUCCESS }
unsafe extern "system" fn cpl(_: vk::Device, _: *const vk::PipelineLayoutCreateInfo, _: *const vk::AllocationCallbacks, o: *mut vk::PipelineLayout) -> vk::Result { *o = vk::PipelineLayout::from_raw(h()); vk::Result::SUCCESS }
unsafe extern "system" fn ccp(_: vk::Device, _: vk::PipelineCache, n: u32, _: *const vk::ComputePipelineCreateInfo, _: *const vk::AllocationCallbacks, o: *mut vk::Pipeline) -> vk::Result { for i in 0..n { *o.add(i as usize) = vk::Pipeline::from_raw(h()); } vk::Result::SUCCESS }
unsafe extern "system" fn dsm(_: vk::Device, _: vk::ShaderModule, _: *const vk::AllocationCallbacks) {}
unsafe extern "system" fn ddsl(_: vk::Device, _: vk::DescriptorSetLayout, _: *const vk::AllocationCallbacks) {}
unsafe extern "system" fn dpl(_: vk::Device, _: vk::PipelineLayout, _: *const vk::AllocationCallbacks) {}

fn fake() -> ash::Device {
    unsafe {
        ash::Device::load_with(|n: &CStr| match n.to_bytes() {
            b"vkCreateShaderModule" => csm as *const c_void,
            b"vkCreateDescriptorSetLayout" => cdsl as *const c_void,
            b"vkCreatePipelineLayout" => cpl as *const c_void,
            b"vkCreateComputePipelines" => ccp as *const c_void,
            b"vkDestroyShaderModule" => dsm as *const c_void,
            b"vkDestroyDescriptorSetLayout" => ddsl as *const c_void,
            b"vkDestroyPipelineLayout" => dpl as *const c_void,
            _ => std::ptr::null(),
        }, vk::Device::from_raw(1))
    }
}

fn float16(b: &[u8]) -> bool {
    let w: Vec<u32> = b.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
    let mut i = 5;
    while i < w.len() { let n = (w[i] >> 16) as usize; let op = w[i] & 0xffff;
        if (op == 17 && matches!(w[i+1], 8|9|6912)) || (op == 22 && w[i+2] == 16) { return true; } i += n; }
    false
}

#[test]
fn polaris_selected_modules() {
    let dev = fake();
    for qreg in [AttnQreg::Light, AttnQreg::Full] {
        SEEN.lock().unwrap().clear();
        let p = unsafe { Pipelines::create(&dev, false, false, 32768, qreg,
            Sg32Policy::None, false, false, false, false, false, AttnSg16::Off, false,
            false, false, false, false, false, vk::PipelineCache::null()) }.unwrap();
        let seen = SEEN.lock().unwrap();
        assert!(seen.len() > 300);
        assert!(p.attn_sparse.is_some() == cfg!(feature = "polaris-fp32"));
        assert_eq!(p.qmmg.len(), p.qmmt.len());
        assert!(!p.qmmg.is_empty());
        assert!(!seen.iter().any(|b| float16(b)), "FP16 selected");
    }
}

/// PE-I3-S3-C2-R1: on the RX 580 the Windows driver rewrote sum((dl*g)*x) as dl*sum(g*x) in
/// `qmv_id_multi` once `dq8` no longer applied the sign after the scale. The sign select keeps
/// the order; this checks the compiled modules still have it (no GPU needed).
#[test]
fn pe_qmvi_iq_keeps_sign_after_scale() {
    fn sign_selects(spv: &[u8]) -> usize {
        let w: Vec<u32> = spv.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        let (mut at, mut minus, mut plus, mut n) = (5, Vec::new(), Vec::new(), 0);
        while at < w.len() {
            let (len, op) = ((w[at] >> 16) as usize, w[at] & 0xffff);
            let i = &w[at..at + len];
            if op == 43 && len == 4 && i[3] == (-1.0f32).to_bits() { minus.push(i[2]); } // OpConstant
            if op == 43 && len == 4 && i[3] == 1.0f32.to_bits() { plus.push(i[2]); }
            if op == 169 && minus.contains(&i[4]) && plus.contains(&i[5]) { n += 1; } // OpSelect
            at += len;
        }
        n
    }
    macro_rules! check {
        ($($m:literal)*) => { $( assert_eq!(sign_selects(include_bytes!(concat!(env!("OUT_DIR"), "/", $m, ".spv"))), 2, "{}", $m); )* };
    }
    check!("qmvi_iq2_s" "qmvi_iq2_xs" "qmvi_iq2_xxs" "qmvi_iq3_s" "qmvi_iq3_xxs");
}
