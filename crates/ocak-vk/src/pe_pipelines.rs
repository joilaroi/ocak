// Adapted from Sonnet PE-AUD-02, test-only CPU dispatch stubs.
// Harness de auditoria (NÃO faz parte do candidato). Executa Pipelines::create real com um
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
#[ignore = "requires offline shader build, run via polaris/host.py"]
fn aud_carregamento() {
    let pe = cfg!(feature = "polaris-fp32");
    // (nome, has_mixed_dot, pack16, use_tn16, coopmat_attn, qreg_full, row_tiles)
    let cases: [(&str, bool, bool, bool, bool, bool, bool); 8] = [
        ("perfil-light",        false, false, false, false, false, false),
        ("perfil-light-rows",   false, false, false, false, false, true),
        ("perfil-full",         false, false, false, false, true,  false),
        ("perfil-full-rows",    false, false, false, false, true,  true),
        ("contraprova-pack16",  false, true,  false, false, true,  true),
        ("contraprova-mixdot",  true,  false, false, false, true,  true),
        ("contraprova-tn16",    false, false, true,  false, true,  true),
        ("contraprova-pack16-light", false, true, false, false, false, true),
    ];
    let out = std::env::var("AUD_OUT").unwrap();
    for (name, mixed, pack16, tn16, cm, full, rows) in cases {
        SEEN.lock().unwrap().clear();
        let dev = fake();
        let r = unsafe {
            Pipelines::create(&dev, false, mixed, 32768, if full { AttnQreg::Full } else { AttnQreg::Light },
                Sg32Policy::None, tn16, pack16, false, false, AttnSg16::Off, false, rows, false, cm, vk::PipelineCache::null())
        };
        let seen = SEEN.lock().unwrap();
        let f16 = seen.iter().filter(|b| float16(b)).count();
        let res = match &r { Ok(_) => "OK".to_string(), Err(e) => format!("ERRO {e:?}") };
        println!("AUD perfil_feature={pe} caso={name} modulos={} float16={f16} resultado={res}", seen.len());
        if pe {
            assert_eq!(f16, 0, "unsafe module reached device {name}");
            let forbidden = matches!(name, "contraprova-pack16" | "contraprova-mixdot");
            assert_eq!(r.is_err(), forbidden, "selection mismatch {name}: {res}");
            if !forbidden { assert!(seen.len() > 300); }
        }
        let mut blob = Vec::new();
        for b in seen.iter() { blob.extend((b.len() as u32).to_le_bytes()); blob.extend_from_slice(b); }
        std::fs::write(format!("{out}/{name}.mods"), blob).unwrap();
    }
}
