//! Prefill matmuls on RDNA4's matrix units (`VK_KHR_cooperative_matrix`, `qmm_q8_cm.comp`): opt-in by `OCAK_QMM_COOPMAT`.
//! Without it, or on any other GPU, no extension, feature or pipeline is added and every kernel stays as it is.
use ash::{vk, Entry, Instance};
use std::ffi::CStr;

/// Matrix size (M = N = K), subgroup size and workgroup size of `qmm_q8_cm.comp`.
const MD: u32 = 16;
pub(crate) const SGS: u32 = 32;
const LOCAL_SIZE: u32 = 256;

/// (pipeline name, SPIR-V) per weight format, in `qmmq_index` order.
type Set = [(&'static str, &'static [u8]); 22];

macro_rules! set {
    ($pre:literal) => {
        set!($pre, "_q4_k" "_q5_k" "_q6_k" "_q8_0" "_q2_k" "_q3_k" "_iq4_nl" "_iq4_xs" "_iq3_s" "_iq3_xxs" "_iq2_xs"
            "_iq2_s" "_iq2_xxs" "_iq1_s" "_iq1_m" "_nvfp4" "_ptq1_0" "_q5_0" "_q4_0" "_q5_1" "_mxfp4" "_q2_0")
    };
    ($pre:literal, $($f:literal)*) => {
        &[$((concat!($pre, $f), include_bytes!(concat!(env!("OUT_DIR"), "/", $pre, $f, ".spv")) as &[u8])),*]
    };
}

/// The dense matmuls, 256 columns per workgroup (`QMMQ_BN`), and the MoE ones, 64 (`QMMQG_BN`).
pub(crate) const DENSE: &Set = set!("qmmqcm");
pub(crate) const GROUPED: &Set = set!("qmmqgcm");

/// RDNA4 by the chip name RADV appends to the device name. The extension alone says nothing about speed: RADV has it from
/// RDNA3 on, AMD's own driver on GPUs without matrix units too. `VK_EXT_shader_float8` is no test either (GFX11.7 has it).
fn is_rdna4(radv: bool, device_name: &str) -> bool {
    radv && device_name.contains("(RADV GFX120")
}

/// Whether this device runs them; `false` leaves everything as it is.
pub(crate) unsafe fn pick(
    entry: &Entry,
    instance: &Instance,
    phys: vk::PhysicalDevice,
    exts: &[vk::ExtensionProperties],
    radv: bool,
    device_name: &str,
) -> bool {
    if !std::env::var("OCAK_QMM_COOPMAT").is_ok_and(|v| v == "1") {
        return false;
    }
    let checked = if is_rdna4(radv, device_name) {
        check(entry, instance, phys, exts)
    } else {
        Err(format!("{device_name} is not an RDNA4 GPU with Mesa RADV"))
    };
    match &checked {
        Ok(()) => eprintln!("ocak: prefill matmuls on the matrix units"),
        Err(e) => eprintln!("ocak: OCAK_QMM_COOPMAT ignored: {e}"),
    }
    checked.is_ok()
}

/// Everything `qmm_q8_cm.comp` needs from the driver.
unsafe fn check(entry: &Entry, instance: &Instance, phys: vk::PhysicalDevice, exts: &[vk::ExtensionProperties]) -> Result<(), String> {
    if !exts
        .iter()
        .any(|e| CStr::from_ptr(e.extension_name.as_ptr()) == ash::khr::cooperative_matrix::NAME)
    {
        return Err("no VK_KHR_cooperative_matrix".into());
    }
    let mut cm = vk::PhysicalDeviceCooperativeMatrixFeaturesKHR::default();
    let mut f12 = vk::PhysicalDeviceVulkan12Features::default();
    let mut f13 = vk::PhysicalDeviceVulkan13Features::default();
    let mut f2 = vk::PhysicalDeviceFeatures2::default()
        .push_next(&mut cm)
        .push_next(&mut f12)
        .push_next(&mut f13);
    instance.get_physical_device_features2(phys, &mut f2);
    let needed = [
        cm.cooperative_matrix,
        f12.vulkan_memory_model,
        f12.vulkan_memory_model_device_scope,
        f13.subgroup_size_control,
        f13.compute_full_subgroups,
    ];
    if needed.contains(&0) {
        return Err("a required device feature is missing".into());
    }
    let mut p13 = vk::PhysicalDeviceVulkan13Properties::default();
    let mut pcm = vk::PhysicalDeviceCooperativeMatrixPropertiesKHR::default();
    let mut p2 = vk::PhysicalDeviceProperties2::default().push_next(&mut p13).push_next(&mut pcm);
    instance.get_physical_device_properties2(phys, &mut p2);
    if !(p13.min_subgroup_size..=p13.max_subgroup_size).contains(&SGS)
        || !p13.required_subgroup_size_stages.contains(vk::ShaderStageFlags::COMPUTE)
        || p13.max_compute_workgroup_subgroups < LOCAL_SIZE / SGS
    {
        return Err(format!("compute pipelines cannot be pinned to {SGS} lanes"));
    }
    if !pcm.cooperative_matrix_supported_stages.contains(vk::ShaderStageFlags::COMPUTE) {
        return Err("no matrices in compute shaders".into());
    }
    let cm_fn = ash::khr::cooperative_matrix::Instance::new(entry, instance);
    let props = cm_fn
        .get_physical_device_cooperative_matrix_properties(phys)
        .map_err(|e| e.to_string())?;
    let (a, r) = (vk::ComponentTypeKHR::SINT8, vk::ComponentTypeKHR::SINT32);
    let found = props.iter().any(|p| {
        (p.m_size, p.n_size, p.k_size) == (MD, MD, MD)
            && (p.a_type, p.b_type, p.c_type, p.result_type) == (a, a, r, r)
            && p.saturating_accumulation == 0
            && p.scope == vk::ScopeKHR::SUBGROUP
    });
    if !found {
        return Err(format!("no {MD}x{MD}x{MD} int8 matrices"));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// RDNA3 has the extension too, but its kernels were tuned without it: only RDNA4 may take this path.
    #[test]
    fn only_rdna4_with_radv() {
        assert!(is_rdna4(true, "AMD Radeon RX 9060 XT (RADV GFX1200)"));
        assert!(is_rdna4(true, "AMD Radeon RX 9070 XT (RADV GFX1201)"));
        for n in [
            "AMD Radeon RX 6700 XT (RADV NAVI22)",
            "AMD Radeon RX 7600 (RADV NAVI33)",
            "AMD Radeon RX 7900 XTX (RADV NAVI31)",
            "AMD Radeon Graphics (RADV PHOENIX)",
            "AMD Radeon 890M (RADV STRIX1)",
            "AMD Radeon Graphics (RADV GFX1102)",
            "AMD Radeon Graphics (RADV GFX1170)",
        ] {
            assert!(!is_rdna4(true, n), "{n}");
        }
        assert!(!is_rdna4(false, "AMD Radeon RX 9070 XT"));
    }

    /// The sets are indexed by `qmmq_index`: a format out of place would run another format's kernel.
    #[test]
    fn sets_follow_the_format_order() {
        use crate::WType::*;
        for ty in [
            Q4K, Q5K, Q6K, Q8_0, Q2K, Q3K, IQ4NL, IQ4XS, IQ3S, IQ3XXS, IQ2XS, IQ2S, IQ2XXS, IQ1S, IQ1M, NVFP4, PTQ1_0, Q5_0, Q4_0, Q5_1,
            MXFP4, Q2_0,
        ] {
            for (set, build) in [(DENSE, "qmmqcm"), (GROUPED, "qmmqgcm")] {
                let format = set[crate::qmmq_index(ty).unwrap()].0.strip_prefix(build).unwrap();
                assert_eq!(format.replace('_', ""), format!("{ty:?}").to_lowercase().replace('_', ""));
            }
        }
    }
}
