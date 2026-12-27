//! Prefill attention on RDNA4's matrix units (`attention_prefill_cm.comp`): opt-in by `OCAK_ATTN_COOPMAT=1` on top of
//! `OCAK_QMM_COOPMAT`, which checks the GPU and enables the extension. Every other case keeps `attention_prefill.comp`.
use ash::{vk, Entry, Instance};

/// `HD`, `R` and `SGS` of the shader, and its matrix size.
const HEAD_DIM: u32 = 128;
pub(crate) const ROWS: u32 = 64;
pub(crate) const WAVE: u32 = 32;
const MD: u32 = 16;

/// Whether the kernel can be built on this device; `coopmat` = the matmul path is on.
pub(crate) unsafe fn pick(entry: &Entry, instance: &Instance, phys: vk::PhysicalDevice, coopmat: bool) -> bool {
    if !std::env::var("OCAK_ATTN_COOPMAT").is_ok_and(|v| v == "1") {
        return false;
    }
    let ok = coopmat && crate::kv_mode() == crate::KvMode::Q8 && supported(entry, instance, phys);
    if ok {
        eprintln!("ocak: prefill attention on the matrix units (head_dim {HEAD_DIM})");
    } else {
        eprintln!("ocak: OCAK_ATTN_COOPMAT ignored: needs OCAK_QMM_COOPMAT, the 8-bit KV cache and fp16 matrices");
    }
    ok
}

unsafe fn supported(entry: &Entry, instance: &Instance, phys: vk::PhysicalDevice) -> bool {
    let mut p13 = vk::PhysicalDeviceVulkan13Properties::default();
    let mut p2 = vk::PhysicalDeviceProperties2::default().push_next(&mut p13);
    instance.get_physical_device_properties2(phys, &mut p2);
    let (half, full) = (vk::ComponentTypeKHR::FLOAT16, vk::ComponentTypeKHR::FLOAT32);
    (p13.min_subgroup_size..=p13.max_subgroup_size).contains(&WAVE)
        && p13.required_subgroup_size_stages.contains(vk::ShaderStageFlags::COMPUTE)
        && p13.max_compute_workgroup_subgroups >= ROWS / MD
        && ash::khr::cooperative_matrix::Instance::new(entry, instance)
            .get_physical_device_cooperative_matrix_properties(phys)
            .is_ok_and(|props| {
                props.iter().any(|p| {
                    (p.m_size, p.n_size, p.k_size) == (MD, MD, MD)
                        && (p.a_type, p.b_type, p.c_type, p.result_type) == (half, half, full, full)
                        && p.scope == vk::ScopeKHR::SUBGROUP
                })
            })
}

/// The cases the shader handles.
pub(crate) fn fits(head_dim: u32, group: u32, sliding_window: u32, sinks: bool) -> bool {
    head_dim == HEAD_DIM && (1..=ROWS).contains(&group) && sliding_window == 0 && !sinks
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_full_attention_with_head_dim_128() {
        assert!(fits(128, 4, 0, false));
        assert!(!fits(64, 4, 0, false));
        assert!(!fits(256, 4, 0, false));
        assert!(!fits(128, 128, 0, false));
        assert!(!fits(128, 4, 4096, false));
        assert!(!fits(128, 4, 0, true));
    }
}
