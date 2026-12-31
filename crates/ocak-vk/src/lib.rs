//! Ground-up Vulkan 1.3/1.4 compute backend (`ash`) targeting RDNA 2 (`gfx1031`).

mod buffer;
mod context;
mod coopmat;
mod coopmat_attn;
mod copyq;
mod host_stats;
mod stage;
mod pipelines;
mod profile;
mod recorder;
mod select;
#[cfg(test)]
mod shader_limits;
#[cfg(test)]
mod tests;
mod wtype;

pub use buffer::*;
pub use context::*;
pub(crate) use pipelines::*;
pub use profile::*;
pub use recorder::*;
pub use select::*;
pub use wtype::*;

use ash::vk;

#[derive(Debug, thiserror::Error)]
pub enum VkError {
    #[error("vulkan context retired: invalid numerical decision, bits {0:#x}, idle error {1:?}")]
    Numerical(u32, Option<vk::Result>),
    #[error("vulkan context retired: {0:?}, idle error {1:?}")]
    Retired(vk::Result, Option<vk::Result>),
    #[error("invalid copy submission: {0}")]
    InvalidCopy(&'static str),
    #[error("vulkan load error: {0}")]
    Load(String),
    #[error("vulkan error: {0:?}")]
    Vk(vk::Result),
    #[error("no suitable Vulkan compute device found{}", if .0.is_empty() { String::new() } else { format!(" ({})", .0) })]
    NoDevice(String),
    #[error("no suitable memory type")]
    NoMemoryType,
    #[error("unsupported weight type: {0}")]
    UnsupportedType(String),
}

impl From<vk::Result> for VkError {
    fn from(r: vk::Result) -> Self {
        VkError::Vk(r)
    }
}

impl VkError {
    pub fn optional_allocation_failure(&self) -> bool {
        matches!(self, Self::Vk(vk::Result::ERROR_OUT_OF_DEVICE_MEMORY | vk::Result::ERROR_OUT_OF_HOST_MEMORY))
    }
}

#[test]
fn optional_storage_does_not_hide_loss_or_retirement() {
    assert!(VkError::Vk(vk::Result::ERROR_OUT_OF_DEVICE_MEMORY).optional_allocation_failure());
    assert!(!VkError::Vk(vk::Result::ERROR_DEVICE_LOST).optional_allocation_failure());
    assert!(!VkError::Retired(vk::Result::ERROR_UNKNOWN, None).optional_allocation_failure());
}

#[cfg(test)]
mod pe_pipelines;
