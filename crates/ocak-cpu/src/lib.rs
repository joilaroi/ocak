//! CPU kernels (AVX2/FMA auto-vectorised) for quantised GEMV and transformer ops.
pub mod gemv;
pub mod ops;
pub mod q8;
pub use gemv::{gemm, gemm_multi, gemv, gemv_f32, gemv_multi, row_dot};
