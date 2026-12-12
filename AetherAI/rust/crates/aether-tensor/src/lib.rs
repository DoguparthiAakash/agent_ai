//! Aether tensor engine: N-dimensional `f32` tensors with row-major storage.
//!
//! Design goals, in order: numerical correctness, memory safety, then speed.
//! All indexing is bounds-checked; slicing and reshaping copy through owned
//! buffers, so no dangling views are possible.

pub mod ops;
pub mod simd;
pub mod tensor;

pub use ops::*;
pub use tensor::{Tensor, TensorError};

/// Result type used across the crate.
pub type Result<T> = std::result::Result<T, TensorError>;
