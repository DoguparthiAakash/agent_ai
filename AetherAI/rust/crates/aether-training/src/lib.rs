//! Functional training without Python: linear regression, XOR, an MLP,
//! a character language model and a one-block Transformer.
//!
//! These are small, complete training loops on the native autograd engine.
//! They demonstrate correctness and the supported operation set. They are
//! not a replacement for the PyTorch engine for large models; see
//! `docs/rust-training.md` for the limitations.

pub mod tasks;

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrainReport {
    pub task: String,
    pub steps: usize,
    pub initial_loss: f32,
    pub final_loss: f32,
    pub seconds: f32,
    pub parameters: usize,
    pub extra: serde_json::Value,
}

/// A very small deterministic RNG so examples do not depend on `rand`.
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Self(seed | 1)
    }

    pub fn next_u64(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    pub fn uniform(&mut self) -> f32 {
        (self.next_u64() >> 11) as f32 / ((1u64 << 53) as f32)
    }

    pub fn range(&mut self, lo: usize, hi: usize) -> usize {
        lo + (self.next_u64() as usize) % (hi - lo).max(1)
    }
}
