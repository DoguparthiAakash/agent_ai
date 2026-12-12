//! Small neural-network layers built on `aether-autograd`.
//!
//! These layers are deliberately simple: dense layers, embeddings, RMSNorm
//! and attention-friendly helpers. They exist for educational training and
//! the tiny Transformer example, not as a full deep-learning framework.

use aether_autograd::{ops, AdamW, Sgd, Var};
use aether_tensor::{Result, Tensor};

pub use aether_autograd::optim::clip_grad_norm;

/// Linear map `y = x W^T + b`.
pub struct Linear {
    pub weight: Var,
    pub bias: Option<Var>,
    pub in_features: usize,
    pub out_features: usize,
}

impl Linear {
    pub fn new(in_features: usize, out_features: usize, seed: u64) -> Self {
        let bound = 1.0 / (in_features as f32).sqrt();
        let weight = Var::new(Tensor::randn_scaled(vec![out_features, in_features], bound, seed));
        let bias = Var::new(Tensor::zeros(vec![out_features]));
        Self { weight, bias: Some(bias), in_features, out_features }
    }

    pub fn without_bias(mut self) -> Self {
        self.bias = None;
        self
    }

    pub fn parameters(&self) -> Vec<Var> {
        let mut p = vec![self.weight.clone()];
        if let Some(b) = &self.bias {
            p.push(b.clone());
        }
        p
    }

    pub fn forward(&self, x: &Var) -> Result<Var> {
        let out = x.matmul(&ops::transpose2d(&self.weight)?)?;
        match &self.bias {
            Some(b) => ops::add(&out, b),
            None => Ok(out),
        }
    }
}

/// Token embedding table.
pub struct Embedding {
    pub weight: Var,
    pub vocab_size: usize,
    pub dim: usize,
}

impl Embedding {
    pub fn new(vocab_size: usize, dim: usize, seed: u64) -> Self {
        Self {
            weight: Var::new(Tensor::randn_scaled(vec![vocab_size, dim], 0.02, seed)),
            vocab_size,
            dim,
        }
    }

    pub fn parameters(&self) -> Vec<Var> {
        vec![self.weight.clone()]
    }

    pub fn forward(&self, tokens: &[usize]) -> Result<Var> {
        ops::embedding(&self.weight, tokens)
    }
}

pub struct RmsNorm {
    pub weight: Var,
    pub eps: f32,
}

impl RmsNorm {
    pub fn new(dim: usize, eps: f32) -> Self {
        Self { weight: Var::new(Tensor::ones(vec![dim])), eps }
    }

    pub fn parameters(&self) -> Vec<Var> {
        vec![self.weight.clone()]
    }

    pub fn forward(&self, x: &Var) -> Result<Var> {
        ops::rmsnorm(x, &self.weight, self.eps)
    }
}

pub fn relu(v: &Var) -> Result<Var> {
    ops::relu(v)
}

pub fn tanh(v: &Var) -> Result<Var> {
    ops::tanh(v)
}

pub fn sigmoid(v: &Var) -> Result<Var> {
    ops::sigmoid(v)
}

pub fn gelu(v: &Var) -> Result<Var> {
    ops::gelu(v)
}

pub fn softmax(v: &Var) -> Result<Var> {
    ops::softmax(v)
}

pub fn parameter_count(params: &[Var]) -> usize {
    params.iter().map(|p| p.data().numel()).sum()
}

pub fn zero_grad(params: &[Var]) {
    params.iter().for_each(Var::zero_grad);
}

/// Factory for optimizers so examples can switch with one line.
pub enum Optimizer {
    Sgd(Sgd),
    Adam(AdamW),
}

impl Optimizer {
    pub fn adam(params: Vec<Var>, lr: f32) -> Self {
        Optimizer::Adam(AdamW::new(params, lr))
    }

    pub fn sgd(params: Vec<Var>, lr: f32) -> Self {
        Optimizer::Sgd(Sgd::new(params, lr, 0.9, 0.0))
    }

    pub fn zero_grad(&self) {
        match self {
            Optimizer::Sgd(o) => o.zero_grad(),
            Optimizer::Adam(o) => o.zero_grad(),
        }
    }

    pub fn step(&mut self) {
        match self {
            Optimizer::Sgd(o) => o.step(),
            Optimizer::Adam(o) => o.step(),
        }
    }

    pub fn set_lr(&mut self, lr: f32) {
        match self {
            Optimizer::Sgd(o) => o.lr = lr,
            Optimizer::Adam(o) => o.lr = lr,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use aether_autograd::ops;

    #[test]
    fn linear_forward_shape() {
        let layer = Linear::new(4, 3, 7);
        let x = Var::new(Tensor::from_vec(vec![1.0; 8], vec![2, 4]).unwrap());
        let y = layer.forward(&x).unwrap();
        assert_eq!(y.shape(), vec![2, 3]);
        assert_eq!(parameter_count(&layer.parameters()), 4 * 3 + 3);
    }

    #[test]
    fn embedding_shapes() {
        let emb = Embedding::new(10, 4, 1);
        let out = emb.forward(&[1, 3, 1]).unwrap();
        assert_eq!(out.shape(), vec![3, 4]);
    }

    #[test]
    fn linear_regression_trains() {
        let layer = Linear::new(1, 1, 3);
        let params = layer.parameters();
        let mut opt = Optimizer::adam(params.clone(), 0.1);
        let xs: Vec<f32> = (0..20).map(|i| i as f32 / 10.0).collect();
        let ys: Vec<f32> = xs.iter().map(|x| 2.0 * x + 0.5).collect();
        let x = Var::leaf(Tensor::from_vec(xs, vec![20, 1]).unwrap(), false);
        let target = Tensor::from_vec(ys, vec![20, 1]).unwrap();
        let mut last = f32::INFINITY;
        for _ in 0..400 {
            opt.zero_grad();
            let pred = layer.forward(&x).unwrap();
            let loss = ops::mse_loss(&pred, &target).unwrap();
            loss.backward();
            opt.step();
            last = loss.data().as_scalar().unwrap();
        }
        assert!(last < 1e-3, "final mse {last}");
    }
}
