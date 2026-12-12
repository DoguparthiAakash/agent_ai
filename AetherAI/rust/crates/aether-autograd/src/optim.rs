//! Optimizers for the native autograd engine: SGD with momentum and AdamW.

use crate::Var;

/// Multiply every stored gradient by `factor` (used by gradient clipping).
pub fn scale_grads(params: &[Var], factor: f32) {
    for p in params {
        let mut node = p.0.borrow_mut();
        if let Some(g) = node.grad.as_mut() {
            for v in g.data.iter_mut() {
                *v *= factor;
            }
        }
    }
}

/// Global gradient L2 norm over all parameters.
pub fn grad_norm(params: &[Var]) -> f32 {
    let mut total = 0.0f64;
    for p in params {
        if let Some(g) = p.grad() {
            total += g.data.iter().map(|v| (*v as f64) * (*v as f64)).sum::<f64>();
        }
    }
    total.sqrt() as f32
}

/// Clip gradients by global norm. Returns the norm before clipping.
pub fn clip_grad_norm(params: &[Var], max_norm: f32) -> f32 {
    let norm = grad_norm(params);
    if max_norm > 0.0 && norm > max_norm {
        scale_grads(params, max_norm / (norm + 1e-6));
    }
    norm
}

pub struct Sgd {
    pub params: Vec<Var>,
    pub lr: f32,
    pub momentum: f32,
    pub weight_decay: f32,
    velocity: Vec<Vec<f32>>,
    initialized: bool,
}

impl Sgd {
    pub fn new(params: Vec<Var>, lr: f32, momentum: f32, weight_decay: f32) -> Self {
        Self { params, lr, momentum, weight_decay, velocity: Vec::new(), initialized: false }
    }

    fn init(&mut self) {
        if !self.initialized {
            self.velocity = self.params.iter().map(|p| vec![0.0; p.data().numel()]).collect();
            self.initialized = true;
        }
    }

    pub fn zero_grad(&self) {
        self.params.iter().for_each(Var::zero_grad);
    }

    pub fn step(&mut self) {
        self.init();
        for (i, p) in self.params.iter().enumerate() {
            let Some(g) = p.grad() else { continue };
            let mut data = p.data();
            for (j, grad) in g.data.iter().enumerate() {
                let mut g = *grad;
                if self.weight_decay > 0.0 {
                    g += self.weight_decay * data.data[j];
                }
                if self.momentum > 0.0 {
                    self.velocity[i][j] = self.momentum * self.velocity[i][j] + g;
                    g = self.velocity[i][j];
                }
                data.data[j] -= self.lr * g;
            }
            p.set_data(data);
        }
    }
}

/// Adam with decoupled weight decay (Loshchilov & Hutter, 2019).
pub struct AdamW {
    pub params: Vec<Var>,
    pub lr: f32,
    pub beta1: f32,
    pub beta2: f32,
    pub eps: f32,
    pub weight_decay: f32,
    t: usize,
    m: Vec<Vec<f32>>,
    v: Vec<Vec<f32>>,
    initialized: bool,
}

impl AdamW {
    pub fn new(params: Vec<Var>, lr: f32) -> Self {
        Self {
            params,
            lr,
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
            weight_decay: 0.01,
            t: 0,
            m: Vec::new(),
            v: Vec::new(),
            initialized: false,
        }
    }

    pub fn with_betas(mut self, beta1: f32, beta2: f32) -> Self {
        self.beta1 = beta1;
        self.beta2 = beta2;
        self
    }

    pub fn with_weight_decay(mut self, wd: f32) -> Self {
        self.weight_decay = wd;
        self
    }

    fn init(&mut self) {
        if !self.initialized {
            self.m = self.params.iter().map(|p| vec![0.0; p.data().numel()]).collect();
            self.v = self.params.iter().map(|p| vec![0.0; p.data().numel()]).collect();
            self.initialized = true;
        }
    }

    pub fn zero_grad(&self) {
        self.params.iter().for_each(Var::zero_grad);
    }

    pub fn step(&mut self) {
        self.init();
        self.t += 1;
        let t = self.t as f32;
        let bc1 = 1.0 - self.beta1.powf(t);
        let bc2 = 1.0 - self.beta2.powf(t);
        for (i, p) in self.params.iter().enumerate() {
            let Some(g) = p.grad() else { continue };
            let mut data = p.data();
            for j in 0..g.data.len() {
                let grad = g.data[j];
                self.m[i][j] = self.beta1 * self.m[i][j] + (1.0 - self.beta1) * grad;
                self.v[i][j] = self.beta2 * self.v[i][j] + (1.0 - self.beta2) * grad * grad;
                let m_hat = self.m[i][j] / bc1;
                let v_hat = self.v[i][j] / bc2;
                let update = m_hat / (v_hat.sqrt() + self.eps);
                data.data[j] -= self.lr * (update + self.weight_decay * data.data[j]);
            }
            p.set_data(data);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ops;
    use aether_tensor::Tensor;

    #[test]
    fn sgd_minimizes_quadratic() {
        let w = Var::new(Tensor::from_vec(vec![2.0, -3.0], vec![2]).unwrap());
        let params = vec![w.clone()];
        let mut opt = Sgd::new(params.clone(), 0.1, 0.0, 0.0);
        for _ in 0..50 {
            opt.zero_grad();
            let square = ops::mul(&w, &w).unwrap();
            square.sum().unwrap().backward();
            opt.step();
        }
        let data = w.data();
        assert!(data.data.iter().all(|v| v.abs() < 1e-3), "{:?}", data.data);
    }

    #[test]
    fn adamw_minimizes_quadratic() {
        let w = Var::new(Tensor::from_vec(vec![1.5], vec![1]).unwrap());
        let mut opt = AdamW::new(vec![w.clone()], 0.05).with_weight_decay(0.0);
        for _ in 0..200 {
            opt.zero_grad();
            ops::mul(&w, &w).unwrap().sum().unwrap().backward();
            opt.step();
        }
        assert!(w.data().data[0].abs() < 1e-2);
    }

    #[test]
    fn clipping_reduces_norm() {
        let w = Var::new(Tensor::from_vec(vec![0.0, 0.0], vec![2]).unwrap());
        w.accumulate_grad(Tensor::from_vec(vec![10.0, 0.0], vec![2]).unwrap());
        let before = grad_norm(&[w.clone()]);
        let clipped = clip_grad_norm(&[w.clone()], 1.0);
        assert!((before - 10.0).abs() < 1e-5);
        assert!((grad_norm(&[w]) - 1.0).abs() < 1e-4);
        assert!((clipped - 10.0).abs() < 1e-5);
    }
}
