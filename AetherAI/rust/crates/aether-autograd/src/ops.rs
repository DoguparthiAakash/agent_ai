//! Differentiable operations. Every function returns a new graph node.

use std::rc::Rc;

use aether_tensor::{ops as t, Tensor, TensorError};
use aether_tensor::Result;

use crate::Var;

/// Sum a gradient back down to a broadcast operand's original shape.
pub fn unbroadcast(grad: &Tensor, shape: &[usize]) -> Tensor {
    if grad.shape == shape {
        return grad.clone();
    }
    let mut cur = grad.clone();
    while cur.ndim() > shape.len() {
        if cur.shape[0] == 1 && shape.len() == cur.ndim() - 1 {
            cur = cur.sum_axis(0).unwrap_or_else(|_| cur.clone());
            break;
        }
        cur = cur.sum_axis(0).unwrap_or_else(|_| cur.clone());
    }
    for i in 0..shape.len() {
        if shape[i] == 1 && cur.shape.get(i).copied().unwrap_or(1) != 1 {
            cur = cur.sum_axis(i).unwrap_or_else(|_| cur.clone());
        }
    }
    let n: usize = shape.iter().product();
    if cur.data.len() == n {
        Tensor::from_vec(cur.data.clone(), shape.to_vec()).unwrap_or(cur)
    } else {
        cur
    }
}

fn same_shape_err(op: &'static str, a: &Tensor, b: &Tensor) -> TensorError {
    TensorError::ShapeMismatch { op, a: a.shape.clone(), b: b.shape.clone() }
}

pub fn add(a: &Var, b: &Var) -> Result<Var> {
    let data = t::add(&a.data(), &b.data())?;
    let (sa, sb) = (a.data().shape, b.data().shape);
    Ok(Var::from_op(data, vec![a.clone(), b.clone()], Rc::new(move |g| {
        vec![unbroadcast(g, &sa), unbroadcast(g, &sb)]
    })))
}

pub fn add_scalar(a: &Var, v: f32) -> Result<Var> {
    let data = a.data().add_scalar(v);
    Ok(Var::from_op(data, vec![a.clone()], Rc::new(|g| vec![g.clone()])))
}

pub fn sub(a: &Var, b: &Var) -> Result<Var> {
    let data = t::sub(&a.data(), &b.data())?;
    let (sa, sb) = (a.data().shape, b.data().shape);
    Ok(Var::from_op(data, vec![a.clone(), b.clone()], Rc::new(move |g| {
        let neg = g.mul_scalar(-1.0);
        vec![unbroadcast(g, &sa), unbroadcast(&neg, &sb)]
    })))
}

pub fn mul(a: &Var, b: &Var) -> Result<Var> {
    let av = a.data();
    let bv = b.data();
    let data = t::mul(&av, &bv)?;
    let (sa, sb) = (av.shape.clone(), bv.shape.clone());
    Ok(Var::from_op(data, vec![a.clone(), b.clone()], Rc::new(move |g| {
        let ga = t::mul(g, &bv).unwrap_or_else(|_| g.clone());
        let gb = t::mul(g, &av).unwrap_or_else(|_| g.clone());
        vec![unbroadcast(&ga, &sa), unbroadcast(&gb, &sb)]
    })))
}

pub fn scale(a: &Var, factor: f32) -> Result<Var> {
    let data = a.data().mul_scalar(factor);
    Ok(Var::from_op(data, vec![a.clone()], Rc::new(move |g| {
        vec![g.mul_scalar(factor)]
    })))
}

pub fn matmul(a: &Var, b: &Var) -> Result<Var> {
    let av = a.data();
    let bv = b.data();
    if av.ndim() != 2 || bv.ndim() != 2 {
        return Err(TensorError::InvalidShape(
            "autograd matmul supports 2-D tensors; flatten batches before calling".into(),
        ));
    }
    let data = t::matmul(&av, &bv)?;
    Ok(Var::from_op(data, vec![a.clone(), b.clone()], Rc::new(move |g| {
        let ga = t::matmul(g, &bv.transpose2d().unwrap()).unwrap();
        let gb = t::matmul(&av.transpose2d().unwrap(), g).unwrap();
        vec![ga, gb]
    })))
}

pub fn transpose2d(a: &Var) -> Result<Var> {
    let av = a.data();
    let data = av.transpose2d()?;
    Ok(Var::from_op(data, vec![a.clone()], Rc::new(|g| {
        vec![g.transpose2d().expect("gradient is 2-D")]
    })))
}

pub fn sum(a: &Var) -> Result<Var> {
    let shape = a.shape();
    let data = Tensor::scalar(a.data().sum());
    Ok(Var::from_op(data, vec![a.clone()], Rc::new(move |g| {
        let s = g.as_scalar().unwrap_or(1.0);
        vec![Tensor::full(shape.clone(), s)]
    })))
}

pub fn mean(a: &Var) -> Result<Var> {
    let shape = a.shape();
    let n = a.data().numel().max(1) as f32;
    let data = Tensor::scalar(a.data().mean());
    Ok(Var::from_op(data, vec![a.clone()], Rc::new(move |g| {
        let s = g.as_scalar().unwrap_or(1.0) / n;
        vec![Tensor::full(shape.clone(), s)]
    })))
}

pub fn exp(a: &Var) -> Result<Var> {
    let av = a.data();
    let out = t::exp(&av);
    let data = out.clone();
    Ok(Var::from_op(out, vec![a.clone()], Rc::new(move |g| {
        vec![t::mul(g, &data).unwrap()]
    })))
}

pub fn log(a: &Var) -> Result<Var> {
    let av = a.data();
    Ok(Var::from_op(t::log(&av), vec![a.clone()], Rc::new(move |g| {
        vec![t::div(g, &av).unwrap()]
    })))
}

pub fn relu(a: &Var) -> Result<Var> {
    let av = a.data();
    let mask = av.map(|v| if v > 0.0 { 1.0 } else { 0.0 });
    let data = t::relu(&av);
    Ok(Var::from_op(data, vec![a.clone()], Rc::new(move |g| {
        vec![t::mul(g, &mask).unwrap()]
    })))
}

pub fn tanh(a: &Var) -> Result<Var> {
    let out = t::tanh(&a.data());
    let data = out.clone();
    Ok(Var::from_op(out, vec![a.clone()], Rc::new(move |g| {
        let one_minus = data.map(|v| 1.0 - v * v);
        vec![t::mul(g, &one_minus).unwrap()]
    })))
}

pub fn sigmoid(a: &Var) -> Result<Var> {
    let out = t::sigmoid(&a.data());
    let data = out.clone();
    Ok(Var::from_op(out, vec![a.clone()], Rc::new(move |g| {
        let deriv = data.map(|v| v * (1.0 - v));
        vec![t::mul(g, &deriv).unwrap()]
    })))
}

pub fn gelu(a: &Var) -> Result<Var> {
    // Approximate derivative of the tanh GELU.
    let av = a.data();
    let inner = av.map(|v| 0.797_884_6 * (v + 0.044_715 * v * v * v));
    let th = t::tanh(&inner);
    let deriv = av.zip_map(&inner, &th, |x, u, tval| {
        let du = 0.797_884_6 * (1.0 + 3.0 * 0.044_715 * x * x);
        0.5 * (1.0 + tval) + 0.5 * x * (1.0 - tval * tval) * du
    });
    Ok(Var::from_op(t::gelu(&av), vec![a.clone()], Rc::new(move |g| {
        vec![t::mul(g, &deriv).unwrap()]
    })))
}

pub fn softmax(a: &Var) -> Result<Var> {
    let out = t::softmax(&a.data())?;
    let data = out.clone();
    Ok(Var::from_op(out, vec![a.clone()], Rc::new(move |g| {
        // dx = y * (dy - sum(dy * y))
        let prod = t::mul(g, &data).unwrap();
        let row = data.shape.last().copied().unwrap_or(1);
        let mut sums = vec![0.0f32; data.data.len() / row];
        for (i, chunk) in prod.data.chunks(row).enumerate() {
            sums[i] = chunk.iter().sum();
        }
        let mut dx = data.clone();
        for (i, chunk) in dx.data.chunks_mut(row).enumerate() {
            for j in 0..row {
                let dy = g.data[i * row + j];
                chunk[j] *= dy - sums[i];
            }
        }
        vec![dx]
    })))
}

/// RMS normalization with a trainable scale.
pub fn rmsnorm(x: &Var, weight: &Var, eps: f32) -> Result<Var> {
    let xv = x.data();
    let wv = weight.data();
    let hidden = *xv.shape.last().ok_or_else(|| TensorError::InvalidShape("rmsnorm: empty".into()))?;
    let rows = xv.data.len() / hidden;
    let data = t::rmsnorm(&xv, &wv, eps)?;

    let xc = xv.clone();
    let wc = wv.clone();
    Ok(Var::from_op(data, vec![x.clone(), weight.clone()], Rc::new(move |g| {
        let mut dx = xc.clone();
        let mut dw = vec![0.0f32; hidden];
        for r in 0..rows {
            let base = r * hidden;
            let mean_sq: f32 = xc.data[base..base + hidden].iter().map(|v| v * v).sum::<f32>() / hidden as f32;
            let inv = 1.0 / (mean_sq + eps).sqrt();
            let mut dot = 0.0f32;
            for j in 0..hidden {
                dot += g.data[base + j] * wc.data[j] * xc.data[base + j];
            }
            let correction = inv.powi(3) * dot / hidden as f32;
            for j in 0..hidden {
                let dxj = g.data[base + j] * wc.data[j] * inv - xc.data[base + j] * correction;
                dx.data[base + j] = dxj;
                dw[j] += g.data[base + j] * xc.data[base + j] * inv;
            }
        }
        vec![dx, Tensor::from_vec(dw, vec![hidden]).expect("valid rmsnorm grad")]
    })))
}

/// Embedding lookup for integer token ids.
pub fn embedding(weight: &Var, indices: &[usize]) -> Result<Var> {
    let w = weight.data();
    if w.ndim() != 2 {
        return Err(TensorError::InvalidShape("embedding weight must be 2-D".into()));
    }
    let (vocab, dim) = (w.shape[0], w.shape[1]);
    let mut data = Vec::with_capacity(indices.len() * dim);
    for &idx in indices {
        if idx >= vocab {
            return Err(TensorError::OutOfBounds { index: idx, len: vocab });
        }
        data.extend_from_slice(&w.data[idx * dim..(idx + 1) * dim]);
    }
    let out = Tensor::from_vec(data, vec![indices.len(), dim])?;
    let shape = w.shape.clone();
    let idx = indices.to_vec();
    Ok(Var::from_op(out, vec![weight.clone()], Rc::new(move |g| {
        let mut dw = vec![0.0f32; shape[0] * shape[1]];
        for (row, &token) in idx.iter().enumerate() {
            for j in 0..shape[1] {
                dw[token * shape[1] + j] += g.data[row * shape[1] + j];
            }
        }
        vec![Tensor::from_vec(dw, shape.clone()).expect("valid embedding grad")]
    })))
}

/// Mean squared error between predictions and constant targets.
pub fn mse_loss(pred: &Var, target: &Tensor) -> Result<Var> {
    if pred.shape() != target.shape {
        return Err(same_shape_err("mse_loss", &pred.data(), target));
    }
    let diff = sub(pred, &Var::leaf(target.clone(), false))?;
    let sq = mul(&diff, &diff)?;
    mean(&sq)
}

/// Cross-entropy loss over `[N, V]` logits with integer targets.
pub fn cross_entropy(logits: &Var, targets: &[usize]) -> Result<Var> {
    let lv = logits.data();
    if lv.ndim() != 2 {
        return Err(TensorError::InvalidShape("cross_entropy needs [N, V] logits".into()));
    }
    let (n, v) = (lv.shape[0], lv.shape[1]);
    if targets.len() != n {
        return Err(same_shape_err("cross_entropy", &lv, &Tensor::zeros(vec![targets.len()])));
    }
    for &t in targets {
        if t >= v {
            return Err(TensorError::OutOfBounds { index: t, len: v });
        }
    }
    let loss = t::cross_entropy(&lv, targets)?;
    let probs = t::softmax(&lv)?;
    let tg = targets.to_vec();
    Ok(Var::from_op(Tensor::scalar(loss), vec![logits.clone()], Rc::new(move |g| {
        let scale = g.as_scalar().unwrap_or(1.0) / n as f32;
        let mut d = probs.clone();
        for r in 0..n {
            d.data[r * v + tg[r]] -= 1.0;
        }
        d.data.iter_mut().for_each(|x| *x *= scale);
        vec![d]
    })))
}

/// Causal attention mask: add `-1e9` above the diagonal of every `[T,T]` block.
pub fn causal_mask(scores: &Var) -> Result<Var> {
    let s = scores.data();
    if s.ndim() != 2 || s.shape[0] != s.shape[1] {
        return Err(TensorError::InvalidShape("causal_mask needs a square [T,T] tensor".into()));
    }
    let tlen = s.shape[0];
    let mut masked = s.clone();
    for i in 0..tlen {
        for j in (i + 1)..tlen {
            masked.data[i * tlen + j] = -1e9;
        }
    }
    Ok(Var::from_op(masked, vec![scores.clone()], Rc::new(|g| vec![g.clone()])))
}

// Small helper used by GELU's derivative.
trait ZipMap {
    fn zip_map<F: Fn(f32, f32, f32) -> f32>(&self, b: &Tensor, c: &Tensor, f: F) -> Tensor;
}

impl ZipMap for Tensor {
    fn zip_map<F: Fn(f32, f32, f32) -> f32>(&self, b: &Tensor, c: &Tensor, f: F) -> Tensor {
        let data = self
            .data
            .iter()
            .zip(b.data.iter())
            .zip(c.data.iter())
            .map(|((x, y), z)| f(*x, *y, *z))
            .collect();
        Tensor::from_vec(data, self.shape.clone()).expect("same shape")
    }
}

#[allow(dead_code)]
fn _unused(a: &Var) -> f32 {
    a.data().sum()
}
