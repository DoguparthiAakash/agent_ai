//! Core tensor operations used by the Transformer and training code.

use crate::simd;
use crate::tensor::{strides_for, Tensor, TensorError};
use crate::Result;
use rayon::prelude::*;

// ---------------------------------------------------------------------------
// Broadcasting
// ---------------------------------------------------------------------------

pub fn broadcast_shape(a: &[usize], b: &[usize]) -> Result<Vec<usize>> {
    let rank = a.len().max(b.len());
    let mut out = vec![1usize; rank];
    for i in 0..rank {
        let ad = *a.get(a.len().wrapping_sub(rank - i)).unwrap_or(&1);
        let bd = *b.get(b.len().wrapping_sub(rank - i)).unwrap_or(&1);
        if ad != bd && ad != 1 && bd != 1 {
            return Err(TensorError::ShapeMismatch {
                op: "broadcast",
                a: a.to_vec(),
                b: b.to_vec(),
            });
        }
        out[i] = ad.max(bd);
    }
    Ok(out)
}

fn effective_strides(shape: &[usize], out: &[usize]) -> Vec<usize> {
    let mut result = vec![0usize; out.len()];
    let base = out.len() - shape.len();
    let s = strides_for(shape);
    for i in 0..shape.len() {
        if shape[i] == 1 {
            result[base + i] = 0;
        } else {
            result[base + i] = s[i];
        }
    }
    result
}

fn elementwise_binary<F>(a: &Tensor, b: &Tensor, op: &'static str, f: F) -> Result<Tensor>
where
    F: Fn(f32, f32) -> f32 + Sync,
{
    let out_shape = broadcast_shape(&a.shape, &b.shape)?;
    let out_strides = strides_for(&out_shape);
    let a_strides = effective_strides(&a.shape, &out_shape);
    let b_strides = effective_strides(&b.shape, &out_shape);
    let total: usize = out_shape.iter().product();
    let data: Vec<f32> = (0..total)
        .into_par_iter()
        .map(|flat| {
            let mut ai = 0usize;
            let mut bi = 0usize;
            let mut rem = flat;
            for d in 0..out_shape.len() {
                let coord = rem / out_strides[d];
                rem %= out_strides[d];
                ai += coord * a_strides[d];
                bi += coord * b_strides[d];
            }
            f(a.data[ai], b.data[bi])
        })
        .collect();
    let _ = op;
    Tensor::from_vec(data, out_shape)
}

pub fn add(a: &Tensor, b: &Tensor) -> Result<Tensor> {
    elementwise_binary(a, b, "add", |x, y| x + y)
}

pub fn sub(a: &Tensor, b: &Tensor) -> Result<Tensor> {
    elementwise_binary(a, b, "sub", |x, y| x - y)
}

pub fn mul(a: &Tensor, b: &Tensor) -> Result<Tensor> {
    elementwise_binary(a, b, "mul", |x, y| x * y)
}

pub fn div(a: &Tensor, b: &Tensor) -> Result<Tensor> {
    elementwise_binary(a, b, "div", |x, y| x / y)
}

// ---------------------------------------------------------------------------
// Matrix multiplication
// ---------------------------------------------------------------------------

/// Matrix multiply. Supports `[M,K] x [K,N]` and batched `[B,M,K] x [B,K,N]`.
pub fn matmul(a: &Tensor, b: &Tensor) -> Result<Tensor> {
    match (a.ndim(), b.ndim()) {
        (2, 2) => {
            let (m, k) = (a.shape[0], a.shape[1]);
            if b.shape[0] != k {
                return Err(TensorError::ShapeMismatch {
                    op: "matmul",
                    a: a.shape.clone(),
                    b: b.shape.clone(),
                });
            }
            let n = b.shape[1];
            let bt = b.transpose2d()?;
            let bt_data = &bt.data;
            let a_data = &a.data;
            let data: Vec<f32> = (0..m)
                .into_par_iter()
                .flat_map_iter(|i| {
                    let row = &a_data[i * k..(i + 1) * k];
                    (0..n).map(move |j| simd::dot(row, &bt_data[j * k..(j + 1) * k]))
                })
                .collect();
            Tensor::from_vec(data, vec![m, n])
        }
        (3, 3) => {
            let (batch, m, k) = (a.shape[0], a.shape[1], a.shape[2]);
            if b.shape[0] != batch || b.shape[1] != k {
                return Err(TensorError::ShapeMismatch {
                    op: "batched matmul",
                    a: a.shape.clone(),
                    b: b.shape.clone(),
                });
            }
            let n = b.shape[2];
            let mut out = Tensor::zeros(vec![batch, m, n]);
            let results: Vec<Vec<f32>> = (0..batch)
                .into_par_iter()
                .map(|bi| {
                    let a_off = bi * m * k;
                    let b_off = bi * k * n;
                    let mut acc = vec![0.0f32; m * n];
                    for i in 0..m {
                        let row = &a.data[a_off + i * k..a_off + (i + 1) * k];
                        for j in 0..n {
                            let mut s = 0.0;
                            for kk in 0..k {
                                s += row[kk] * b.data[b_off + kk * n + j];
                            }
                            acc[i * n + j] = s;
                        }
                    }
                    acc
                })
                .collect();
            for (bi, acc) in results.into_iter().enumerate() {
                out.data[bi * m * n..(bi + 1) * m * n].copy_from_slice(&acc);
            }
            Ok(out)
        }
        _ => Err(TensorError::ShapeMismatch {
            op: "matmul",
            a: a.shape.clone(),
            b: b.shape.clone(),
        }),
    }
}

/// Row-major linear layer: `x [T, in] * weight [out, in]^T`.
pub fn linear(x: &Tensor, weight: &Tensor) -> Result<Tensor> {
    let wt = weight.transpose2d()?;
    matmul(x, &wt)
}

// ---------------------------------------------------------------------------
// Activations
// ---------------------------------------------------------------------------

pub fn relu(t: &Tensor) -> Tensor {
    t.map(|v| v.max(0.0))
}

pub fn tanh(t: &Tensor) -> Tensor {
    t.map(f32::tanh)
}

pub fn sigmoid(t: &Tensor) -> Tensor {
    t.map(|v| 1.0 / (1.0 + (-v).exp()))
}

pub fn silu(t: &Tensor) -> Tensor {
    t.map(|v| v / (1.0 + (-v).exp()))
}

pub fn gelu(t: &Tensor) -> Tensor {
    // Tanh approximation, as used by GPT-2.
    t.map(|v| {
        0.5 * v * (1.0 + (0.797_884_6 * (v + 0.044_715 * v * v * v)).tanh())
    })
}

pub fn exp(t: &Tensor) -> Tensor {
    t.map(f32::exp)
}

pub fn log(t: &Tensor) -> Tensor {
    t.map(|v| v.max(1e-12).ln())
}

pub fn sqrt(t: &Tensor) -> Tensor {
    t.map(|v| v.max(0.0).sqrt())
}

pub fn powf(t: &Tensor, p: f32) -> Tensor {
    t.map(|v| v.powf(p))
}

// ---------------------------------------------------------------------------
// Normalization and softmax (last dimension)
// ---------------------------------------------------------------------------

/// Numerically stable softmax over the last dimension.
pub fn softmax(t: &Tensor) -> Result<Tensor> {
    if t.data.is_empty() {
        return Err(TensorError::Empty);
    }
    let row = t.shape.last().copied().unwrap_or(1);
    let mut out = t.clone();
    for chunk in out.data.chunks_mut(row) {
        let max = chunk.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut sum = 0.0f32;
        for v in chunk.iter_mut() {
            *v = (*v - max).exp();
            sum += *v;
        }
        let inv = if sum > 0.0 { 1.0 / sum } else { 0.0 };
        for v in chunk.iter_mut() {
            *v *= inv;
        }
    }
    Ok(out)
}

/// Exact log-softmax: `x - logsumexp(x)`.
pub fn log_softmax(t: &Tensor) -> Result<Tensor> {
    let row = t.shape.last().copied().unwrap_or(1);
    let mut out = t.clone();
    for chunk in out.data.chunks_mut(row) {
        let max = chunk.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let sum: f32 = chunk.iter().map(|v| (v - max).exp()).sum();
        let log_sum = sum.max(1e-12).ln();
        for v in chunk.iter_mut() {
            *v = *v - max - log_sum;
        }
    }
    Ok(out)
}

/// RMS normalization over the last axis: `x / sqrt(mean(x^2)+eps) * weight`.
pub fn rmsnorm(x: &Tensor, weight: &Tensor, eps: f32) -> Result<Tensor> {
    let hidden = x.shape.last().copied().unwrap_or(0);
    if hidden == 0 || x.data.len() % hidden != 0 {
        return Err(TensorError::InvalidShape("rmsnorm input not divisible by last dim".into()));
    }
    if weight.numel() != hidden {
        return Err(TensorError::ShapeMismatch {
            op: "rmsnorm",
            a: x.shape.clone(),
            b: weight.shape.clone(),
        });
    }
    let mut out = x.clone();
    for chunk in out.data.chunks_mut(hidden) {
        let mean_sq = chunk.iter().map(|v| v * v).sum::<f32>() / hidden as f32;
        let inv = 1.0 / (mean_sq + eps).sqrt();
        for (v, w) in chunk.iter_mut().zip(weight.data.iter()) {
            *v = *v * inv * *w;
        }
    }
    Ok(out)
}

pub fn layer_norm(x: &Tensor, weight: &Tensor, bias: &Tensor, eps: f32) -> Result<Tensor> {
    let hidden = x.shape.last().copied().unwrap_or(0);
    let mut out = x.clone();
    for chunk in out.data.chunks_mut(hidden) {
        let mean = chunk.iter().sum::<f32>() / hidden as f32;
        let var = chunk.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / hidden as f32;
        let inv = 1.0 / (var + eps).sqrt();
        for (i, v) in chunk.iter_mut().enumerate() {
            *v = (*v - mean) * inv * weight.data[i] + bias.data[i];
        }
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// Loss
// ---------------------------------------------------------------------------

/// Mean cross-entropy over rows of logits with integer targets.
pub fn cross_entropy(logits: &Tensor, targets: &[usize]) -> Result<f32> {
    if logits.ndim() != 2 {
        return Err(TensorError::InvalidShape("cross_entropy needs [N, V] logits".into()));
    }
    let (n, v) = (logits.shape[0], logits.shape[1]);
    if targets.len() != n {
        return Err(TensorError::ShapeMismatch {
            op: "cross_entropy",
            a: logits.shape.clone(),
            b: vec![targets.len()],
        });
    }
    let mut total = 0.0f64;
    for i in 0..n {
        let row = &logits.data[i * v..(i + 1) * v];
        let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let sum: f32 = row.iter().map(|v| (v - max).exp()).sum();
        let log_sum = sum.ln();
        let t = targets[i];
        if t >= v {
            return Err(TensorError::OutOfBounds { index: t, len: v });
        }
        let log_prob = row[t] - max - log_sum;
        total -= log_prob as f64;
    }
    Ok((total / n as f64) as f32)
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn approx(a: &[f32], b: &[f32], tol: f32) {
        assert_eq!(a.len(), b.len(), "length mismatch");
        for (i, (x, y)) in a.iter().zip(b.iter()).enumerate() {
            assert!((x - y).abs() <= tol, "index {i}: {x} vs {y}");
        }
    }

    #[test]
    fn matmul_matches_reference() {
        let a = Tensor::from_vec(vec![1., 2., 3., 4., 5., 6.], vec![2, 3]).unwrap();
        let b = Tensor::from_vec(vec![7., 8., 9., 10., 11., 12.], vec![3, 2]).unwrap();
        let c = matmul(&a, &b).unwrap();
        assert_eq!(c.shape, vec![2, 2]);
        approx(&c.data, &[58., 64., 139., 154.], 1e-4);
    }

    #[test]
    fn batched_matmul() {
        let a = Tensor::from_vec(vec![1., 2., 3., 4., 5., 6., 7., 8.], vec![2, 2, 2]).unwrap();
        let b = Tensor::from_vec(vec![1., 0., 0., 1., 2., 0., 0., 2.], vec![2, 2, 2]).unwrap();
        let c = matmul(&a, &b).unwrap();
        // batch 0 is multiplied by the identity, batch 1 by 2*I
        approx(&c.data, &[1., 2., 3., 4., 10., 12., 14., 16.], 1e-4);
    }

    #[test]
    fn broadcast_add() {
        let a = Tensor::from_vec(vec![1., 2., 3., 4., 5., 6.], vec![2, 3]).unwrap();
        let b = Tensor::from_vec(vec![10., 20., 30.], vec![3]).unwrap();
        let c = add(&a, &b).unwrap();
        approx(&c.data, &[11., 22., 33., 14., 25., 36.], 1e-5);
        assert!(add(&a, &Tensor::zeros(vec![4])).is_err());
    }

    #[test]
    fn softmax_properties() {
        let t = Tensor::from_vec(vec![1., 2., 3., 0., 0., 0.], vec![2, 3]).unwrap();
        let s = softmax(&t).unwrap();
        for row in s.data.chunks(3) {
            let sum: f32 = row.iter().sum();
            assert!((sum - 1.0).abs() < 1e-5);
        }
        assert!(s.data[2] > s.data[1] && s.data[1] > s.data[0]);
    }

    #[test]
    fn log_softmax_sums_to_one_in_prob_space() {
        let t = Tensor::from_vec(vec![0.5, -1.0, 2.0, 1.0], vec![1, 4]).unwrap();
        let ls = log_softmax(&t).unwrap();
        let sum: f32 = ls.data.iter().map(|v| v.exp()).sum();
        assert!((sum - 1.0).abs() < 1e-5);
    }

    #[test]
    fn activations() {
        let t = Tensor::from_vec(vec![-1., 0., 1.], vec![3]).unwrap();
        approx(&relu(&t).data, &[0., 0., 1.], 1e-6);
        approx(&silu(&Tensor::from_vec(vec![0.], vec![1]).unwrap()).data, &[0.], 1e-6);
        assert!((gelu(&Tensor::from_vec(vec![1.0], vec![1]).unwrap()).data[0] - 0.8412).abs() < 1e-3);
        assert!((sigmoid(&t).data[1] - 0.5).abs() < 1e-6);
    }

    #[test]
    fn rmsnorm_scales_to_unit_rms() {
        let x = Tensor::from_vec(vec![1., 2., 3., 4.], vec![1, 4]).unwrap();
        let w = Tensor::ones(vec![4]);
        let y = rmsnorm(&x, &w, 1e-6).unwrap();
        let rms = (y.data.iter().map(|v| v * v).sum::<f32>() / 4.0).sqrt();
        assert!((rms - 1.0).abs() < 1e-4);
    }

    #[test]
    fn cross_entropy_uniform_logits() {
        let logits = Tensor::zeros(vec![2, 5]);
        let loss = cross_entropy(&logits, &[0, 3]).unwrap();
        assert!((loss - 5f32.ln()).abs() < 1e-5);
        assert!(cross_entropy(&logits, &[9]).is_err());
    }

    #[test]
    fn linear_layer() {
        let x = Tensor::from_vec(vec![1., 2.], vec![1, 2]).unwrap();
        let w = Tensor::from_vec(vec![1., 0., 0., 1., 1., 1.], vec![3, 2]).unwrap();
        let y = linear(&x, &w).unwrap();
        approx(&y.data, &[1., 2., 3.], 1e-5);
    }
}
