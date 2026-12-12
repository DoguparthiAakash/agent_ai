use std::fmt;

use crate::Result;

#[derive(Debug, Clone, PartialEq)]
pub enum TensorError {
    ShapeMismatch { op: &'static str, a: Vec<usize>, b: Vec<usize> },
    InvalidShape(String),
    OutOfBounds { index: usize, len: usize },
    Empty,
    NotFinite(f32),
}

impl fmt::Display for TensorError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            TensorError::ShapeMismatch { op, a, b } => {
                write!(f, "{op}: incompatible shapes {a:?} and {b:?}")
            }
            TensorError::InvalidShape(msg) => write!(f, "invalid shape: {msg}"),
            TensorError::OutOfBounds { index, len } => {
                write!(f, "index {index} out of bounds for length {len}")
            }
            TensorError::Empty => write!(f, "operation on an empty tensor"),
            TensorError::NotFinite(v) => write!(f, "non-finite value encountered: {v}"),
        }
    }
}

impl std::error::Error for TensorError {}

pub fn strides_for(shape: &[usize]) -> Vec<usize> {
    let mut strides = vec![1usize; shape.len()];
    if shape.is_empty() {
        return strides;
    }
    for i in (0..shape.len() - 1).rev() {
        strides[i] = strides[i + 1] * shape[i + 1];
    }
    strides
}

/// A dense, row-major N-dimensional array of `f32` values.
#[derive(Clone, Debug, PartialEq)]
pub struct Tensor {
    pub data: Vec<f32>,
    pub shape: Vec<usize>,
    pub strides: Vec<usize>,
}

impl Tensor {
    // ---- construction ---------------------------------------------------

    pub fn from_vec(data: Vec<f32>, shape: Vec<usize>) -> Result<Self> {
        let n: usize = shape.iter().product();
        if n != data.len() {
            return Err(TensorError::InvalidShape(format!(
                "{} values do not fit shape {:?} ({} elements)",
                data.len(),
                shape,
                n
            )));
        }
        let strides = strides_for(&shape);
        Ok(Self { data, shape, strides })
    }

    pub fn from_slice(data: &[f32], shape: Vec<usize>) -> Result<Self> {
        Self::from_vec(data.to_vec(), shape)
    }

    pub fn scalar(v: f32) -> Self {
        Self::from_vec(vec![v], vec![]).expect("scalar is valid")
    }

    pub fn zeros(shape: Vec<usize>) -> Self {
        let n: usize = shape.iter().product();
        let strides = strides_for(&shape);
        Self { data: vec![0.0; n], shape, strides }
    }

    pub fn ones(shape: Vec<usize>) -> Self {
        let mut t = Self::zeros(shape);
        t.data.iter_mut().for_each(|v| *v = 1.0);
        t
    }

    pub fn full(shape: Vec<usize>, value: f32) -> Self {
        let mut t = Self::zeros(shape);
        t.data.iter_mut().for_each(|v| *v = value);
        t
    }

    pub fn arange(n: usize) -> Self {
        Self::from_vec((0..n).map(|i| i as f32).collect(), vec![n]).expect("valid")
    }

    /// Deterministic standard-normal initialization (xorshift + Box-Muller).
    pub fn randn(shape: Vec<usize>, seed: u64) -> Self {
        let n: usize = shape.iter().product();
        let mut state = seed | 1;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 11) as f64 / ((1u64 << 53) as f64)
        };
        let mut data = Vec::with_capacity(n);
        while data.len() < n {
            let u1 = next().max(1e-12);
            let u2 = next();
            let r = (-2.0 * u1.ln()).sqrt();
            let theta = 2.0 * std::f64::consts::PI * u2;
            data.push((r * theta.cos()) as f32);
            if data.len() < n {
                data.push((r * theta.sin()) as f32);
            }
        }
        Self::from_vec(data, shape).expect("valid")
    }

    pub fn randn_scaled(shape: Vec<usize>, std: f32, seed: u64) -> Self {
        let mut t = Self::randn(shape, seed);
        t.data.iter_mut().for_each(|v| *v *= std);
        t
    }

    // ---- metadata -------------------------------------------------------

    pub fn numel(&self) -> usize {
        self.data.len()
    }

    pub fn ndim(&self) -> usize {
        self.shape.len()
    }

    pub fn dim(&self, axis: usize) -> Result<usize> {
        self.shape
            .get(axis)
            .copied()
            .ok_or_else(|| TensorError::OutOfBounds { index: axis, len: self.shape.len() })
    }

    pub fn rows(&self) -> Result<usize> {
        self.dim(0)
    }

    pub fn cols(&self) -> Result<usize> {
        if self.ndim() == 1 {
            Ok(self.shape[0])
        } else {
            self.dim(self.ndim() - 1)
        }
    }

    pub fn is_scalar(&self) -> bool {
        self.data.len() == 1
    }

    pub fn as_scalar(&self) -> Result<f32> {
        if self.data.len() != 1 {
            return Err(TensorError::InvalidShape(format!(
                "expected a scalar, got shape {:?}",
                self.shape
            )));
        }
        Ok(self.data[0])
    }

    // ---- indexing -------------------------------------------------------

    pub fn get(&self, idx: &[usize]) -> Result<f32> {
        if idx.len() != self.ndim() {
            return Err(TensorError::InvalidShape(format!(
                "index has {} dims, tensor has {}",
                idx.len(),
                self.ndim()
            )));
        }
        let mut offset = 0usize;
        for (axis, &i) in idx.iter().enumerate() {
            if i >= self.shape[axis] {
                return Err(TensorError::OutOfBounds { index: i, len: self.shape[axis] });
            }
            offset += i * self.strides[axis];
        }
        self.data
            .get(offset)
            .copied()
            .ok_or(TensorError::OutOfBounds { index: offset, len: self.data.len() })
    }

    // ---- shape transforms (copying) -------------------------------------

    pub fn reshape(&self, shape: Vec<usize>) -> Result<Self> {
        Self::from_vec(self.data.clone(), shape)
    }

    pub fn flattened(&self) -> Self {
        Self::from_vec(self.data.clone(), vec![self.data.len()]).expect("valid")
    }

    pub fn transpose2d(&self) -> Result<Self> {
        if self.ndim() != 2 {
            return Err(TensorError::InvalidShape(format!(
                "transpose2d needs a 2-D tensor, got {:?}",
                self.shape
            )));
        }
        let (r, c) = (self.shape[0], self.shape[1]);
        let mut out = vec![0.0f32; self.data.len()];
        for i in 0..r {
            for j in 0..c {
                out[j * r + i] = self.data[i * c + j];
            }
        }
        Self::from_vec(out, vec![c, r])
    }

    pub fn transpose_last_two(&self) -> Result<Self> {
        let n = self.ndim();
        if n < 2 {
            return Err(TensorError::InvalidShape("transpose needs >= 2 dims".into()));
        }
        let mut new_shape = self.shape.clone();
        new_shape.swap(n - 1, n - 2);
        let mut out = vec![0.0f32; self.data.len()];
        let inner = self.shape[n - 1];
        let outer = self.shape[n - 2];
        let batch: usize = self.shape[..n - 2].iter().product();
        for b in 0..batch {
            for i in 0..outer {
                for j in 0..inner {
                    out[b * outer * inner + j * outer + i] =
                        self.data[b * outer * inner + i * inner + j];
                }
            }
        }
        Self::from_vec(out, new_shape)
    }

    /// Reorder dimensions, e.g. `[T, H, D] -> [H, T, D]` with `[1, 0, 2]`.
    pub fn permute(&self, order: &[usize]) -> Result<Self> {
        if order.len() != self.ndim() {
            return Err(TensorError::InvalidShape(format!(
                "permutation has {} axes for {} dims",
                order.len(),
                self.ndim()
            )));
        }
        let mut seen = vec![false; order.len()];
        for &axis in order {
            if axis >= order.len() || seen[axis] {
                return Err(TensorError::InvalidShape(format!("invalid permutation {order:?}")));
            }
            seen[axis] = true;
        }
        let new_shape: Vec<usize> = order.iter().map(|&a| self.shape[a]).collect();
        let new_strides = strides_for(&new_shape);
        let total: usize = new_shape.iter().product();
        let mut out = Vec::with_capacity(total);
        let mut idx = vec![0usize; order.len()];
        for _ in 0..total {
            let mut offset = 0usize;
            for (axis, &coord) in idx.iter().enumerate() {
                offset += coord * self.strides[order[axis]];
            }
            out.push(self.data[offset]);
            for axis in (0..idx.len()).rev() {
                idx[axis] += 1;
                if idx[axis] < new_shape[axis] {
                    break;
                }
                idx[axis] = 0;
            }
        }
        let _ = new_strides;
        Self::from_vec(out, new_shape)
    }

    /// Copy a rectangular window. Ranges are `(start, end)` per dimension.
    pub fn slice(&self, ranges: &[(usize, usize)]) -> Result<Self> {
        if ranges.len() != self.ndim() {
            return Err(TensorError::InvalidShape(format!(
                "slice has {} ranges for {} dims",
                ranges.len(),
                self.ndim()
            )));
        }
        let mut new_shape = Vec::with_capacity(ranges.len());
        for (axis, &(start, end)) in ranges.iter().enumerate() {
            if start > end || end > self.shape[axis] {
                return Err(TensorError::OutOfBounds { index: end, len: self.shape[axis] });
            }
            new_shape.push(end - start);
        }
        let mut out = Vec::with_capacity(new_shape.iter().product());
        let mut idx = vec![0usize; ranges.len()];
        let total: usize = new_shape.iter().product();
        for _ in 0..total {
            let mut offset = 0;
            for axis in 0..idx.len() {
                offset += (ranges[axis].0 + idx[axis]) * self.strides[axis];
            }
            out.push(self.data[offset]);
            // increment coordinates
            for axis in (0..idx.len()).rev() {
                idx[axis] += 1;
                if idx[axis] < new_shape[axis] {
                    break;
                }
                idx[axis] = 0;
            }
        }
        Self::from_vec(out, new_shape)
    }

    /// Concatenate two tensors along `axis` (all other dims must match).
    pub fn concat(&self, other: &Self, axis: usize) -> Result<Self> {
        if self.ndim() != other.ndim() || axis >= self.ndim() {
            return Err(TensorError::ShapeMismatch {
                op: "concat",
                a: self.shape.clone(),
                b: other.shape.clone(),
            });
        }
        for d in 0..self.ndim() {
            if d != axis && self.shape[d] != other.shape[d] {
                return Err(TensorError::ShapeMismatch {
                    op: "concat",
                    a: self.shape.clone(),
                    b: other.shape.clone(),
                });
            }
        }
        let mut new_shape = self.shape.clone();
        new_shape[axis] += other.shape[axis];
        let outer: usize = self.shape[..axis].iter().product();
        let inner: usize = self.shape[axis + 1..].iter().product();
        let a_len = self.shape[axis];
        let b_len = other.shape[axis];
        let mut data = Vec::with_capacity(new_shape.iter().product());
        for o in 0..outer {
            data.extend_from_slice(&self.data[o * a_len * inner..(o + 1) * a_len * inner]);
            data.extend_from_slice(&other.data[o * b_len * inner..(o + 1) * b_len * inner]);
        }
        Self::from_vec(data, new_shape)
    }

    // ---- elementwise basics ---------------------------------------------

    pub fn map<F: Fn(f32) -> f32>(&self, f: F) -> Self {
        let mut out = self.clone();
        out.data.iter_mut().for_each(|v| *v = f(*v));
        out
    }

    pub fn map_inplace<F: Fn(f32) -> f32>(&mut self, f: F) {
        self.data.iter_mut().for_each(|v| *v = f(*v));
    }

    pub fn add_scalar(&self, v: f32) -> Self {
        self.map(|x| x + v)
    }

    pub fn mul_scalar(&self, v: f32) -> Self {
        self.map(|x| x * v)
    }

    pub fn add_inplace(&mut self, other: &Self) -> Result<()> {
        if self.shape != other.shape {
            return Err(TensorError::ShapeMismatch {
                op: "add_inplace",
                a: self.shape.clone(),
                b: other.shape.clone(),
            });
        }
        for (a, b) in self.data.iter_mut().zip(other.data.iter()) {
            *a += *b;
        }
        Ok(())
    }

    pub fn sum(&self) -> f32 {
        self.data.iter().sum()
    }

    pub fn mean(&self) -> f32 {
        self.data.iter().sum::<f32>() / self.data.len().max(1) as f32
    }

    /// Reduce along one axis, keeping the axis with length 1.
    pub fn sum_axis(&self, axis: usize) -> Result<Self> {
        if axis >= self.ndim() {
            return Err(TensorError::OutOfBounds { index: axis, len: self.ndim() });
        }
        let mut new_shape = self.shape.clone();
        new_shape[axis] = 1;
        let mut out = Self::zeros(new_shape.clone());
        let out_strides = strides_for(&new_shape);
        for (flat, &v) in self.data.iter().enumerate() {
            let mut coords = vec![0usize; self.ndim()];
            let mut rem = flat;
            for d in 0..self.ndim() {
                coords[d] = rem / self.strides[d];
                rem %= self.strides[d];
            }
            coords[axis] = 0;
            let mut off = 0;
            for d in 0..coords.len() {
                off += coords[d] * out_strides[d];
            }
            out.data[off] += v;
        }
        Ok(out)
    }

    pub fn max(&self) -> f32 {
        self.data.iter().copied().fold(f32::NEG_INFINITY, f32::max)
    }

    pub fn min(&self) -> f32 {
        self.data.iter().copied().fold(f32::INFINITY, f32::min)
    }

    pub fn argmax(&self) -> usize {
        let mut best = 0usize;
        let mut best_v = f32::NEG_INFINITY;
        for (i, &v) in self.data.iter().enumerate() {
            if v > best_v {
                best_v = v;
                best = i;
            }
        }
        best
    }

    pub fn all_finite(&self) -> bool {
        self.data.iter().all(|v| v.is_finite())
    }

    pub fn l2_norm(&self) -> f32 {
        self.data.iter().map(|v| v * v).sum::<f32>().sqrt()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn build_and_index() {
        let t = Tensor::from_vec(vec![1., 2., 3., 4., 5., 6.], vec![2, 3]).unwrap();
        assert_eq!(t.shape, vec![2, 3]);
        assert_eq!(t.strides, vec![3, 1]);
        assert_eq!(t.get(&[1, 2]).unwrap(), 6.0);
        assert!(t.get(&[2, 0]).is_err());
    }

    #[test]
    fn transpose_and_reshape() {
        let t = Tensor::from_vec(vec![1., 2., 3., 4., 5., 6.], vec![2, 3]).unwrap();
        let tt = t.transpose2d().unwrap();
        assert_eq!(tt.shape, vec![3, 2]);
        assert_eq!(tt.data, vec![1., 4., 2., 5., 3., 6.]);
        assert_eq!(t.reshape(vec![3, 2]).unwrap().shape, vec![3, 2]);
        assert!(t.reshape(vec![4, 2]).is_err());
    }

    #[test]
    fn permute_moves_heads_first() {
        // [T=2, H=2, D=2] -> [H, T, D]
        let t = Tensor::from_vec((0..8).map(|v| v as f32).collect(), vec![2, 2, 2]).unwrap();
        let p = t.permute(&[1, 0, 2]).unwrap();
        assert_eq!(p.shape, vec![2, 2, 2]);
        assert_eq!(p.data, vec![0., 1., 4., 5., 2., 3., 6., 7.]);
        assert!(t.permute(&[0, 0, 1]).is_err());
    }

    #[test]
    fn batched_transpose_last_two() {
        let t = Tensor::from_vec((0..8).map(|v| v as f32).collect(), vec![2, 2, 2]).unwrap();
        let tt = t.transpose_last_two().unwrap();
        assert_eq!(tt.data, vec![0., 2., 1., 3., 4., 6., 5., 7.]);
    }

    #[test]
    fn slicing_and_concat() {
        let t = Tensor::from_vec((0..12).map(|v| v as f32).collect(), vec![3, 4]).unwrap();
        let s = t.slice(&[(1, 3), (1, 3)]).unwrap();
        assert_eq!(s.shape, vec![2, 2]);
        assert_eq!(s.data, vec![5., 6., 9., 10.]);
        let c = s.concat(&s, 1).unwrap();
        assert_eq!(c.shape, vec![2, 4]);
        assert_eq!(c.data, vec![5., 6., 5., 6., 9., 10., 9., 10.]);
    }

    #[test]
    fn reductions() {
        let t = Tensor::from_vec(vec![1., 2., 3., 4., 5., 6.], vec![2, 3]).unwrap();
        let s = t.sum_axis(1).unwrap();
        assert_eq!(s.shape, vec![2, 1]);
        assert_eq!(s.data, vec![6., 15.]);
        assert_eq!(t.sum(), 21.0);
        assert_eq!(t.argmax(), 5);
        assert_eq!(t.max(), 6.0);
    }

    #[test]
    fn random_is_deterministic_and_finite() {
        let a = Tensor::randn(vec![64, 32], 42);
        let b = Tensor::randn(vec![64, 32], 42);
        assert_eq!(a.data, b.data);
        assert!(a.all_finite());
        let mean = a.mean();
        assert!(mean.abs() < 0.2, "mean was {mean}");
    }
}
