//! Reverse-mode automatic differentiation.
//!
//! The graph is built from `Var` handles. Each node stores its value, an
//! optional gradient and a closure that maps the output gradient to the
//! gradients of its parents. Backpropagation walks nodes in reverse creation
//! order, which is a valid topological order because parents always exist
//! before their children.
//!
//! Supported operation set (see `ops.rs`): add, sub, mul, scale, matmul
//! (2-D), transpose, sum, mean, exp, log, relu, tanh, sigmoid, softmax,
//! RMSNorm, embedding lookup and cross-entropy. This is enough for the
//! educational networks in `aether-nn` and `aether-training`; for large
//! models use the Python/PyTorch engine.

pub mod ops;
pub mod optim;

use std::cell::{Cell, RefCell};
use std::rc::Rc;
use std::sync::atomic::{AtomicUsize, Ordering};

use aether_tensor::{Tensor, TensorError};

use aether_tensor::Result;

static NEXT_ID: AtomicUsize = AtomicUsize::new(0);

type BackwardFn = Rc<dyn Fn(&Tensor) -> Vec<Tensor>>;

pub struct Node {
    pub id: usize,
    pub data: Tensor,
    pub grad: Option<Tensor>,
    pub parents: Vec<Var>,
    pub backward: Option<BackwardFn>,
    pub requires_grad: bool,
}

/// A differentiable value: a handle to one graph node.
#[derive(Clone)]
pub struct Var(Rc<RefCell<Node>>);

impl std::fmt::Debug for Var {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let n = self.0.borrow();
        write!(f, "Var(id={}, shape={:?})", n.id, n.data.shape)
    }
}

impl Var {
    pub fn new(data: Tensor) -> Self {
        Self::with_requires_grad(data, true)
    }

    pub fn leaf(data: Tensor, requires_grad: bool) -> Self {
        Self::with_requires_grad(data, requires_grad)
    }

    fn with_requires_grad(data: Tensor, requires_grad: bool) -> Self {
        let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
        Var(Rc::new(RefCell::new(Node {
            id,
            data,
            grad: None,
            parents: Vec::new(),
            backward: None,
            requires_grad,
        })))
    }

    pub fn from_op(data: Tensor, parents: Vec<Var>, backward: BackwardFn) -> Self {
        let requires = parents.iter().any(|p| p.0.borrow().requires_grad);
        let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
        Var(Rc::new(RefCell::new(Node {
            id,
            data,
            grad: None,
            parents,
            backward: Some(backward),
            requires_grad: requires,
        })))
    }

    pub fn id(&self) -> usize {
        self.0.borrow().id
    }

    pub fn data(&self) -> Tensor {
        self.0.borrow().data.clone()
    }

    pub fn data_ref<T, F: FnOnce(&Tensor) -> T>(&self, f: F) -> T {
        let n = self.0.borrow();
        f(&n.data)
    }

    pub fn shape(&self) -> Vec<usize> {
        self.0.borrow().data.shape.clone()
    }

    pub fn set_data(&self, data: Tensor) {
        self.0.borrow_mut().data = data;
    }

    pub fn grad(&self) -> Option<Tensor> {
        self.0.borrow().grad.clone()
    }

    pub fn requires_grad(&self) -> bool {
        self.0.borrow().requires_grad
    }

    pub fn zero_grad(&self) {
        self.0.borrow_mut().grad = None;
    }

    pub fn accumulate_grad(&self, g: Tensor) {
        let mut node = self.0.borrow_mut();
        node.grad = Some(match node.grad.take() {
            Some(existing) => {
                if existing.shape == g.shape {
                    let mut out = existing;
                    for (a, b) in out.data.iter_mut().zip(g.data.iter()) {
                        *a += *b;
                    }
                    out
                } else {
                    g
                }
            }
            None => g,
        });
    }

    /// Run backpropagation from this node (usually a scalar loss).
    pub fn backward(&self) {
        let mut order: Vec<Var> = Vec::new();
        let mut seen: Vec<usize> = Vec::new();
        collect(self, &mut order, &mut seen);
        order.sort_by_key(|v| v.id());
        self.zero_grad();
        let shape = self.shape();
        self.accumulate_grad(Tensor::ones(shape));

        for var in order.iter().rev() {
            let (grad, parents, backward) = {
                let node = var.0.borrow();
                (node.grad.clone(), node.parents.clone(), node.backward.clone())
            };
            let Some(g) = grad else { continue };
            if let Some(f) = backward {
                let grads = f(&g);
                for (parent, pg) in parents.iter().zip(grads.into_iter()) {
                    if parent.requires_grad() {
                        parent.accumulate_grad(pg);
                    }
                }
            }
        }
    }

    /// Detach from the graph, keeping the value.
    pub fn detach(&self) -> Var {
        Var::leaf(self.data(), false)
    }

    // ---- fluent operation helpers --------------------------------------

    pub fn add(&self, other: &Var) -> Result<Var> {
        ops::add(self, other)
    }

    pub fn sub(&self, other: &Var) -> Result<Var> {
        ops::sub(self, other)
    }

    pub fn mul(&self, other: &Var) -> Result<Var> {
        ops::mul(self, other)
    }

    pub fn matmul(&self, other: &Var) -> Result<Var> {
        ops::matmul(self, other)
    }

    pub fn scale(&self, factor: f32) -> Result<Var> {
        ops::scale(self, factor)
    }

    pub fn sum(&self) -> Result<Var> {
        ops::sum(self)
    }

    pub fn mean(&self) -> Result<Var> {
        ops::mean(self)
    }

    pub fn exp(&self) -> Result<Var> {
        ops::exp(self)
    }

    pub fn log(&self) -> Result<Var> {
        ops::log(self)
    }

    pub fn relu(&self) -> Result<Var> {
        ops::relu(self)
    }

    pub fn tanh(&self) -> Result<Var> {
        ops::tanh(self)
    }

    pub fn sigmoid(&self) -> Result<Var> {
        ops::sigmoid(self)
    }

    pub fn gelu(&self) -> Result<Var> {
        ops::gelu(self)
    }

    pub fn softmax(&self) -> Result<Var> {
        ops::softmax(self)
    }

    pub fn transpose2d(&self) -> Result<Var> {
        ops::transpose2d(self)
    }
}

fn collect(var: &Var, order: &mut Vec<Var>, seen: &mut Vec<usize>) {
    let id = var.id();
    if seen.contains(&id) {
        return;
    }
    seen.push(id);
    let parents = var.0.borrow().parents.clone();
    for p in &parents {
        collect(p, order, seen);
    }
    order.push(var.clone());
}

/// Count of graph nodes created so far (useful in tests and diagnostics).
pub fn node_count() -> usize {
    NEXT_ID.load(Ordering::Relaxed)
}

/// Number of live nodes in the graph reachable from `root`.
pub fn graph_size(root: &Var) -> usize {
    let mut order = Vec::new();
    let mut seen = Vec::new();
    collect(root, &mut order, &mut seen);
    order.len()
}

pub use ops::{embedding, mse_loss};
pub use optim::{AdamW, Sgd};

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use aether_tensor::Tensor;

    fn v(data: Vec<f32>, shape: Vec<usize>) -> Var {
        Var::new(Tensor::from_vec(data, shape).unwrap())
    }

    #[test]
    fn simple_gradient() {
        let x = v(vec![2.0, 3.0], vec![1, 2]);
        let y = ops::mul(&x, &x).unwrap().sum().unwrap();
        y.backward();
        let g = x.grad().unwrap();
        assert_eq!(g.data, vec![4.0, 6.0]);
    }

    #[test]
    fn matmul_gradient_matches_finite_difference() {
        let a = v(vec![0.5, -1.0, 2.0, 0.25, 1.5, -0.5], vec![2, 3]);
        let b = v(vec![0.1, 0.2, -0.3, 0.4, 0.5, -0.6], vec![3, 2]);
        let loss = |av: &Var| ops::matmul(av, &b).unwrap().sum().unwrap();
        let out = loss(&a);
        out.backward();
        let analytic = a.grad().unwrap();
        let eps = 1e-3;
        for i in 0..a.data().data.len() {
            let mut data = a.data().data.clone();
            data[i] += eps;
            let plus = loss(&Var::leaf(Tensor::from_vec(data.clone(), vec![2, 3]).unwrap(), false))
                .data()
                .as_scalar()
                .unwrap();
            data[i] -= 2.0 * eps;
            let minus = loss(&Var::leaf(Tensor::from_vec(data, vec![2, 3]).unwrap(), false))
                .data()
                .as_scalar()
                .unwrap();
            let numeric = (plus - minus) / (2.0 * eps);
            assert!(
                (numeric - analytic.data[i]).abs() < 2e-2,
                "index {i}: numeric {numeric} analytic {}",
                analytic.data[i]
            );
        }
    }

    #[test]
    fn softmax_gradient_sums_to_zero() {
        let x = v(vec![1.0, 2.0, 3.0], vec![1, 3]);
        let s = ops::softmax(&x).unwrap();
        // 0.5 * sum(p^2) has a well-defined gradient.
        let p = ops::mul(&s, &s).unwrap().sum().unwrap().scale(0.5).unwrap();
        p.backward();
        let g = x.grad().unwrap();
        assert!(g.data.iter().sum::<f32>().abs() < 1e-6);
    }

    #[test]
    fn rmsnorm_gradient_finite_difference() {
        let x = v(vec![1.0, -2.0, 0.5], vec![1, 3]);
        let w = v(vec![1.0, 0.5, 2.0], vec![3]);
        let loss = |xv: &Var| {
            let y = ops::rmsnorm(xv, &w, 1e-6).unwrap();
            ops::mul(&y, &y).unwrap().sum().unwrap()
        };
        loss(&x).backward();
        let analytic = x.grad().unwrap();
        let eps = 1e-3;
        for i in 0..3 {
            let mut data = x.data().data.clone();
            data[i] += eps;
            let plus = loss(&Var::leaf(Tensor::from_vec(data.clone(), vec![1, 3]).unwrap(), false))
                .data()
                .as_scalar()
                .unwrap();
            data[i] -= 2.0 * eps;
            let minus = loss(&Var::leaf(Tensor::from_vec(data, vec![1, 3]).unwrap(), false))
                .data()
                .as_scalar()
                .unwrap();
            let numeric = (plus - minus) / (2.0 * eps);
            assert!(
                (numeric - analytic.data[i]).abs() < 5e-2,
                "index {i}: numeric {numeric} analytic {}",
                analytic.data[i]
            );
        }
    }

    #[test]
    fn cross_entropy_gradient() {
        let logits = v(vec![0.5, 1.0, -0.5, 0.0], vec![2, 2]);
        let loss = ops::cross_entropy(&logits, &[0, 1]).unwrap();
        loss.backward();
        let g = logits.grad().unwrap();
        assert_eq!(g.shape, vec![2, 2]);
        assert!((g.data[0] + g.data[1]).abs() < 1e-6);
    }

    #[test]
    fn embedding_gradient_accumulates() {
        let w = v(vec![0.0; 6], vec![3, 2]);
        let out = embedding(&w, &[0, 2, 0]).unwrap();
        let loss = out.sum().unwrap();
        loss.backward();
        let g = w.grad().unwrap();
        assert_eq!(g.data, vec![2.0, 2.0, 0.0, 0.0, 1.0, 1.0]);
    }

    #[test]
    fn broadcast_gradient_is_reduced() {
        let a = v(vec![1.0, 2.0], vec![1, 2]);
        let b = v(vec![10.0, 20.0], vec![1, 2]);
        let y = ops::add(&a, &b).unwrap().sum().unwrap();
        y.backward();
        assert_eq!(a.grad().unwrap().data, vec![1.0, 1.0]);
    }
}
