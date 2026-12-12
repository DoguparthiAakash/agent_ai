//! Complete training tasks on the native engine.

use std::time::Instant;

use aether_autograd::{ops, Var};
use aether_nn::{parameter_count, Embedding, Linear, Optimizer, RmsNorm};
use aether_tensor::{Tensor, TensorError};
use serde_json::json;

use crate::{Rng, TrainReport};

const SAMPLE_TEXT: &str = "the harbor bell rings twice. the navigator records the quiet signal at the harbor. \
the observatory opens at dawn. the archivist labels an old map near the river. \
a careful plan was logged in the observatory after the storm. \
fact: the antenna points north. fact: the river freezes in winter. \
question: what is twelve plus seven? answer: nineteen. \
the engineer repairs a broken antenna on the upper deck before sunrise. ";

pub fn sample_text() -> &'static str {
    SAMPLE_TEXT
}

// ---------------------------------------------------------------------------
// Linear regression
// ---------------------------------------------------------------------------

pub fn linear_regression(steps: usize) -> Result<TrainReport, TensorError> {
    let start = Instant::now();
    let layer = Linear::new(1, 1, 11);
    let params = layer.parameters();
    let mut opt = Optimizer::adam(params.clone(), 0.1);
    let xs: Vec<f32> = (0..64).map(|i| (i as f32 - 32.0) / 16.0).collect();
    let ys: Vec<f32> = xs.iter().map(|x| 3.0 * x - 0.7).collect();
    let x = Var::leaf(Tensor::from_vec(xs.clone(), vec![xs.len(), 1])?, false);
    let target = Tensor::from_vec(ys, vec![xs.len(), 1])?;
    let mut initial = 0.0;
    let mut final_loss = 0.0;
    for step in 0..steps {
        opt.zero_grad();
        let pred = layer.forward(&x)?;
        let loss = ops::mse_loss(&pred, &target)?;
        if step == 0 {
            initial = loss.data().as_scalar()?;
        }
        final_loss = loss.data().as_scalar()?;
        loss.backward();
        opt.step();
    }
    let w = layer.weight.data();
    Ok(TrainReport {
        task: "linear".into(),
        steps,
        initial_loss: initial,
        final_loss,
        seconds: start.elapsed().as_secs_f32(),
        parameters: parameter_count(&params),
        extra: json!({"weight": w.data[0], "bias": layer.bias.as_ref().map(|b| b.data().data[0])}),
    })
}

// ---------------------------------------------------------------------------
// XOR classification
// ---------------------------------------------------------------------------

pub fn xor(steps: usize) -> Result<TrainReport, TensorError> {
    let start = Instant::now();
    let input = Var::leaf(
        Tensor::from_vec(vec![0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0], vec![4, 2])?,
        false,
    );
    let target = Tensor::from_vec(vec![0.0, 1.0, 1.0, 0.0], vec![4, 1])?;
    let l1 = Linear::new(2, 8, 21);
    let l2 = Linear::new(8, 1, 22);
    let mut params = l1.parameters();
    params.extend(l2.parameters());
    let mut opt = Optimizer::adam(params.clone(), 0.05);
    let mut initial = 0.0;
    let mut final_loss = 0.0;
    for step in 0..steps {
        opt.zero_grad();
        let h = aether_nn::tanh(&l1.forward(&input)?)?;
        let logits = l2.forward(&h)?;
        let loss = ops::mse_loss(&aether_nn::sigmoid(&logits)?, &target)?;
        if step == 0 {
            initial = loss.data().as_scalar()?;
        }
        final_loss = loss.data().as_scalar()?;
        loss.backward();
        opt.step();
    }
    let pred = aether_nn::sigmoid(&l2.forward(&aether_nn::tanh(&l1.forward(&input)?)?)?)?;
    let correct = pred
        .data()
        .data
        .iter()
        .zip([0.0f32, 1.0, 1.0, 0.0])
        .filter(|(p, t)| ((**p > 0.5) as i32 as f32 - *t).abs() < 0.5)
        .count();
    Ok(TrainReport {
        task: "xor".into(),
        steps,
        initial_loss: initial,
        final_loss,
        seconds: start.elapsed().as_secs_f32(),
        parameters: parameter_count(&params),
        extra: json!({"accuracy": correct as f32 / 4.0, "predictions": pred.data().data}),
    })
}

// ---------------------------------------------------------------------------
// Multilayer perceptron on a synthetic three-class spiral
// ---------------------------------------------------------------------------

fn spiral_dataset(n_per_class: usize, seed: u64) -> (Tensor, Vec<usize>) {
    let mut rng = Rng::new(seed);
    let mut xs = Vec::with_capacity(n_per_class * 3 * 2);
    let mut labels = Vec::with_capacity(n_per_class * 3);
    for class in 0..3 {
        for i in 0..n_per_class {
            let r = i as f32 / n_per_class as f32;
            let theta = (class as f32) * 2.0 * std::f32::consts::PI / 3.0
                + r * 3.6
                + (rng.uniform() - 0.5) * 0.25;
            xs.push(r * theta.cos());
            xs.push(r * theta.sin());
            labels.push(class);
        }
    }
    (Tensor::from_vec(xs, vec![labels.len(), 2]).expect("valid"), labels)
}

pub fn mlp(steps: usize) -> Result<TrainReport, TensorError> {
    let start = Instant::now();
    let (x_data, labels) = spiral_dataset(40, 5);
    let x = Var::leaf(x_data, false);
    let n = labels.len();
    let target = Var::leaf(
        Tensor::from_vec(labels.iter().map(|&l| l as f32).collect(), vec![n])?,
        false,
    );
    let l1 = Linear::new(2, 24, 31);
    let l2 = Linear::new(24, 3, 32);
    let mut params = l1.parameters();
    params.extend(l2.parameters());
    let mut opt = Optimizer::adam(params.clone(), 0.01);
    let mut initial = 0.0;
    let mut final_loss = 0.0;
    let _ = target;
    for step in 0..steps {
        opt.zero_grad();
        let h = aether_nn::relu(&l1.forward(&x)?)?;
        let logits = l2.forward(&h)?;
        let loss = ops::cross_entropy(&logits, &labels)?;
        if step == 0 {
            initial = loss.data().as_scalar()?;
        }
        final_loss = loss.data().as_scalar()?;
        loss.backward();
        opt.step();
    }
    let logits = l2.forward(&aether_nn::relu(&l1.forward(&x)?)?)?;
    let probs = logits.data();
    let mut correct = 0;
    for row in 0..n {
        let slice = &probs.data[row * 3..(row + 1) * 3];
        let mut best = 0;
        for j in 1..3 {
            if slice[j] > slice[best] {
                best = j;
            }
        }
        if best == labels[row] {
            correct += 1;
        }
    }
    Ok(TrainReport {
        task: "mlp".into(),
        steps,
        initial_loss: initial,
        final_loss,
        seconds: start.elapsed().as_secs_f32(),
        parameters: parameter_count(&params),
        extra: json!({"accuracy": correct as f32 / n as f32, "samples": n}),
    })
}

// ---------------------------------------------------------------------------
// Character-level language model
// ---------------------------------------------------------------------------

struct CharLm {
    vocab: Vec<char>,
    embedding: Embedding,
    l1: Linear,
    l2: Linear,
}

impl CharLm {
    fn new(vocab_size: usize, dim: usize, hidden: usize) -> Self {
        Self {
            vocab: Vec::new(),
            embedding: Embedding::new(vocab_size, dim, 41),
            l1: Linear::new(dim, hidden, 42),
            l2: Linear::new(hidden, vocab_size, 43),
        }
    }

    fn parameters(&self) -> Vec<Var> {
        let mut p = self.embedding.parameters();
        p.extend(self.l1.parameters());
        p.extend(self.l2.parameters());
        p
    }

    fn logits(&self, ids: &[usize]) -> Result<Var, TensorError> {
        let x = self.embedding.forward(ids)?;
        let h = aether_nn::tanh(&self.l1.forward(&x)?)?;
        self.l2.forward(&h)
    }
}

pub fn char_lm(steps: usize, context: usize, hidden: usize) -> Result<TrainReport, TensorError> {
    let start = Instant::now();
    let text = SAMPLE_TEXT.repeat(6);
    let mut vocab: Vec<char> = text.chars().collect::<std::collections::BTreeSet<_>>().into_iter().collect();
    vocab.sort();
    let index: std::collections::HashMap<char, usize> =
        vocab.iter().enumerate().map(|(i, c)| (*c, i)).collect();
    let chars: Vec<char> = text.chars().collect();
    let mut rng = Rng::new(99);
    let model = CharLm::new(vocab.len(), 32, hidden);
    let params = model.parameters();
    let mut opt = Optimizer::adam(params.clone(), 0.003);
    let mut initial = 0.0;
    let mut final_loss = 0.0;
    for step in 0..steps {
        let start_idx = rng.range(0, chars.len() - context - 1);
        let ids: Vec<usize> = chars[start_idx..start_idx + context]
            .iter()
            .map(|c| index[c])
            .collect();
        let targets: Vec<usize> = chars[start_idx + 1..start_idx + 1 + context]
            .iter()
            .map(|c| index[c])
            .collect();
        opt.zero_grad();
        let logits = model.logits(&ids)?;
        let loss = ops::cross_entropy(&logits, &targets)?;
        if step == 0 {
            initial = loss.data().as_scalar()?;
        }
        final_loss = loss.data().as_scalar()?;
        loss.backward();
        opt.step();
    }
    let ids: Vec<usize> = chars[..context].iter().map(|c| index[c]).collect();
    let mut generated = String::new();
    let mut ctx = ids;
    for _ in 0..40 {
        let logits = model.logits(&ctx)?;
        let data = logits.data();
        let row = &data.data[(ctx.len() - 1) * vocab.len()..ctx.len() * vocab.len()];
        let mut best = 0;
        for j in 1..row.len() {
            if row[j] > row[best] {
                best = j;
            }
        }
        generated.push(vocab[best]);
        ctx.remove(0);
        ctx.push(best);
    }
    Ok(TrainReport {
        task: "char-lm".into(),
        steps,
        initial_loss: initial,
        final_loss,
        seconds: start.elapsed().as_secs_f32(),
        parameters: parameter_count(&params),
        extra: json!({"vocab_size": vocab.len(), "context": context, "sample": generated}),
    })
}

// ---------------------------------------------------------------------------
// One-block Transformer
// ---------------------------------------------------------------------------

struct TinyTransformer {
    tok: Embedding,
    pos: Var,
    ln1: RmsNorm,
    wq: Linear,
    wk: Linear,
    wv: Linear,
    wo: Linear,
    ln2: RmsNorm,
    w1: Linear,
    w2: Linear,
    ln_f: RmsNorm,
    vocab_size: usize,
    max_seq: usize,
}

struct TinyInit {
    vocab_size: usize,
    dim: usize,
    hidden: usize,
    max_seq: usize,
}

impl TinyTransformer {
    fn new(init: TinyInit) -> Self {
        Self {
            tok: Embedding::new(init.vocab_size, init.dim, 51),
            pos: Var::new(Tensor::randn_scaled(vec![init.max_seq, init.dim], 0.02, 52)),
            ln1: RmsNorm::new(init.dim, 1e-6),
            wq: Linear::new(init.dim, init.dim, 53).without_bias(),
            wk: Linear::new(init.dim, init.dim, 54).without_bias(),
            wv: Linear::new(init.dim, init.dim, 55).without_bias(),
            wo: Linear::new(init.dim, init.dim, 56).without_bias(),
            ln2: RmsNorm::new(init.dim, 1e-6),
            w1: Linear::new(init.dim, init.hidden, 57),
            w2: Linear::new(init.hidden, init.dim, 58),
            ln_f: RmsNorm::new(init.dim, 1e-6),
            vocab_size: init.vocab_size,
            max_seq: init.max_seq,
        }
    }

    fn parameters(&self) -> Vec<Var> {
        let mut p = self.tok.parameters();
        p.push(self.pos.clone());
        p.extend(self.ln1.parameters());
        p.extend(self.wq.parameters());
        p.extend(self.wk.parameters());
        p.extend(self.wv.parameters());
        p.extend(self.wo.parameters());
        p.extend(self.ln2.parameters());
        p.extend(self.w1.parameters());
        p.extend(self.w2.parameters());
        p.extend(self.ln_f.parameters());
        p
    }

    fn forward(&self, ids: &[usize]) -> Result<Var, TensorError> {
        let t = ids.len();
        if t > self.max_seq {
            return Err(TensorError::InvalidShape("sequence longer than max_seq".into()));
        }
        let tok = self.tok.forward(ids)?;
        let pos = Var::leaf(self.pos.data().slice(&[(0, t), (0, self.pos.shape()[1])])?, false);
        let x = ops::add(&tok, &pos)?;
        let h = self.ln1.forward(&x)?;
        let q = self.wq.forward(&h)?;
        let k = self.wk.forward(&h)?;
        let v = self.wv.forward(&h)?;
        let scores = ops::scale(&ops::matmul(&q, &ops::transpose2d(&k)?)?, 1.0 / (self.pos.shape()[1] as f32).sqrt())?;
        let masked = ops::causal_mask(&scores)?;
        let attn = ops::softmax(&masked)?;
        let ctx = ops::matmul(&attn, &v)?;
        let attn_out = self.wo.forward(&ctx)?;
        let x = ops::add(&x, &attn_out)?;
        let h2 = self.ln2.forward(&x)?;
        let mlp = self.w2.forward(&aether_nn::gelu(&self.w1.forward(&h2)?)?)?;
        let x = ops::add(&x, &mlp)?;
        let hf = self.ln_f.forward(&x)?;
        // Weight-tied output projection.
        ops::matmul(&hf, &ops::transpose2d(&self.tok.weight)?)
    }
}

pub fn tiny_transformer(steps: usize, context: usize, dim: usize, hidden: usize)
    -> Result<TrainReport, TensorError>
{
    let start = Instant::now();
    let text = SAMPLE_TEXT.repeat(4);
    let mut vocab: Vec<char> = text.chars().collect::<std::collections::BTreeSet<_>>().into_iter().collect();
    vocab.sort();
    let index: std::collections::HashMap<char, usize> =
        vocab.iter().enumerate().map(|(i, c)| (*c, i)).collect();
    let chars: Vec<char> = text.chars().collect();
    let model = TinyTransformer::new(TinyInit {
        vocab_size: vocab.len(),
        dim,
        hidden,
        max_seq: context + 1,
    });
    let params = model.parameters();
    let mut opt = Optimizer::adam(params.clone(), 0.002);
    let mut rng = Rng::new(123);
    let mut initial = 0.0;
    let mut final_loss = 0.0;
    for step in 0..steps {
        let s = rng.range(0, chars.len() - context - 1);
        let ids: Vec<usize> = chars[s..s + context].iter().map(|c| index[c]).collect();
        let targets: Vec<usize> = chars[s + 1..s + 1 + context].iter().map(|c| index[c]).collect();
        opt.zero_grad();
        let logits = model.forward(&ids)?;
        let loss = ops::cross_entropy(&logits, &targets)?;
        if step == 0 {
            initial = loss.data().as_scalar()?;
        }
        final_loss = loss.data().as_scalar()?;
        loss.backward();
        opt.step();
        if !final_loss.is_finite() {
            return Err(TensorError::NotFinite(final_loss));
        }
    }
    let ids: Vec<usize> = chars[..context].iter().map(|c| index[c]).collect();
    let mut ctx = ids;
    let mut generated = String::new();
    for _ in 0..40 {
        let logits = model.forward(&ctx)?;
        let data = logits.data();
        let row = &data.data[(ctx.len() - 1) * model.vocab_size..ctx.len() * model.vocab_size];
        let mut best = 0;
        for j in 1..row.len() {
            if row[j] > row[best] {
                best = j;
            }
        }
        generated.push(vocab[best]);
        ctx.remove(0);
        ctx.push(best);
    }
    Ok(TrainReport {
        task: "tiny-transformer".into(),
        steps,
        initial_loss: initial,
        final_loss,
        seconds: start.elapsed().as_secs_f32(),
        parameters: parameter_count(&params),
        extra: json!({"vocab_size": vocab.len(), "context": context, "sample": generated}),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn linear_regression_converges() {
        let r = linear_regression(300).unwrap();
        assert!(r.final_loss < r.initial_loss * 0.01, "{:?}", r);
    }

    #[test]
    fn xor_learns() {
        let r = xor(600).unwrap();
        let acc = r.extra["accuracy"].as_f64().unwrap();
        assert!(acc >= 0.75, "accuracy {acc}");
    }

    #[test]
    fn char_lm_loss_decreases() {
        let r = char_lm(60, 16, 64).unwrap();
        assert!(r.final_loss < r.initial_loss, "{:?}", r);
    }

    #[test]
    fn tiny_transformer_runs() {
        let r = tiny_transformer(8, 8, 16, 32).unwrap();
        assert!(r.final_loss.is_finite());
        assert!(r.parameters > 0);
    }
}
