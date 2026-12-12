//! Sampling: greedy, temperature, top-k, top-p and repetition penalty.

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SamplingParams {
    pub max_new_tokens: usize,
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub repetition_penalty: f32,
    pub greedy: bool,
    pub seed: Option<u64>,
    pub stop: Vec<String>,
}

impl Default for SamplingParams {
    fn default() -> Self {
        Self {
            max_new_tokens: 128,
            temperature: 0.8,
            top_k: 40,
            top_p: 0.9,
            repetition_penalty: 1.0,
            greedy: false,
            seed: None,
            stop: Vec::new(),
        }
    }
}

impl SamplingParams {
    pub fn validate(&self) -> Result<(), String> {
        if self.max_new_tokens == 0 {
            return Err("max_new_tokens must be >= 1".into());
        }
        if self.temperature < 0.0 {
            return Err("temperature must be >= 0".into());
        }
        if !(0.0..=1.0).contains(&self.top_p) || self.top_p == 0.0 {
            return Err("top_p must be in (0, 1]".into());
        }
        if self.repetition_penalty <= 0.0 {
            return Err("repetition_penalty must be > 0".into());
        }
        Ok(())
    }
}

/// Deterministic xorshift64* generator.
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Self(seed | 1)
    }

    pub fn next_u64(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    pub fn uniform(&mut self) -> f32 {
        (self.next_u64() >> 40) as f32 / (1u64 << 24) as f32
    }
}

pub fn apply_repetition_penalty(logits: &mut [f32], generated: &[u32], penalty: f32) {
    if penalty == 1.0 || generated.is_empty() {
        return;
    }
    let mut seen = vec![false; logits.len()];
    for &id in generated {
        if (id as usize) < seen.len() {
            seen[id as usize] = true;
        }
    }
    for (i, v) in logits.iter_mut().enumerate() {
        if seen[i] {
            *v = if *v > 0.0 { *v / penalty } else { *v * penalty };
        }
    }
}

/// Softmax with temperature, top-k and top-p filtering.
pub fn probabilities(logits: &[f32], temperature: f32, top_k: usize, top_p: f32) -> Vec<f32> {
    let temp = temperature.max(1e-5) as f64;
    let mut probs: Vec<f32> = logits.iter().map(|v| ((*v as f64) / temp).exp() as f32).collect();
    let sum: f32 = probs.iter().sum();
    if !sum.is_finite() || sum <= 0.0 {
        let mut out = vec![0.0; logits.len()];
        if let Some(idx) = logits.iter().enumerate().max_by(|a, b| a.1.partial_cmp(b.1).unwrap()).map(|(i, _)| i) {
            out[idx] = 1.0;
        }
        return out;
    }
    probs.iter_mut().for_each(|p| *p /= sum);

    if top_k > 0 && top_k < probs.len() {
        let mut sorted: Vec<f32> = probs.clone();
        sorted.sort_by(|a, b| b.partial_cmp(a).unwrap());
        let threshold = sorted[top_k - 1];
        probs.iter_mut().for_each(|p| {
            if *p < threshold {
                *p = 0.0;
            }
        });
    }
    if top_p < 1.0 {
        let mut order: Vec<usize> = (0..probs.len()).collect();
        order.sort_by(|&a, &b| probs[b].partial_cmp(&probs[a]).unwrap());
        let mut cumulative = 0.0f32;
        let mut keep = vec![false; probs.len()];
        for &idx in &order {
            if cumulative >= top_p {
                break;
            }
            cumulative += probs[idx];
            keep[idx] = true;
        }
        for (i, p) in probs.iter_mut().enumerate() {
            if !keep[i] {
                *p = 0.0;
            }
        }
    }
    let sum: f32 = probs.iter().sum();
    if sum > 0.0 {
        probs.iter_mut().for_each(|p| *p /= sum);
    }
    probs
}

pub fn sample(logits: &[f32], params: &SamplingParams, rng: &mut Rng, generated: &[u32]) -> u32 {
    let mut work = logits.to_vec();
    apply_repetition_penalty(&mut work, generated, params.repetition_penalty);
    if params.greedy || params.temperature == 0.0 {
        let mut best = 0usize;
        for (i, v) in work.iter().enumerate() {
            if *v > work[best] {
                best = i;
            }
        }
        return best as u32;
    }
    let probs = probabilities(&work, params.temperature, params.top_k, params.top_p);
    let r = rng.uniform();
    let mut cumulative = 0.0f32;
    for (i, p) in probs.iter().enumerate() {
        cumulative += *p;
        if r <= cumulative && *p > 0.0 {
            return i as u32;
        }
    }
    probs
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
        .map(|(i, _)| i as u32)
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn greedy_picks_max() {
        let params = SamplingParams { greedy: true, ..Default::default() };
        let mut rng = Rng::new(1);
        assert_eq!(sample(&[0.1, 5.0, 0.2], &params, &mut rng, &[]), 1);
    }

    #[test]
    fn probabilities_are_normalized() {
        let p = probabilities(&[1.0, 2.0, 3.0], 1.0, 0, 1.0);
        let sum: f32 = p.iter().sum();
        assert!((sum - 1.0).abs() < 1e-5);
    }

    #[test]
    fn top_k_limits_support() {
        let p = probabilities(&[1.0, 2.0, 3.0, 4.0], 1.0, 2, 1.0);
        let nonzero = p.iter().filter(|v| **v > 0.0).count();
        assert_eq!(nonzero, 2);
        assert!(p[3] > 0.0 && p[2] > 0.0);
    }

    #[test]
    fn top_p_limits_support() {
        let p = probabilities(&[10.0, 0.0, 0.0, 0.0], 1.0, 0, 0.5);
        assert!(p[0] > 0.99);
    }

    #[test]
    fn repetition_penalty_discourages_repeats() {
        let mut logits = vec![2.0, 2.0];
        apply_repetition_penalty(&mut logits, &[0], 2.0);
        assert!(logits[0] < logits[1]);
    }

    #[test]
    fn seeded_rng_is_reproducible() {
        let mut a = Rng::new(7);
        let mut b = Rng::new(7);
        for _ in 0..10 {
            assert_eq!(a.next_u64(), b.next_u64());
        }
    }
}
