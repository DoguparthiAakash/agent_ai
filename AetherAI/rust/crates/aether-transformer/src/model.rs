//! Transformer forward pass with grouped-query attention and KV caching.

use std::collections::HashMap;
use std::fmt;
use std::path::Path;

use aether_tensor::{ops, Tensor, TensorError};

use crate::config::ModelConfig;
use crate::safetensors::{load_safetensors, StoredTensor};

#[derive(Debug)]
pub enum ModelError {
    Config(String),
    Format(String),
    MissingWeight(String),
    Tensor(TensorError),
    Io(std::io::Error),
    Json(serde_json::Error),
}

impl fmt::Display for ModelError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ModelError::Config(m) => write!(f, "invalid model config: {m}"),
            ModelError::Format(m) => write!(f, "invalid model file: {m}"),
            ModelError::MissingWeight(m) => write!(f, "missing weight: {m}"),
            ModelError::Tensor(e) => write!(f, "tensor error: {e}"),
            ModelError::Io(e) => write!(f, "io error: {e}"),
            ModelError::Json(e) => write!(f, "json error: {e}"),
        }
    }
}

impl std::error::Error for ModelError {}

impl From<TensorError> for ModelError {
    fn from(e: TensorError) -> Self {
        ModelError::Tensor(e)
    }
}

impl From<std::io::Error> for ModelError {
    fn from(e: std::io::Error) -> Self {
        ModelError::Io(e)
    }
}

impl From<serde_json::Error> for ModelError {
    fn from(e: serde_json::Error) -> Self {
        ModelError::Json(e)
    }
}

pub type Result<T> = std::result::Result<T, ModelError>;

/// A dense layer with weights already transposed to `[in, out]`.
pub struct LinearW {
    pub w: Tensor,
    pub b: Option<Tensor>,
}

impl LinearW {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let y = ops::matmul(x, &self.w)?;
        match &self.b {
            Some(b) => Ok(ops::add(&y, b)?),
            None => Ok(y),
        }
    }
}

pub struct Layer {
    pub q: LinearW,
    pub k: LinearW,
    pub v: LinearW,
    pub o: LinearW,
    pub gate: LinearW,
    pub up: LinearW,
    pub down: LinearW,
    pub ln1: Tensor,
    pub ln2: Tensor,
}

/// Per-layer key/value cache. Keys and values are `[kv_heads, seq, head_dim]`.
pub struct KvCache {
    pub layers: Vec<(Tensor, Tensor)>,
    pub len: usize,
}

impl KvCache {
    pub fn new(num_layers: usize) -> Self {
        Self { layers: Vec::with_capacity(num_layers), len: 0 }
    }

    pub fn reset(&mut self) {
        self.layers.clear();
        self.len = 0;
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

pub struct Model {
    pub config: ModelConfig,
    pub embed: Tensor,
    pub layers: Vec<Layer>,
    pub norm: Tensor,
    pub lm_head: Option<Tensor>,
}

fn take(map: &mut HashMap<String, StoredTensor>, name: &str) -> Result<StoredTensor> {
    map.remove(name).ok_or_else(|| ModelError::MissingWeight(name.to_string()))
}

fn expect_shape(t: &StoredTensor, shape: &[usize]) -> Result<()> {
    if t.shape != shape {
        return Err(ModelError::Format(format!(
            "weight {} has shape {:?}, expected {:?}",
            t.name, t.shape, shape
        )));
    }
    Ok(())
}

fn tensor_of(t: StoredTensor) -> Result<Tensor> {
    Ok(Tensor::from_vec(t.values, t.shape)?)
}

fn linear(map: &mut HashMap<String, StoredTensor>, name: &str, out_features: usize,
          in_features: usize) -> Result<LinearW> {
    let stored = take(map, &format!("{name}.weight"))?;
    expect_shape(&stored, &[out_features, in_features])?;
    let w = Tensor::from_vec(stored.values, vec![out_features, in_features])?.transpose2d()?;
    let b = match map.remove(&format!("{name}.bias")) {
        Some(bias) => {
            expect_shape(&bias, &[out_features])?;
            Some(tensor_of(bias)?)
        }
        None => None,
    };
    Ok(LinearW { w, b })
}

impl Model {
    /// Load `config.json` and `model.safetensors` from a model directory.
    pub fn load(dir: impl AsRef<Path>) -> Result<Self> {
        let dir = dir.as_ref();
        let config = ModelConfig::load(dir.join("config.json"))?;
        let weights = load_safetensors(dir.join("model.safetensors"))?;
        Self::from_tensors(config, weights)
    }

    pub fn from_tensors(config: ModelConfig, mut map: HashMap<String, StoredTensor>) -> Result<Self> {
        config.validate()?;
        let h = config.hidden_size;
        let hd = config.head_dim();
        let q_dim = config.num_heads * hd;
        let kv_dim = config.num_kv_heads * hd;

        let embed_stored = take(&mut map, "model.embed_tokens.weight")?;
        expect_shape(&embed_stored, &[config.vocab_size, h])?;
        let embed = tensor_of(embed_stored)?;

        let mut layers = Vec::with_capacity(config.num_layers);
        for i in 0..config.num_layers {
            let p = format!("model.layers.{i}");
            let ln1 = tensor_of(take(&mut map, &format!("{p}.input_layernorm.weight"))?)?;
            let ln2 = tensor_of(take(&mut map, &format!("{p}.post_attention_layernorm.weight"))?)?;
            if ln1.numel() != h || ln2.numel() != h {
                return Err(ModelError::Format(format!("layer {i}: norm size mismatch")));
            }
            layers.push(Layer {
                q: linear(&mut map, &format!("{p}.self_attn.q_proj"), q_dim, h)?,
                k: linear(&mut map, &format!("{p}.self_attn.k_proj"), kv_dim, h)?,
                v: linear(&mut map, &format!("{p}.self_attn.v_proj"), kv_dim, h)?,
                o: linear(&mut map, &format!("{p}.self_attn.o_proj"), h, q_dim)?,
                gate: linear(&mut map, &format!("{p}.mlp.gate_proj"), config.intermediate_size, h)?,
                up: linear(&mut map, &format!("{p}.mlp.up_proj"), config.intermediate_size, h)?,
                down: linear(&mut map, &format!("{p}.mlp.down_proj"), h, config.intermediate_size)?,
                ln1,
                ln2,
            });
        }
        let norm = tensor_of(take(&mut map, "model.norm.weight")?)?;
        if norm.numel() != h {
            return Err(ModelError::Format("final norm size mismatch".into()));
        }
        let lm_head = match map.remove("model.lm_head.weight") {
            Some(stored) => {
                expect_shape(&stored, &[config.vocab_size, h])?;
                Some(tensor_of(stored)?)
            }
            None => None,
        };
        if !config.tie_word_embeddings && lm_head.is_none() {
            return Err(ModelError::MissingWeight("model.lm_head.weight".into()));
        }
        Ok(Self { config, embed, layers, norm, lm_head })
    }

    pub fn num_parameters(&self) -> usize {
        let mut total = self.embed.numel() + self.norm.numel();
        for l in &self.layers {
            for lin in [&l.q, &l.k, &l.v, &l.o, &l.gate, &l.up, &l.down] {
                total += lin.w.numel() + lin.b.as_ref().map(|b| b.numel()).unwrap_or(0);
            }
            total += l.ln1.numel() + l.ln2.numel();
        }
        total + self.lm_head.as_ref().map(|w| w.numel()).unwrap_or(0)
    }

    fn output_weight(&self) -> &Tensor {
        self.lm_head.as_ref().unwrap_or(&self.embed)
    }

    /// Full forward pass. Returns logits `[T, vocab]`.
    pub fn forward(&self, tokens: &[u32], cache: Option<&mut KvCache>) -> Result<Tensor> {
        let cfg = &self.config;
        let t = tokens.len();
        if t == 0 {
            return Err(ModelError::Config("empty prompt".into()));
        }
        let offset = cache.as_ref().map(|c| c.len).unwrap_or(0);
        if offset + t > cfg.max_seq_len {
            return Err(ModelError::Config(format!(
                "context overflow: {offset} cached + {t} new > {}",
                cfg.max_seq_len
            )));
        }
        for &tok in tokens {
            if tok as usize >= cfg.vocab_size {
                return Err(ModelError::Config(format!(
                    "token id {tok} is outside the vocabulary ({})",
                    cfg.vocab_size
                )));
            }
        }

        let mut x = Tensor::zeros(vec![t, cfg.hidden_size]);
        for (i, &tok) in tokens.iter().enumerate() {
            let src = tok as usize * cfg.hidden_size;
            x.data[i * cfg.hidden_size..(i + 1) * cfg.hidden_size]
                .copy_from_slice(&self.embed.data[src..src + cfg.hidden_size]);
        }

        let mut new_cache: Vec<(Tensor, Tensor)> = Vec::with_capacity(self.layers.len());
        for (li, layer) in self.layers.iter().enumerate() {
            let h = ops::rmsnorm(&x, &layer.ln1, cfg.rms_norm_eps)?;
            let q = layer.q.forward(&h)?;
            let k = layer.k.forward(&h)?;
            let v = layer.v.forward(&h)?;

            let mut qh = q.reshape(vec![t, cfg.num_heads, cfg.head_dim()])?;
            let mut kh = k.reshape(vec![t, cfg.num_kv_heads, cfg.head_dim()])?;
            rope(&mut qh, cfg.num_heads, cfg.head_dim(), offset, cfg.rope_theta);
            rope(&mut kh, cfg.num_kv_heads, cfg.head_dim(), offset, cfg.rope_theta);

            let qh = qh.permute(&[1, 0, 2])?; // [heads, T, D]
            let kh = kh.permute(&[1, 0, 2])?; // [kv, T, D]
            let vh = v.reshape(vec![t, cfg.num_kv_heads, cfg.head_dim()])?.permute(&[1, 0, 2])?;

            let (kh, vh) = match cache.as_ref() {
                Some(c) if li < c.layers.len() => {
                    let (pk, pv) = &c.layers[li];
                    (pk.concat(&kh, 1)?, pv.concat(&vh, 1)?)
                }
                _ => (kh, vh),
            };
            let seq = kh.shape[1];
            new_cache.push((kh.clone(), vh.clone()));

            let group = cfg.kv_group_size();
            let k_rep = if group > 1 { repeat_heads(&kh, group)? } else { kh.clone() };
            let v_rep = if group > 1 { repeat_heads(&vh, group)? } else { vh.clone() };

            let mut scores = ops::matmul(&qh, &k_rep.transpose_last_two()?)?;
            scores.data.iter_mut().for_each(|s| *s /= (cfg.head_dim() as f32).sqrt());
            // causal mask: query i may attend to keys 0..=offset+i
            for head in 0..cfg.num_heads {
                for i in 0..t {
                    let limit = offset + i;
                    for j in (limit + 1)..seq {
                        scores.data[head * t * seq + i * seq + j] = -1e9;
                    }
                }
            }
            let probs = ops::softmax(&scores)?;
            let ctx = ops::matmul(&probs, &v_rep)?; // [heads, T, D]
            let ctx = ctx.permute(&[1, 0, 2])?.reshape(vec![t, cfg.hidden_size])?;
            let attn = layer.o.forward(&ctx)?;
            x = ops::add(&x, &attn)?;

            let h2 = ops::rmsnorm(&x, &layer.ln2, cfg.rms_norm_eps)?;
            let gate = ops::silu(&layer.gate.forward(&h2)?);
            let up = layer.up.forward(&h2)?;
            let mlp = layer.down.forward(&ops::mul(&gate, &up)?)?;
            x = ops::add(&x, &mlp)?;
        }

        if let Some(c) = cache {
            c.layers = new_cache;
            c.len = offset + t;
        }

        let x = ops::rmsnorm(&x, &self.norm, cfg.rms_norm_eps)?;
        let logits = ops::matmul(&x, &self.output_weight().transpose2d()?)?;
        Ok(logits)
    }

    /// Logits for the last position only (cheaper for generation).
    pub fn forward_last(&self, tokens: &[u32], cache: Option<&mut KvCache>) -> Result<Vec<f32>> {
        let logits = self.forward(tokens, cache)?;
        let t = logits.shape[0];
        let v = logits.shape[1];
        Ok(logits.data[(t - 1) * v..t * v].to_vec())
    }
}

fn repeat_heads(x: &Tensor, group: usize) -> Result<Tensor> {
    let heads = x.shape[0];
    let seq = x.shape[1];
    let dim = x.shape[2];
    let mut out = Tensor::zeros(vec![heads * group, seq, dim]);
    for h in 0..heads {
        for g in 0..group {
            let dst = (h * group + g) * seq * dim;
            let src = h * seq * dim;
            out.data[dst..dst + seq * dim].copy_from_slice(&x.data[src..src + seq * dim]);
        }
    }
    Ok(out)
}

/// Apply rotary embeddings in place to `[T, heads, head_dim]`.
fn rope(x: &mut Tensor, heads: usize, head_dim: usize, offset: usize, theta: f32) {
    let t = x.shape[0];
    let half = head_dim / 2;
    for pos in 0..t {
        let absolute = (offset + pos) as f32;
        for h in 0..heads {
            let base = (pos * heads + h) * head_dim;
            for i in 0..half {
                let freq = 1.0 / theta.powf(2.0 * i as f32 / head_dim as f32);
                let angle = absolute * freq;
                let (sin, cos) = angle.sin_cos();
                let a = x.data[base + i];
                let b = x.data[base + half + i];
                x.data[base + i] = a * cos - b * sin;
                x.data[base + half + i] = a * sin + b * cos;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::safetensors::save_safetensors;

    fn tiny_config() -> ModelConfig {
        ModelConfig {
            vocab_size: 300,
            hidden_size: 32,
            num_layers: 2,
            num_heads: 4,
            num_kv_heads: 2,
            intermediate_size: 64,
            max_seq_len: 32,
            dropout: 0.0,
            rope_theta: 10000.0,
            rms_norm_eps: 1e-6,
            tie_word_embeddings: true,
            init_std: 0.02,
            dtype: "fp32".into(),
            attention_bias: false,
            name: "tiny".into(),
            preset: "custom".into(),
        }
    }

    fn random_model(cfg: &ModelConfig) -> Model {
        let h = cfg.hidden_size;
        let hd = cfg.head_dim();
        let mut tensors = Vec::new();
        let mut seed = 7u64;
        let mut add = |name: &str, shape: Vec<usize>| {
            seed += 1;
            tensors.push((name.to_string(), Tensor::randn_scaled(shape, 0.05, seed)));
        };
        add("model.embed_tokens.weight", vec![cfg.vocab_size, h]);
        for i in 0..cfg.num_layers {
            let p = format!("model.layers.{i}");
            add(&format!("{p}.input_layernorm.weight"), vec![h]);
            add(&format!("{p}.post_attention_layernorm.weight"), vec![h]);
            add(&format!("{p}.self_attn.q_proj.weight"), vec![cfg.num_heads * hd, h]);
            add(&format!("{p}.self_attn.k_proj.weight"), vec![cfg.num_kv_heads * hd, h]);
            add(&format!("{p}.self_attn.v_proj.weight"), vec![cfg.num_kv_heads * hd, h]);
            add(&format!("{p}.self_attn.o_proj.weight"), vec![h, cfg.num_heads * hd]);
            add(&format!("{p}.mlp.gate_proj.weight"), vec![cfg.intermediate_size, h]);
            add(&format!("{p}.mlp.up_proj.weight"), vec![cfg.intermediate_size, h]);
            add(&format!("{p}.mlp.down_proj.weight"), vec![h, cfg.intermediate_size]);
        }
        add("model.norm.weight", vec![h]);
        let dir = std::env::temp_dir().join(format!("aether_model_{}_{}", std::process::id(), seed));
        std::fs::create_dir_all(&dir).unwrap();
        save_safetensors(dir.join("model.safetensors"), &tensors, &HashMap::new()).unwrap();
        cfg.clone().save_for_test(&dir);
        let model = Model::load(&dir).unwrap();
        std::fs::remove_dir_all(&dir).ok();
        model
    }

    impl ModelConfig {
        fn save_for_test(&self, dir: &Path) {
            std::fs::write(dir.join("config.json"), serde_json::to_string(self).unwrap()).unwrap();
        }
    }

    #[test]
    fn forward_shapes_and_finiteness() {
        let cfg = tiny_config();
        let model = random_model(&cfg);
        let logits = model.forward(&[1, 2, 3, 4], None).unwrap();
        assert_eq!(logits.shape, vec![4, 300]);
        assert!(logits.all_finite());
        assert!(model.num_parameters() > 0);
    }

    #[test]
    fn kv_cache_matches_full_forward() {
        let cfg = tiny_config();
        let model = random_model(&cfg);
        let tokens = [5u32, 9, 17, 23, 42];
        let full = model.forward(&tokens, None).unwrap();
        let mut cache = KvCache::new(cfg.num_layers);
        let prefill = model.forward(&tokens[..3], Some(&mut cache)).unwrap();
        let last = model.forward(&tokens[3..], Some(&mut cache)).unwrap();
        let v = cfg.vocab_size;
        for j in 0..v {
            let a = full.data[4 * v + j];
            let b = last.data[1 * v + j];
            assert!((a - b).abs() < 2e-3, "logit {j}: {a} vs {b}");
        }
        assert_eq!(cache.len, 5);
        let _ = prefill;
    }

    #[test]
    fn causal_mask_blocks_future_tokens() {
        let cfg = tiny_config();
        let model = random_model(&cfg);
        let a = model.forward(&[1, 2, 3], None).unwrap();
        let b = model.forward(&[1, 2, 3, 4, 5], None).unwrap();
        let v = cfg.vocab_size;
        for i in 0..3 {
            for j in 0..v {
                assert!((a.data[i * v + j] - b.data[i * v + j]).abs() < 1e-4);
            }
        }
    }

    #[test]
    fn rejects_context_overflow() {
        let cfg = tiny_config();
        let model = random_model(&cfg);
        let tokens: Vec<u32> = (0..40).map(|i| (i % 300) as u32).collect();
        assert!(model.forward(&tokens, None).is_err());
    }

    #[test]
    fn rejects_out_of_vocab_token() {
        let cfg = tiny_config();
        let model = random_model(&cfg);
        assert!(model.forward(&[999], None).is_err());
    }
}
