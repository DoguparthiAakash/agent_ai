//! Autoregressive generation with KV caching, streaming and sampling.
//!
//! This runtime needs no Python: it loads `config.json`, `model.safetensors`
//! and `tokenizer.json` from a model directory written by the Python trainer.

pub mod sampling;

use std::path::Path;
use std::time::Instant;

use aether_tokenizer::BPETokenizer;
use aether_transformer::{KvCache, Model};

pub use sampling::SamplingParams;

#[derive(Debug)]
pub enum InferenceError {
    Model(aether_transformer::ModelError),
    Tokenizer(aether_tokenizer::TokenizerError),
    Io(std::io::Error),
    Invalid(String),
}

impl std::fmt::Display for InferenceError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            InferenceError::Model(e) => write!(f, "{e}"),
            InferenceError::Tokenizer(e) => write!(f, "{e}"),
            InferenceError::Io(e) => write!(f, "io error: {e}"),
            InferenceError::Invalid(m) => write!(f, "{m}"),
        }
    }
}

impl std::error::Error for InferenceError {}

impl From<aether_transformer::ModelError> for InferenceError {
    fn from(e: aether_transformer::ModelError) -> Self {
        InferenceError::Model(e)
    }
}

impl From<aether_tokenizer::TokenizerError> for InferenceError {
    fn from(e: aether_tokenizer::TokenizerError) -> Self {
        InferenceError::Tokenizer(e)
    }
}

impl From<std::io::Error> for InferenceError {
    fn from(e: std::io::Error) -> Self {
        InferenceError::Io(e)
    }
}

pub type Result<T> = std::result::Result<T, InferenceError>;

#[derive(Debug, Clone, serde::Serialize)]
pub struct GenerationResult {
    pub text: String,
    pub token_ids: Vec<u32>,
    pub prompt_tokens: usize,
    pub generated_tokens: usize,
    pub finish_reason: String,
    pub elapsed_s: f64,
    pub time_to_first_token_s: Option<f64>,
    pub tokens_per_second: f64,
}

pub struct Generator {
    pub model: Model,
    pub tokenizer: BPETokenizer,
    pub eos_id: u32,
    pub bos_id: u32,
}

impl Generator {
    pub fn from_model_dir(dir: impl AsRef<Path>) -> Result<Self> {
        let dir = dir.as_ref();
        let model = Model::load(dir)?;
        let tokenizer = BPETokenizer::from_file(dir.join("tokenizer.json"))?;
        if tokenizer.vocab_size() != model.config.vocab_size {
            return Err(InferenceError::Invalid(format!(
                "tokenizer vocabulary ({}) does not match the model ({})",
                tokenizer.vocab_size(),
                model.config.vocab_size
            )));
        }
        let eos_id = tokenizer.eos_id();
        let bos_id = tokenizer.bos_id();
        Ok(Self { model, tokenizer, eos_id, bos_id })
    }

    pub fn context_len(&self) -> usize {
        self.model.config.max_seq_len
    }

    /// Encode a prompt, prepending BOS and trimming from the left if needed.
    pub fn encode_prompt(&self, prompt: &str, reserve: usize) -> Vec<u32> {
        let mut ids = vec![self.bos_id];
        ids.extend(self.tokenizer.encode(prompt));
        let limit = self.context_len().saturating_sub(reserve.max(1));
        if ids.len() > limit {
            let keep = limit.saturating_sub(1);
            ids = std::iter::once(self.bos_id)
                .chain(ids[ids.len() - keep..].iter().copied())
                .collect();
        }
        ids
    }

    pub fn chat_ids(&self, messages: &[(String, String)], reserve: usize) -> Result<Vec<u32>> {
        let mut ids = vec![self.bos_id];
        for (role, content) in messages {
            let special = match role.as_str() {
                "system" => "<SYSTEM>",
                "user" => "<USER>",
                "assistant" => "<ASSISTANT>",
                other => return Err(InferenceError::Invalid(format!("unknown role {other}"))),
            };
            let id = self
                .tokenizer
                .special_id(special)
                .ok_or_else(|| InferenceError::Invalid(format!("missing special token {special}")))?;
            ids.push(id);
            ids.extend(self.tokenizer.encode(content));
            ids.push(self.eos_id);
        }
        ids.push(
            self.tokenizer
                .special_id("<ASSISTANT>")
                .ok_or_else(|| InferenceError::Invalid("missing <ASSISTANT>".into()))?,
        );
        let limit = self.context_len().saturating_sub(reserve.max(1));
        if ids.len() > limit {
            return Err(InferenceError::Invalid(format!(
                "chat prompt is {} tokens, context limit is {}",
                ids.len(),
                self.context_len()
            )));
        }
        Ok(ids)
    }

    pub fn logits(&self, tokens: &[u32]) -> Result<Vec<f32>> {
        Ok(self.model.forward_last(tokens, None)?)
    }

    pub fn generate(&self, prompt: &str, params: &SamplingParams) -> Result<GenerationResult> {
        let ids = self.encode_prompt(prompt, params.max_new_tokens);
        self.generate_ids(&ids, params, None)
    }

    pub fn generate_streaming(
        &self,
        prompt: &str,
        params: &SamplingParams,
        mut on_token: impl FnMut(&str),
    ) -> Result<GenerationResult> {
        let ids = self.encode_prompt(prompt, params.max_new_tokens);
        self.generate_ids(&ids, params, Some(&mut on_token))
    }

    pub fn chat(
        &self,
        messages: &[(String, String)],
        params: &SamplingParams,
    ) -> Result<GenerationResult> {
        let ids = self.chat_ids(messages, params.max_new_tokens)?;
        self.generate_ids(&ids, params, None)
    }

    pub fn generate_ids(
        &self,
        prompt_ids: &[u32],
        params: &SamplingParams,
        mut stream: Option<&mut dyn FnMut(&str)>,
    ) -> Result<GenerationResult> {
        params.validate().map_err(InferenceError::Invalid)?;
        if prompt_ids.is_empty() {
            return Err(InferenceError::Invalid("empty prompt".into()));
        }
        let max_ctx = self.context_len();
        if prompt_ids.len() >= max_ctx {
            return Err(InferenceError::Invalid(format!(
                "prompt has {} tokens, context is {max_ctx}",
                prompt_ids.len()
            )));
        }
        let mut rng = sampling::Rng::new(params.seed.unwrap_or(0x9E37_79B9_7F4A_7C15));
        let start = Instant::now();
        let mut cache = KvCache::new(self.model.config.num_layers);
        let mut logits = self.model.forward_last(prompt_ids, Some(&mut cache))?;
        let mut generated: Vec<u32> = Vec::new();
        let mut emitted = String::new();
        let mut ttft: Option<f64> = None;
        let mut finish_reason = "length".to_string();
        let budget = params
            .max_new_tokens
            .min(max_ctx.saturating_sub(prompt_ids.len()));

        for _ in 0..budget {
            let token = sampling::sample(&logits, params, &mut rng, &generated);
            if token == self.eos_id {
                finish_reason = "stop".into();
                break;
            }
            generated.push(token);
            let text = self.tokenizer.decode_skip_special(&generated)?;
            if ttft.is_none() {
                ttft = Some(start.elapsed().as_secs_f64());
            }
            if let Some(cb) = stream.as_deref_mut() {
                if text.len() > emitted.len() && text.starts_with(&emitted) {
                    cb(&text[emitted.len()..]);
                    emitted = text.clone();
                }
            }
            if let Some(stop) = params.stop.iter().find(|s| !s.is_empty() && text.contains(s.as_str())) {
                let cut = text.find(stop).unwrap_or(text.len());
                let truncated = text[..cut].to_string();
                if let Some(cb) = stream.as_deref_mut() {
                    if truncated.len() > emitted.len() {
                        cb(&truncated[emitted.len()..]);
                    }
                }
                finish_reason = "stop_sequence".into();
                break;
            }
            if generated.len() >= budget {
                break;
            }
            logits = self.model.forward_last(&[token], Some(&mut cache))?;
        }

        let elapsed = start.elapsed().as_secs_f64();
        let mut text = self.tokenizer.decode_skip_special(&generated)?;
        if finish_reason == "stop_sequence" {
            if let Some(stop) = params.stop.iter().find(|s| !s.is_empty() && text.contains(s.as_str())) {
                if let Some(pos) = text.find(stop) {
                    text.truncate(pos);
                }
            }
        }
        let decode_time = elapsed - ttft.unwrap_or(0.0);
        let generated_tokens = generated.len();
        Ok(GenerationResult {
            text,
            generated_tokens,
            token_ids: generated,
            prompt_tokens: prompt_ids.len(),
            finish_reason,
            elapsed_s: elapsed,
            time_to_first_token_s: ttft,
            tokens_per_second: if decode_time > 0.0 {
                generated_tokens as f64 / decode_time
            } else {
                0.0
            },
        })
    }

    /// Sequential batch generation (one request at a time, shared weights).
    pub fn generate_batch(&self, prompts: &[&str], params: &SamplingParams) -> Result<Vec<GenerationResult>> {
        prompts.iter().map(|p| self.generate(p, params)).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use aether_tensor::Tensor;
    use aether_tokenizer::Vocabulary;
    use aether_transformer::safetensors::save_safetensors;
    use aether_transformer::ModelConfig;
    use std::collections::HashMap;

    fn build_model_dir() -> std::path::PathBuf {
        let cfg = ModelConfig {
            vocab_size: 267, // 256 bytes + 4 merges + 7 special tokens
            hidden_size: 32,
            num_layers: 1,
            num_heads: 4,
            num_kv_heads: 2,
            intermediate_size: 64,
            max_seq_len: 24,
            dropout: 0.0,
            rope_theta: 10000.0,
            rms_norm_eps: 1e-6,
            tie_word_embeddings: true,
            init_std: 0.02,
            dtype: "fp32".into(),
            attention_bias: false,
            name: "tiny".into(),
            preset: "custom".into(),
        };
        let dir = std::env::temp_dir().join(format!("aether_inf_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("config.json"), serde_json::to_string(&cfg).unwrap()).unwrap();
        let vocab = Vocabulary::with_default_specials(vec![(104, 101), (256, 108), (257, 108), (258, 111)]).unwrap();
        std::fs::write(dir.join("tokenizer.json"), vocab.to_json_string()).unwrap();
        let h = cfg.hidden_size;
        let hd = cfg.head_dim();
        let mut tensors = Vec::new();
        let mut seed = 3u64;
        let mut add = |name: &str, shape: Vec<usize>| {
            seed += 1;
            tensors.push((name.to_string(), Tensor::randn_scaled(shape, 0.05, seed)));
        };
        add("model.embed_tokens.weight", vec![cfg.vocab_size, h]);
        add("model.layers.0.input_layernorm.weight", vec![h]);
        add("model.layers.0.post_attention_layernorm.weight", vec![h]);
        add("model.layers.0.self_attn.q_proj.weight", vec![cfg.num_heads * hd, h]);
        add("model.layers.0.self_attn.k_proj.weight", vec![cfg.num_kv_heads * hd, h]);
        add("model.layers.0.self_attn.v_proj.weight", vec![cfg.num_kv_heads * hd, h]);
        add("model.layers.0.self_attn.o_proj.weight", vec![h, cfg.num_heads * hd]);
        add("model.layers.0.mlp.gate_proj.weight", vec![cfg.intermediate_size, h]);
        add("model.layers.0.mlp.up_proj.weight", vec![cfg.intermediate_size, h]);
        add("model.layers.0.mlp.down_proj.weight", vec![h, cfg.intermediate_size]);
        add("model.norm.weight", vec![h]);
        save_safetensors(dir.join("model.safetensors"), &tensors, &HashMap::new()).unwrap();
        dir
    }

    #[test]
    fn greedy_generation_is_deterministic() {
        let dir = build_model_dir();
        let gen = Generator::from_model_dir(&dir).unwrap();
        let params = SamplingParams { max_new_tokens: 5, greedy: true, ..Default::default() };
        let a = gen.generate("hello", &params).unwrap();
        let b = gen.generate("hello", &params).unwrap();
        assert_eq!(a.token_ids, b.token_ids);
        assert!(a.generated_tokens <= 5);
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn seeded_sampling_repeats() {
        let dir = build_model_dir();
        let gen = Generator::from_model_dir(&dir).unwrap();
        let params = SamplingParams {
            max_new_tokens: 6,
            temperature: 0.9,
            top_k: 20,
            top_p: 0.95,
            seed: Some(42),
            ..Default::default()
        };
        let a = gen.generate("hello", &params).unwrap();
        let b = gen.generate("hello", &params).unwrap();
        assert_eq!(a.token_ids, b.token_ids);
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn streaming_matches_final_text() {
        let dir = build_model_dir();
        let gen = Generator::from_model_dir(&dir).unwrap();
        let params = SamplingParams { max_new_tokens: 4, greedy: true, ..Default::default() };
        let mut chunks = String::new();
        let result = gen
            .generate_streaming("hello", &params, |c| chunks.push_str(c))
            .unwrap();
        assert!(result.text.starts_with(&chunks));
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn rejects_bad_sampling_params() {
        let dir = build_model_dir();
        let gen = Generator::from_model_dir(&dir).unwrap();
        let bad = SamplingParams { top_p: 0.0, ..Default::default() };
        assert!(gen.generate("hello", &bad).is_err());
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn context_is_enforced() {
        let dir = build_model_dir();
        let gen = Generator::from_model_dir(&dir).unwrap();
        let params = SamplingParams { max_new_tokens: 100, greedy: true, ..Default::default() };
        let r = gen.generate("hello hello hello hello hello", &params).unwrap();
        assert!(r.prompt_tokens + r.generated_tokens <= gen.context_len());
        std::fs::remove_dir_all(&dir).ok();
    }
}
