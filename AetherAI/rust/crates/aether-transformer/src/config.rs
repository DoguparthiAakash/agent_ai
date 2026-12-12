use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::model::ModelError;

/// Architecture of a decoder-only Transformer, loaded from `config.json`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelConfig {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub num_layers: usize,
    pub num_heads: usize,
    pub num_kv_heads: usize,
    pub intermediate_size: usize,
    pub max_seq_len: usize,
    #[serde(default = "default_dropout")]
    pub dropout: f32,
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f32,
    #[serde(default = "default_eps")]
    pub rms_norm_eps: f32,
    #[serde(default = "default_true")]
    pub tie_word_embeddings: bool,
    #[serde(default = "default_init_std")]
    pub init_std: f32,
    #[serde(default = "default_dtype")]
    pub dtype: String,
    #[serde(default)]
    pub attention_bias: bool,
    #[serde(default = "default_name")]
    pub name: String,
    #[serde(default = "default_preset")]
    pub preset: String,
}

fn default_dropout() -> f32 {
    0.0
}
fn default_rope_theta() -> f32 {
    10_000.0
}
fn default_eps() -> f32 {
    1e-6
}
fn default_true() -> bool {
    true
}
fn default_init_std() -> f32 {
    0.02
}
fn default_dtype() -> String {
    "fp32".to_string()
}
fn default_name() -> String {
    "aether-model".to_string()
}
fn default_preset() -> String {
    "nano".to_string()
}

impl ModelConfig {
    pub fn load(path: impl AsRef<Path>) -> Result<Self, ModelError> {
        let text = std::fs::read_to_string(path)?;
        let cfg: ModelConfig = serde_json::from_str(&text)?;
        cfg.validate()?;
        Ok(cfg)
    }

    pub fn validate(&self) -> Result<(), ModelError> {
        if self.num_heads == 0 || self.num_kv_heads == 0 {
            return Err(ModelError::Config("attention head counts must be positive".into()));
        }
        if self.hidden_size % self.num_heads != 0 {
            return Err(ModelError::Config(
                "hidden_size must be divisible by num_heads".into(),
            ));
        }
        if self.num_heads % self.num_kv_heads != 0 {
            return Err(ModelError::Config(
                "num_heads must be divisible by num_kv_heads".into(),
            ));
        }
        if self.head_dim() % 2 != 0 {
            return Err(ModelError::Config("head_dim must be even".into()));
        }
        if self.vocab_size < 256 {
            return Err(ModelError::Config("vocab_size must be >= 256".into()));
        }
        if self.num_layers == 0 || self.max_seq_len == 0 {
            return Err(ModelError::Config("layers and context length must be positive".into()));
        }
        Ok(())
    }

    pub fn head_dim(&self) -> usize {
        self.hidden_size / self.num_heads
    }

    pub fn kv_group_size(&self) -> usize {
        self.num_heads / self.num_kv_heads
    }

    pub fn num_parameters(&self) -> usize {
        let h = self.hidden_size;
        let hd = self.head_dim();
        let q = self.num_heads * hd;
        let kv = self.num_kv_heads * hd;
        let per_layer = h * q + 2 * h * kv + q * h + 3 * h * self.intermediate_size + 2 * h;
        let lm = if self.tie_word_embeddings { 0 } else { h * self.vocab_size };
        self.vocab_size * h + per_layer * self.num_layers + h + lm
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_python_config() {
        let json = r#"{
            "vocab_size": 669, "hidden_size": 128, "num_layers": 4,
            "num_heads": 4, "num_kv_heads": 2, "intermediate_size": 512,
            "max_seq_len": 256, "dropout": 0.0, "rope_theta": 10000.0,
            "rms_norm_eps": 1e-06, "tie_word_embeddings": true,
            "init_std": 0.02, "dtype": "fp32", "attention_bias": false,
            "name": "test", "preset": "nano"
        }"#;
        let cfg: ModelConfig = serde_json::from_str(json).unwrap();
        cfg.validate().unwrap();
        assert_eq!(cfg.head_dim(), 32);
        assert_eq!(cfg.kv_group_size(), 2);
        assert!(cfg.num_parameters() > 1_000_000);
    }

    #[test]
    fn rejects_bad_architecture() {
        let mut cfg: ModelConfig = serde_json::from_str(
            r#"{"vocab_size":300,"hidden_size":130,"num_layers":2,"num_heads":4,
                "num_kv_heads":2,"intermediate_size":256,"max_seq_len":64}"#,
        )
        .unwrap();
        assert!(cfg.validate().is_err());
        cfg.hidden_size = 128;
        cfg.num_kv_heads = 3;
        assert!(cfg.validate().is_err());
    }
}
