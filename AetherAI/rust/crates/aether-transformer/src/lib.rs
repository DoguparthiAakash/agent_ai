//! Model configuration, SafeTensors loading and the Transformer forward pass.
//!
//! The architecture matches the Python implementation exactly: RMSNorm,
//! RoPE, grouped-query attention, SwiGLU, tied embeddings and a pre-norm
//! residual stream.

pub mod config;
pub mod model;
pub mod safetensors;

pub use config::ModelConfig;
pub use model::{KvCache, Model, ModelError};
pub use safetensors::{load_safetensors, save_safetensors};

use std::fmt;

#[derive(Debug)]
pub enum Error {
    Model(ModelError),
    Tensor(aether_tensor::TensorError),
    Tokenizer(aether_tokenizer::TokenizerError),
    Io(std::io::Error),
    Json(serde_json::Error),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Model(e) => write!(f, "{e}"),
            Error::Tensor(e) => write!(f, "{e}"),
            Error::Tokenizer(e) => write!(f, "{e}"),
            Error::Io(e) => write!(f, "io error: {e}"),
            Error::Json(e) => write!(f, "json error: {e}"),
        }
    }
}

impl std::error::Error for Error {}

impl From<ModelError> for Error {
    fn from(e: ModelError) -> Self {
        Error::Model(e)
    }
}

impl From<aether_tensor::TensorError> for Error {
    fn from(e: aether_tensor::TensorError) -> Self {
        Error::Model(ModelError::Tensor(e))
    }
}

impl From<aether_tokenizer::TokenizerError> for Error {
    fn from(e: aether_tokenizer::TokenizerError) -> Self {
        Error::Tokenizer(e)
    }
}

impl From<std::io::Error> for Error {
    fn from(e: std::io::Error) -> Self {
        Error::Io(e)
    }
}

impl From<serde_json::Error> for Error {
    fn from(e: serde_json::Error) -> Self {
        Error::Json(e)
    }
}

pub type Result<T> = std::result::Result<T, Error>;
