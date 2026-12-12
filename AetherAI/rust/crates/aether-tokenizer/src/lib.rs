//! Byte-level BPE tokenizer.
//!
//! The implementation mirrors `python/aether/tokenizer` exactly: raw bytes
//! occupy ids 0..255, learned merges follow in training order, and special
//! tokens take the last ids. The pre-tokenizer splits on byte classes, which
//! is deterministic and easy to keep identical across languages.

use std::collections::HashMap;
use std::fmt;
use std::path::Path;

use rayon::prelude::*;
use serde::{Deserialize, Serialize};

pub const BYTE_VOCAB_SIZE: usize = 256;
pub const FORMAT_VERSION: u32 = 1;
pub const SPECIAL_TOKENS: [&str; 7] =
    ["<PAD>", "<BOS>", "<EOS>", "<UNK>", "<SYSTEM>", "<USER>", "<ASSISTANT>"];

#[derive(Debug)]
pub enum TokenizerError {
    Io(std::io::Error),
    Json(serde_json::Error),
    Invalid(String),
    OutOfRange(u32),
}

impl fmt::Display for TokenizerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            TokenizerError::Io(e) => write!(f, "io error: {e}"),
            TokenizerError::Json(e) => write!(f, "invalid tokenizer JSON: {e}"),
            TokenizerError::Invalid(m) => write!(f, "invalid tokenizer: {m}"),
            TokenizerError::OutOfRange(id) => write!(f, "token id {id} is out of range"),
        }
    }
}

impl std::error::Error for TokenizerError {}

impl From<std::io::Error> for TokenizerError {
    fn from(e: std::io::Error) -> Self {
        TokenizerError::Io(e)
    }
}

impl From<serde_json::Error> for TokenizerError {
    fn from(e: serde_json::Error) -> Self {
        TokenizerError::Json(e)
    }
}

pub type Result<T> = std::result::Result<T, TokenizerError>;

#[derive(Serialize, Deserialize)]
struct FileFormat {
    format: Option<String>,
    version: Option<u32>,
    merges: Vec<[u32; 2]>,
    special_tokens: Option<Vec<String>>,
    #[serde(default)]
    byte_fallback: bool,
    vocab_size: Option<usize>,
}

/// Byte class used by the deterministic pre-tokenizer.
pub fn byte_class(b: u8) -> u8 {
    match b {
        b' ' | 0x09 | 0x0B | 0x0C => 0,
        b'\n' | b'\r' => 1,
        b'A'..=b'Z' | b'a'..=b'z' => 2,
        b'0'..=b'9' => 3,
        _ => 4,
    }
}

/// Split bytes into runs of one byte class.
pub fn pretokenize_bytes(data: &[u8]) -> Vec<&[u8]> {
    if data.is_empty() {
        return Vec::new();
    }
    let mut chunks = Vec::new();
    let mut start = 0usize;
    let mut current = byte_class(data[0]);
    for (i, &b) in data.iter().enumerate().skip(1) {
        let c = byte_class(b);
        if c != current {
            chunks.push(&data[start..i]);
            start = i;
            current = c;
        }
    }
    chunks.push(&data[start..]);
    chunks
}

#[derive(Clone)]
pub struct Vocabulary {
    pub merges: Vec<(u32, u32)>,
    pub special_tokens: Vec<String>,
    ranks: HashMap<(u32, u32), u32>,
    token_bytes: Vec<Vec<u8>>,
    special_ids: HashMap<String, u32>,
}

impl Vocabulary {
    pub fn new(merges: Vec<(u32, u32)>, special_tokens: Vec<String>) -> Result<Self> {
        let mut ranks = HashMap::with_capacity(merges.len());
        let mut token_bytes: Vec<Vec<u8>> = (0..BYTE_VOCAB_SIZE as u32).map(|b| vec![b as u8]).collect();
        for (rank, &(left, right)) in merges.iter().enumerate() {
            let (li, ri) = (left as usize, right as usize);
            if li >= token_bytes.len() || ri >= token_bytes.len() {
                return Err(TokenizerError::Invalid(format!(
                    "merge {rank} references a token that does not exist yet"
                )));
            }
            if ranks.contains_key(&(left, right)) {
                return Err(TokenizerError::Invalid(format!("duplicate merge at {rank}")));
            }
            ranks.insert((left, right), rank as u32);
            let mut bytes = token_bytes[li].clone();
            bytes.extend_from_slice(&token_bytes[ri]);
            token_bytes.push(bytes);
        }
        let base = token_bytes.len() as u32;
        let mut special_ids = HashMap::new();
        for (i, tok) in special_tokens.iter().enumerate() {
            special_ids.insert(tok.clone(), base + i as u32);
        }
        Ok(Self { merges, special_tokens, ranks, token_bytes, special_ids })
    }

    pub fn with_default_specials(merges: Vec<(u32, u32)>) -> Result<Self> {
        Self::new(merges, SPECIAL_TOKENS.iter().map(|s| s.to_string()).collect())
    }

    pub fn size(&self) -> usize {
        self.token_bytes.len() + self.special_tokens.len()
    }

    pub fn num_merges(&self) -> usize {
        self.merges.len()
    }

    pub fn token_bytes(&self, id: u32) -> Option<&[u8]> {
        self.token_bytes.get(id as usize).map(|v| v.as_slice())
    }

    pub fn special_id(&self, token: &str) -> Option<u32> {
        self.special_ids.get(token).copied()
    }

    pub fn id_to_special(&self, id: u32) -> Option<&str> {
        let idx = id as usize;
        if idx < self.token_bytes.len() {
            return None;
        }
        self.special_tokens.get(idx - self.token_bytes.len()).map(|s| s.as_str())
    }

    pub fn from_file(path: impl AsRef<Path>) -> Result<Self> {
        let text = std::fs::read_to_string(path)?;
        Self::from_json_str(&text)
    }

    pub fn from_json_str(text: &str) -> Result<Self> {
        let mut file: FileFormat = serde_json::from_str(text)?;
        if let Some(fmt) = &file.format {
            if fmt != "aether-bpe" {
                return Err(TokenizerError::Invalid(format!("unsupported format {fmt}")));
            }
        }
        if let Some(v) = file.version {
            if v > FORMAT_VERSION {
                return Err(TokenizerError::Invalid(format!("unsupported version {v}")));
            }
        }
        if file.merges.is_empty() && file.vocab_size.unwrap_or(0) > BYTE_VOCAB_SIZE {
            return Err(TokenizerError::Invalid("merge list is empty".into()));
        }
        let specials = file
            .special_tokens
            .take()
            .unwrap_or_else(|| SPECIAL_TOKENS.iter().map(|s| s.to_string()).collect());
        let vocab = Self::new(file.merges.iter().map(|m| (m[0], m[1])).collect(), specials)?;
        if let Some(stated) = file.vocab_size {
            if stated != vocab.size() {
                return Err(TokenizerError::Invalid(format!(
                    "vocab_size says {stated}, derived {}",
                    vocab.size()
                )));
            }
        }
        let _ = file.byte_fallback;
        Ok(vocab)
    }

    pub fn to_json_string(&self) -> String {
        serde_json::json!({
            "format": "aether-bpe",
            "version": FORMAT_VERSION,
            "merges": self.merges.iter().map(|(a, b)| [a, b]).collect::<Vec<_>>(),
            "special_tokens": self.special_tokens,
            "byte_fallback": true,
            "vocab_size": self.size(),
        })
        .to_string()
    }
}

pub struct BPETokenizer {
    pub vocab: Vocabulary,
}

impl BPETokenizer {
    pub fn new(vocab: Vocabulary) -> Self {
        Self { vocab }
    }

    pub fn from_file(path: impl AsRef<Path>) -> Result<Self> {
        Ok(Self::new(Vocabulary::from_file(path)?))
    }

    pub fn vocab_size(&self) -> usize {
        self.vocab.size()
    }

    pub fn eos_id(&self) -> u32 {
        self.vocab.special_id("<EOS>").unwrap_or(0)
    }

    pub fn bos_id(&self) -> u32 {
        self.vocab.special_id("<BOS>").unwrap_or(0)
    }

    pub fn pad_id(&self) -> u32 {
        self.vocab.special_id("<PAD>").unwrap_or(0)
    }

    pub fn special_id(&self, name: &str) -> Option<u32> {
        self.vocab.special_id(name)
    }

    fn bpe(&self, chunk: &[u8]) -> Vec<u32> {
        if chunk.len() == 1 {
            return vec![chunk[0] as u32];
        }
        let mut ids: Vec<u32> = chunk.iter().map(|b| *b as u32).collect();
        while ids.len() > 1 {
            let mut best: Option<(u32, usize)> = None;
            for i in 0..ids.len() - 1 {
                if let Some(&rank) = self.vocab.ranks.get(&(ids[i], ids[i + 1])) {
                    if best.map_or(true, |(r, _)| rank < r) {
                        best = Some((rank, i));
                    }
                }
            }
            let Some((rank, pos)) = best else { break };
            let (left, right) = (ids[pos], ids[pos + 1]);
            let new_id = BYTE_VOCAB_SIZE as u32 + rank;
            let mut merged = Vec::with_capacity(ids.len());
            let mut i = 0usize;
            while i < ids.len() {
                if i + 1 < ids.len() && ids[i] == left && ids[i + 1] == right {
                    merged.push(new_id);
                    i += 2;
                } else {
                    merged.push(ids[i]);
                    i += 1;
                }
            }
            ids = merged;
        }
        ids
    }

    /// Encode text with optional BOS/EOS. Special token literals are kept.
    pub fn encode(&self, text: &str) -> Vec<u32> {
        let bytes = text.as_bytes();
        let specials: Vec<(&String, u32)> = self
            .vocab
            .special_tokens
            .iter()
            .filter_map(|s| self.vocab.special_id(s).map(|id| (s, id)))
            .collect();
        let mut ids = Vec::new();
        let mut start = 0usize;
        let mut i = 0usize;
        while i < bytes.len() {
            let mut matched = None;
            for (token, id) in &specials {
                if bytes[i..].starts_with(token.as_bytes()) {
                    matched = Some((token.len(), *id));
                    break;
                }
            }
            match matched {
                Some((len, id)) => {
                    if i > start {
                        for chunk in pretokenize_bytes(&bytes[start..i]) {
                            ids.extend(self.bpe(chunk));
                        }
                    }
                    ids.push(id);
                    i += len;
                    start = i;
                }
                None => i += 1,
            }
        }
        if start < bytes.len() {
            for chunk in pretokenize_bytes(&bytes[start..]) {
                ids.extend(self.bpe(chunk));
            }
        }
        ids
    }

    pub fn encode_with_specials(&self, text: &str, add_bos: bool, add_eos: bool) -> Vec<u32> {
        let mut ids = Vec::new();
        if add_bos {
            ids.push(self.bos_id());
        }
        ids.extend(self.encode(text));
        if add_eos {
            ids.push(self.eos_id());
        }
        ids
    }

    pub fn encode_batch(&self, texts: &[&str]) -> Vec<Vec<u32>> {
        texts.par_iter().map(|t| self.encode(t)).collect()
    }

    pub fn decode(&self, ids: &[u32]) -> Result<String> {
        let mut bytes: Vec<u8> = Vec::new();
        for &id in ids {
            if let Some(b) = self.vocab.token_bytes(id) {
                bytes.extend_from_slice(b);
            } else if self.vocab.id_to_special(id).is_none() {
                return Err(TokenizerError::OutOfRange(id));
            }
        }
        Ok(String::from_utf8_lossy(&bytes).into_owned())
    }

    pub fn decode_skip_special(&self, ids: &[u32]) -> Result<String> {
        let mut bytes: Vec<u8> = Vec::new();
        for &id in ids {
            if let Some(b) = self.vocab.token_bytes(id) {
                bytes.extend_from_slice(b);
            } else if self.vocab.id_to_special(id).is_none() {
                return Err(TokenizerError::OutOfRange(id));
            }
        }
        Ok(String::from_utf8_lossy(&bytes).into_owned())
    }

    pub fn token_text(&self, id: u32) -> String {
        if let Some(b) = self.vocab.token_bytes(id) {
            String::from_utf8_lossy(b).into_owned()
        } else {
            self.vocab.id_to_special(id).unwrap_or("").to_string()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tiny() -> BPETokenizer {
        // merge "h"+"e" -> 256, then (256)+"l" -> 257, then 257+"l" -> 258,
        // then (258)+"o" -> 259 => "hello"
        let merges = vec![(104, 101), (256, 108), (257, 108), (258, 111), (119, 111)];
        BPETokenizer::new(Vocabulary::with_default_specials(merges).unwrap())
    }

    #[test]
    fn byte_fallback_roundtrip() {
        let tok = tiny();
        let text = "hello world 世界 \n\t ünïcode!";
        let ids = tok.encode(text);
        assert_eq!(tok.decode(&ids).unwrap(), text);
        assert!(tok.decode_skip_special(&ids).unwrap() == text);
    }

    #[test]
    fn learned_merge_is_used() {
        let tok = tiny();
        let ids = tok.encode("hello");
        assert_eq!(ids, vec![259]);
        assert_eq!(ids.len(), 1);
    }

    #[test]
    fn pretokenizer_runs_by_class() {
        let chunks = pretokenize_bytes(b"ab 12\ncd");
        assert_eq!(chunks, vec![b"ab".as_slice(), b" ", b"12", b"\n", b"cd"]);
    }

    #[test]
    fn special_tokens_are_split() {
        let tok = tiny();
        let ids = tok.encode("<BOS>hello<EOS>");
        assert_eq!(ids[0], tok.bos_id());
        assert_eq!(ids[1], 259);
        assert_eq!(ids[2], tok.eos_id());
        assert_eq!(tok.decode(&ids).unwrap(), "hello");
    }

    #[test]
    fn json_roundtrip() {
        let tok = tiny();
        let json = tok.vocab.to_json_string();
        let restored = Vocabulary::from_json_str(&json).unwrap();
        assert_eq!(restored.size(), tok.vocab_size());
        assert_eq!(restored.merges, tok.vocab.merges);
        assert_eq!(BPETokenizer::new(restored).encode("hello world"), tok.encode("hello world"));
    }

    #[test]
    fn rejects_corrupt_vocabulary() {
        let bad = r#"{"format":"aether-bpe","version":1,"merges":[[999,1]],"vocab_size":300}"#;
        assert!(Vocabulary::from_json_str(bad).is_err());
        let future = r#"{"format":"aether-bpe","version":99,"merges":[],"vocab_size":263}"#;
        assert!(Vocabulary::from_json_str(future).is_err());
    }

    #[test]
    fn batch_encoding_matches_single() {
        let tok = tiny();
        let texts = ["hello", "world hello", "", "hello world"];
        let batch = tok.encode_batch(&texts);
        for (t, b) in texts.iter().zip(batch.iter()) {
            assert_eq!(&tok.encode(t), b);
        }
    }
}
