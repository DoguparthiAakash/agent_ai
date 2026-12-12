//! Minimal SafeTensors reader and writer (no unsafe deserialization).
//!
//! Format: 8-byte little-endian header length, JSON header, then raw tensor
//! data. Every offset and dtype is validated before memory is read.

use std::collections::HashMap;
use std::path::Path;

use aether_tensor::Tensor;
use serde_json::Value;

use crate::model::ModelError;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DType {
    F32,
    F16,
    BF16,
    I8,
    U8,
    I32,
}

impl DType {
    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "F32" => Some(DType::F32),
            "F16" => Some(DType::F16),
            "BF16" => Some(DType::BF16),
            "I8" => Some(DType::I8),
            "U8" => Some(DType::U8),
            "I32" => Some(DType::I32),
            _ => None,
        }
    }

    pub fn name(&self) -> &'static str {
        match self {
            DType::F32 => "F32",
            DType::F16 => "F16",
            DType::BF16 => "BF16",
            DType::I8 => "I8",
            DType::U8 => "U8",
            DType::I32 => "I32",
        }
    }

    pub fn itemsize(&self) -> usize {
        match self {
            DType::F32 | DType::I32 => 4,
            DType::F16 | DType::BF16 => 2,
            DType::I8 | DType::U8 => 1,
        }
    }
}

/// A tensor as stored in the file: f32 values plus the original dtype.
pub struct StoredTensor {
    pub name: String,
    pub dtype: DType,
    pub shape: Vec<usize>,
    pub values: Vec<f32>,
    pub raw_int: Option<Vec<i32>>,
}

fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits >> 15) & 1) as u32;
    let exp = ((bits >> 10) & 0x1f) as u32;
    let mantissa = (bits & 0x3ff) as u32;
    let value = if exp == 0 {
        if mantissa == 0 {
            0.0
        } else {
            (mantissa as f32 / 1024.0) * 2f32.powi(-14)
        }
    } else if exp == 0x1f {
        if mantissa == 0 {
            f32::INFINITY
        } else {
            f32::NAN
        }
    } else {
        (1.0 + mantissa as f32 / 1024.0) * 2f32.powi(exp as i32 - 15)
    };
    if sign == 1 {
        -value
    } else {
        value
    }
}

fn f32_to_f16(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let mantissa = bits & 0x7f_ffff;
    if exp == 0xff {
        return sign | 0x7c00 | if mantissa != 0 { 0x200 } else { 0 };
    }
    let new_exp = exp - 127 + 15;
    if new_exp >= 0x1f {
        return sign | 0x7c00;
    }
    if new_exp <= 0 {
        if new_exp < -10 {
            return sign;
        }
        let mant = (mantissa | 0x80_0000) >> (1 - new_exp) as u32;
        return sign | (mant >> 13) as u16;
    }
    sign | ((new_exp as u16) << 10) | ((mantissa >> 13) as u16)
}

fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

fn f32_to_bf16(value: f32) -> u16 {
    (value.to_bits() >> 16) as u16
}

/// Read all tensors from a SafeTensors file.
pub fn load_safetensors(path: impl AsRef<Path>) -> Result<HashMap<String, StoredTensor>, ModelError> {
    let bytes = std::fs::read(path.as_ref())?;
    if bytes.len() < 8 {
        return Err(ModelError::Format("file is shorter than the safetensors header".into()));
    }
    let header_len = u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize;
    if header_len == 0 || header_len > bytes.len() - 8 || header_len > 256 * 1024 * 1024 {
        return Err(ModelError::Format("invalid safetensors header length".into()));
    }
    let header_text = std::str::from_utf8(&bytes[8..8 + header_len])
        .map_err(|_| ModelError::Format("safetensors header is not UTF-8".into()))?;
    let header: Value = serde_json::from_str(header_text)
        .map_err(|e| ModelError::Format(format!("safetensors header JSON: {e}")))?;
    let data = &bytes[8 + header_len..];
    let obj = header
        .as_object()
        .ok_or_else(|| ModelError::Format("safetensors header is not an object".into()))?;

    let mut out = HashMap::new();
    let mut used: Vec<(usize, usize)> = Vec::new();
    for (name, meta) in obj {
        if name == "__metadata__" {
            continue;
        }
        let dtype_str = meta
            .get("dtype")
            .and_then(|v| v.as_str())
            .ok_or_else(|| ModelError::Format(format!("tensor {name}: missing dtype")))?;
        let dtype = DType::parse(dtype_str)
            .ok_or_else(|| ModelError::Format(format!("tensor {name}: unsupported dtype {dtype_str}")))?;
        let shape: Vec<usize> = meta
            .get("shape")
            .and_then(|v| v.as_array())
            .ok_or_else(|| ModelError::Format(format!("tensor {name}: missing shape")))?
            .iter()
            .map(|v| v.as_u64().unwrap_or(0) as usize)
            .collect();
        let offsets = meta
            .get("data_offsets")
            .and_then(|v| v.as_array())
            .filter(|a| a.len() == 2)
            .ok_or_else(|| ModelError::Format(format!("tensor {name}: bad data_offsets")))?;
        let start = offsets[0].as_u64().unwrap_or(u64::MAX) as usize;
        let end = offsets[1].as_u64().unwrap_or(u64::MAX) as usize;
        if start > end || end > data.len() {
            return Err(ModelError::Format(format!("tensor {name}: offsets outside the file")));
        }
        for (s, e) in &used {
            if start < *e && *s < end {
                return Err(ModelError::Format(format!("tensor {name}: overlapping data")));
            }
        }
        used.push((start, end));
        let count: usize = shape.iter().product();
        if count * dtype.itemsize() != end - start {
            return Err(ModelError::Format(format!(
                "tensor {name}: shape {shape:?} does not match its byte length"
            )));
        }
        let raw = &data[start..end];
        let mut values = Vec::with_capacity(count);
        let mut raw_int = None;
        match dtype {
            DType::F32 => {
                for c in raw.chunks_exact(4) {
                    values.push(f32::from_le_bytes(c.try_into().unwrap()));
                }
            }
            DType::F16 => {
                for c in raw.chunks_exact(2) {
                    values.push(f16_to_f32(u16::from_le_bytes(c.try_into().unwrap())));
                }
            }
            DType::BF16 => {
                for c in raw.chunks_exact(2) {
                    values.push(bf16_to_f32(u16::from_le_bytes(c.try_into().unwrap())));
                }
            }
            DType::I8 => {
                let ints: Vec<i32> = raw.iter().map(|b| *b as i8 as i32).collect();
                values = ints.iter().map(|v| *v as f32).collect();
                raw_int = Some(ints);
            }
            DType::U8 => {
                let ints: Vec<i32> = raw.iter().map(|b| *b as i32).collect();
                values = ints.iter().map(|v| *v as f32).collect();
                raw_int = Some(ints);
            }
            DType::I32 => {
                let ints: Vec<i32> = raw
                    .chunks_exact(4)
                    .map(|c| i32::from_le_bytes(c.try_into().unwrap()))
                    .collect();
                values = ints.iter().map(|v| *v as f32).collect();
                raw_int = Some(ints);
            }
        }
        out.insert(
            name.clone(),
            StoredTensor { name: name.clone(), dtype, shape, values, raw_int },
        );
    }
    Ok(out)
}

/// Write tensors as SafeTensors (all stored as F32).
pub fn save_safetensors(
    path: impl AsRef<Path>,
    tensors: &[(String, Tensor)],
    metadata: &HashMap<String, String>,
) -> Result<(), ModelError> {
    let mut header = serde_json::Map::new();
    let mut data: Vec<u8> = Vec::new();
    for (name, tensor) in tensors {
        let start = data.len();
        for v in &tensor.data {
            data.extend_from_slice(&v.to_le_bytes());
        }
        let end = data.len();
        header.insert(
            name.clone(),
            serde_json::json!({
                "dtype": "F32",
                "shape": tensor.shape,
                "data_offsets": [start, end],
            }),
        );
    }
    if !metadata.is_empty() {
        header.insert(
            "__metadata__".into(),
            serde_json::Value::Object(metadata.iter().map(|(k, v)| (k.clone(), serde_json::Value::String(v.clone()))).collect()),
        );
    }
    let header_bytes = serde_json::to_vec(&serde_json::Value::Object(header))?;
    let mut out = Vec::with_capacity(8 + header_bytes.len() + data.len());
    out.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
    out.extend_from_slice(&header_bytes);
    out.extend_from_slice(&data);
    std::fs::write(path, out)?;
    Ok(())
}

/// Write quantized tensors: integer payload plus fp32 scales.
pub fn save_quantized(
    path: impl AsRef<Path>,
    tensors: &[(String, Vec<i32>, DType, Vec<usize>)],
) -> Result<(), ModelError> {
    let mut header = serde_json::Map::new();
    let mut data: Vec<u8> = Vec::new();
    for (name, values, dtype, shape) in tensors {
        let start = data.len();
        for v in values {
            match dtype {
                DType::I8 => data.push((*v).clamp(-128, 127) as i8 as u8),
                DType::U8 => data.push((*v).clamp(0, 255) as u8),
                _ => return Err(ModelError::Format("quantized payload must be I8 or U8".into())),
            }
        }
        let end = data.len();
        header.insert(
            name.clone(),
            serde_json::json!({
                "dtype": dtype.name(),
                "shape": shape,
                "data_offsets": [start, end],
            }),
        );
    }
    let header_bytes = serde_json::to_vec(&serde_json::Value::Object(header))?;
    let mut out = Vec::with_capacity(8 + header_bytes.len() + data.len());
    out.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
    out.extend_from_slice(&header_bytes);
    out.extend_from_slice(&data);
    std::fs::write(path, out)?;
    Ok(())
}

#[allow(dead_code)]
fn _keep_helpers(value: f32) -> (u16, u16) {
    (f32_to_f16(value), f32_to_bf16(value))
}

#[cfg(test)]
mod tests {
    use super::*;
    use aether_tensor::Tensor;

    #[test]
    fn float16_conversion_roundtrip() {
        for v in [0.0f32, 1.0, -2.5, 0.1, 65504.0, 1e-5] {
            let back = f16_to_f32(f32_to_f16(v));
            assert!((back - v).abs() <= v.abs() * 1e-3 + 1e-6, "{v} -> {back}");
        }
    }

    #[test]
    fn bfloat16_conversion() {
        let v = 1.5f32;
        assert_eq!(bf16_to_f32(f32_to_bf16(v)), v);
        assert!((bf16_to_f32(f32_to_bf16(0.1)) - 0.1).abs() < 1e-2);
    }

    #[test]
    fn save_and_load_roundtrip() {
        let dir = std::env::temp_dir().join(format!("aether_st_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("t.safetensors");
        let t = Tensor::from_vec(vec![1., 2., 3., 4.], vec![2, 2]).unwrap();
        save_safetensors(&path, &[("w".to_string(), t)], &HashMap::new()).unwrap();
        let loaded = load_safetensors(&path).unwrap();
        assert_eq!(loaded["w"].values, vec![1., 2., 3., 4.]);
        assert_eq!(loaded["w"].shape, vec![2, 2]);
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn rejects_truncated_file() {
        let dir = std::env::temp_dir().join(format!("aether_st_bad_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("bad.safetensors");
        std::fs::write(&path, b"short").unwrap();
        assert!(load_safetensors(&path).is_err());
        std::fs::remove_dir_all(&dir).ok();
    }
}
