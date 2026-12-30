// SPDX-License-Identifier: Apache-2.0 OR MIT
//! Memory-mapped Safetensors loading and tensor extraction.

use super::config::HfConfig;
use super::json::parse_json_rejecting_duplicate_keys;
use super::manifest::{
    MAX_HEADER_BYTES, find_index_file, indexed_shards, list_safetensors_files, read_index,
};
use super::model_load;
use super::validate::expected_tensor_byte_size;
use crate::error::{HybridError, Result};
use engram_parser::f16_bits_to_f32 as f16_to_f32;
use memmap2::Mmap;
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File};
use std::io::Read;
use std::ops::Range;
use std::path::{Path, PathBuf};

// ── Tensor loading backend ──────────────────────────────────────────────

/// Metadata extracted from a Hugging Face `config.json` for adapter
/// resolution.
#[derive(Debug, Clone)]
pub struct SafetensorsMetadata {
    pub architecture: String,
    pub hidden_size: usize,
    pub num_layers: usize,
    pub num_experts: usize,
    pub expert_used_count: usize,
    pub vocab_size: usize,
}

/// Memory-mapped Safetensors checkpoint with indexed tensor access.
#[derive(Debug)]
pub struct MappedSafetensorsCheckpoint {
    shards: Vec<MappedShard>,
    tensor_map: BTreeMap<String, TensorLocation>,
    pub metadata: SafetensorsMetadata,
}

#[derive(Debug, Clone)]
struct TensorLocation {
    shard_idx: usize,
    dtype: String,
    shape: Vec<usize>,
    data_offsets: [usize; 2],
}

#[derive(Debug)]
struct MappedShard {
    path: PathBuf,
    mmap: Mmap,
    data_start: usize,
}

impl MappedShard {
    fn open(path: PathBuf) -> Result<Self> {
        let file = File::open(&path).map_err(|e| model_load(&path, e.to_string()))?;
        // SAFETY: As with the GGUF loader, the checkpoint must not be modified
        // while in use. Parse the header from the same mapping we keep for reads.
        let mmap = unsafe { Mmap::map(&file) }.map_err(|e| model_load(&path, e.to_string()))?;
        let mut len_bytes = [0u8; 8];
        (&mmap[..])
            .read_exact(&mut len_bytes)
            .map_err(|e| model_load(&path, format!("read header length: {e}")))?;
        let header_len = u64::from_le_bytes(len_bytes);
        if header_len > MAX_HEADER_BYTES as u64 {
            return Err(model_load(
                &path,
                format!("header length {header_len} exceeds limit {MAX_HEADER_BYTES}"),
            ));
        }
        let data_start = 8 + header_len as usize;
        if data_start > mmap.len() {
            return Err(model_load(&path, "header extends beyond file".into()));
        }
        Ok(Self {
            path,
            mmap,
            data_start,
        })
    }

    fn index_tensors(
        &self,
        shard_idx: usize,
        mut expected: Option<BTreeSet<String>>,
        tensors: &mut BTreeMap<String, TensorLocation>,
    ) -> Result<()> {
        let header = parse_json_rejecting_duplicate_keys(
            &self.mmap[8..self.data_start],
            &self.path,
            "header",
        )?;
        let Value::Object(object) = header else {
            return Err(model_load(
                &self.path,
                "Safetensors header must be a JSON object".into(),
            ));
        };
        for (name, value) in object {
            if name == "__metadata__" {
                continue;
            }
            let selected = match &mut expected {
                Some(names) => names.remove(&name),
                None => !tensors.contains_key(&name),
            };
            if selected {
                let location = self.tensor_location(shard_idx, &name, &value)?;
                tensors.insert(name, location);
            }
        }
        if let Some(missing) = expected.and_then(|names| names.into_iter().next()) {
            return Err(model_load(
                &self.path,
                format!("tensor '{missing}' listed in weight_map but missing from shard header"),
            ));
        }
        Ok(())
    }

    fn tensor_location(
        &self,
        shard_idx: usize,
        name: &str,
        value: &Value,
    ) -> Result<TensorLocation> {
        let invalid = |reason: &str| model_load(&self.path, format!("tensor '{name}' {reason}"));
        let tensor = value
            .as_object()
            .ok_or_else(|| invalid("metadata must be an object"))?;
        let dtype = tensor
            .get("dtype")
            .and_then(Value::as_str)
            .ok_or_else(|| invalid("missing dtype"))?;
        let as_size = |v: &Value| v.as_u64().and_then(|v| usize::try_from(v).ok());
        let shape = tensor
            .get("shape")
            .and_then(Value::as_array)
            .ok_or_else(|| invalid("missing shape"))?
            .iter()
            .map(as_size)
            .collect::<Option<Vec<_>>>()
            .ok_or_else(|| invalid("invalid shape"))?;
        let offsets = tensor
            .get("data_offsets")
            .and_then(Value::as_array)
            .ok_or_else(|| invalid("missing data_offsets"))?;
        let [start, end] = offsets.as_slice() else {
            return Err(invalid("data_offsets must have length 2"));
        };
        let start = as_size(start).ok_or_else(|| invalid("invalid start offset"))?;
        let end = as_size(end).ok_or_else(|| invalid("invalid end offset"))?;
        if start > end || end > self.mmap.len() - self.data_start {
            return Err(invalid("data range invalid"));
        }
        let expected = expected_tensor_byte_size(dtype, &shape, &self.path, name)?;
        if expected != end - start {
            return Err(invalid(&format!(
                "byte size mismatch: expected {expected}, got {}",
                end - start
            )));
        }
        Ok(TensorLocation {
            shard_idx,
            dtype: dtype.to_owned(),
            shape,
            data_offsets: [start, end],
        })
    }
}

impl MappedSafetensorsCheckpoint {
    /// Map a directory with a Hugging Face configuration and one or more shards.
    /// An index selects the owning shard for each tensor. Without an index,
    /// repeated names resolve to the last shard in sorted path order.
    pub fn from_directory(path: &str) -> Result<Self> {
        let root = Path::new(path);
        if !root.is_dir() {
            return Err(HybridError::ModelLoad {
                path: path.to_owned(),
                reason: "path is not a directory".into(),
            });
        }

        let config = Self::read_config(root)?;

        let mut shards = Vec::new();
        let mut tensor_map = BTreeMap::new();
        let mut map_shard = |path, expected| -> Result<()> {
            let shard = MappedShard::open(path)?;
            shard.index_tensors(shards.len(), expected, &mut tensor_map)?;
            shards.push(shard);
            Ok(())
        };
        if let Some(index_path) = find_index_file(root)? {
            let index = read_index(&index_path)?;
            for (path, names) in indexed_shards(root, &index_path, index.weight_map)? {
                map_shard(path, Some(names))?;
            }
        } else {
            let paths = list_safetensors_files(root)?;
            if paths.is_empty() {
                return Err(model_load(root, "no .safetensors files found".into()));
            }
            // Without an index the last sorted shard owns a repeated name.
            // Visit it first so shadowed records need no validation or second pass.
            for path in paths.into_iter().rev() {
                map_shard(path, None)?;
            }
        }

        let hidden_size = config.resolved_hidden_size().ok_or_else(|| {
            model_load(
                &root.join("config.json"),
                "config.json missing hidden_size (top-level or text_config)".into(),
            )
        })?;
        let num_layers = config.resolved_num_layers().ok_or_else(|| {
            model_load(
                &root.join("config.json"),
                "config.json missing num_hidden_layers (top-level or text_config)".into(),
            )
        })?;
        let vocab_size = config.resolved_vocab_size().ok_or_else(|| {
            model_load(
                &root.join("config.json"),
                "config.json missing vocab_size (top-level or text_config)".into(),
            )
        })?;
        let metadata = SafetensorsMetadata {
            architecture: config.architectures.first().cloned().unwrap_or_default(),
            hidden_size,
            num_layers,
            // Prefer MoE-specific keys (num_local_experts / n_routed_experts)
            // before defaulting to 1 (Codex: Granite/Moonlight ST packs).
            num_experts: config.resolved_num_experts(),
            expert_used_count: config.resolved_expert_used_count(),
            vocab_size,
        };

        Ok(Self {
            shards,
            tensor_map,
            metadata,
        })
    }

    fn tensor_data(&self, name: &str, path: &str) -> Result<(&TensorLocation, &[u8])> {
        let loc = self
            .tensor_map
            .get(name)
            .ok_or_else(|| HybridError::MissingTensor {
                name: name.to_owned(),
                path: path.to_owned(),
            })?;
        let shard = &self.shards[loc.shard_idx];
        let base = shard.data_start;
        let [start, end] = loc.data_offsets;
        Ok((loc, &shard.mmap[base + start..base + end]))
    }

    /// Extract a full tensor as `Vec<f32>`, converting packed and half types.
    pub fn extract_tensor_f32(&self, name: &str, path: &str) -> Result<Vec<f32>> {
        let (loc, bytes) = self.tensor_data(name, path)?;
        loc.decode(name, bytes, 0..loc.shape.iter().product())
    }

    /// Extract a single row without allocating the rest of the embedding table.
    pub fn extract_token_embedding(
        &self,
        name: &str,
        path: &str,
        token_id: usize,
    ) -> Result<Vec<f32>> {
        let (loc, bytes) = self.tensor_data(name, path)?;
        let &[rows, width] = loc.shape.as_slice() else {
            return Err(HybridError::UnsupportedFormat(format!(
                "token embedding tensor '{name}' must be rank-2, got {:?}",
                loc.shape
            )));
        };
        if token_id >= rows {
            return Err(HybridError::InputLengthMismatch {
                expected: rows,
                got: token_id,
            });
        }
        let start = token_id * width;
        loc.decode(name, bytes, start..start + width)
    }

    pub fn tensor_info(&self, name: &str) -> Option<(&str, &[usize])> {
        self.tensor_map
            .get(name)
            .map(|loc| (loc.dtype.as_str(), loc.shape.as_slice()))
    }

    fn read_config(root: &Path) -> Result<HfConfig> {
        let config_path = root.join("config.json");
        let bytes = fs::read(&config_path).map_err(|e| model_load(&config_path, e.to_string()))?;
        serde_json::from_slice(&bytes)
            .map_err(|e| model_load(&config_path, format!("parse config.json: {e}")))
    }
}

impl TensorLocation {
    // from_directory validates the shape product and byte count. Index the
    // tensor by element because adjacent 4-bit rows can share a byte.
    fn decode(&self, name: &str, bytes: &[u8], elements: Range<usize>) -> Result<Vec<f32>> {
        let values = match self.dtype.as_str() {
            "F32" => bytes.as_chunks::<4>().0[elements]
                .iter()
                .copied()
                .map(f32::from_le_bytes)
                .collect(),
            "F16" | "BF16" => {
                let convert = if self.dtype == "F16" {
                    f16_to_f32
                } else {
                    bf16_to_f32
                };
                bytes.as_chunks::<2>().0[elements]
                    .iter()
                    .map(|&word| convert(u16::from_le_bytes(word)))
                    .collect()
            }
            "INT4" | "I4" | "U4" => {
                let signed = self.dtype == "I4";
                elements
                    .map(|i| {
                        let byte = bytes[i / 2];
                        let nibble = if i % 2 == 0 { byte & 15 } else { byte >> 4 };
                        if signed {
                            ((nibble as i8) << 4 >> 4) as f32
                        } else {
                            nibble as f32
                        }
                    })
                    .collect()
            }
            other => {
                return Err(HybridError::UnsupportedFormat(format!(
                    "tensor '{name}' has unsupported Safetensors dtype '{other}'"
                )));
            }
        };
        Ok(values)
    }
}

/// Convert a BF16 bit pattern to `f32`.
pub fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}
