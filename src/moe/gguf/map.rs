// SPDX-License-Identifier: Apache-2.0 OR MIT
//! Mapped GGUF checkpoint access, probe/mmap, and tensor extraction.

use super::super::ggml::{
    GGML_TYPE_F16, GGML_TYPE_F32, GGML_TYPE_IQ3_S, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K, GGML_TYPE_Q8_0,
};
#[cfg(feature = "cuda")]
use super::cuda_register::RegisteredTensorSliceU16;
use super::dequant::decode_packed;
use super::metadata::{GgufMetadata, GgufTensorInfo, parse_checkpoint_layout};
use crate::error::{HybridError, Result};
use engram_parser::{f16_bits_to_f32, packed_row_size};
use memmap2::{MmapMut, MmapOptions};
use std::collections::HashMap;
use std::fs::OpenOptions;
use std::slice;

#[derive(Debug)]
pub(in crate::moe) struct MappedGgufCheckpoint {
    // `registered_gpu_synapse` holds a CUDA host-registration over pages owned
    // by `mmap`, so `cuMemHostUnregister` must run while the mapping is still
    // valid. Declaration order below puts it first, but the explicit `Drop`
    // impl is what actually guarantees it: a future field reorder or refactor
    // would otherwise silently reintroduce unregister-after-munmap.
    #[cfg(feature = "cuda")]
    registered_gpu_synapse: Option<RegisteredTensorSliceU16>,
    mmap: MmapMut,
    tensors: HashMap<String, GgufTensorInfo>,
    metadata: GgufMetadata,
}

#[cfg(feature = "cuda")]
impl Drop for MappedGgufCheckpoint {
    fn drop(&mut self) {
        // Release the CUDA host-registration before `mmap` is dropped, so the
        // pages are still mapped when `cuMemHostUnregister` runs. Taking the
        // Option drops the registration here rather than relying on field
        // declaration order.
        self.registered_gpu_synapse.take();
    }
}

impl MappedGgufCheckpoint {
    pub(in crate::moe) fn extract_token_embedding(
        &self,
        tensor_name: &str,
        path: &str,
        token_id: usize,
    ) -> Result<Vec<f32>> {
        let info = self.tensor_info(tensor_name, path)?;
        let &[width, rows] = info.dims.as_slice() else {
            return Err(HybridError::UnsupportedFormat(format!(
                "tensor '{tensor_name}' must be rank-2"
            )));
        };
        if token_id >= rows {
            return Err(HybridError::InputLengthMismatch {
                expected: rows,
                got: token_id,
            });
        }
        match info.ggml_type {
            GGML_TYPE_F32 => {
                let weights = self.f32_tensor(tensor_name, path)?;
                Ok(weights[token_id * width..(token_id + 1) * width].to_vec())
            }
            GGML_TYPE_F16 => {
                let bytes = self.tensor_bytes(info, 2, info.n_elements, path, tensor_name)?;
                let row = &bytes[token_id * width * 2..(token_id + 1) * width * 2];
                Ok(row
                    .chunks_exact(2)
                    .map(|b| f16_bits_to_f32(u16::from_le_bytes([b[0], b[1]])))
                    .collect())
            }
            GGML_TYPE_Q8_0 | GGML_TYPE_Q5_K | GGML_TYPE_Q6_K => {
                let bytes = self.packed_bytes(info, token_id, 1, path, tensor_name)?;
                decode_packed(info.ggml_type, bytes, &[width])
            }
            GGML_TYPE_IQ3_S => Err(HybridError::UnsupportedFormat(format!(
                "tensor '{tensor_name}' uses IQ3_S token embeddings; checkpoint-backed token embedding extraction is unsupported for this quantization"
            ))),
            other => Err(HybridError::UnsupportedFormat(format!(
                "tensor '{tensor_name}' has unsupported ggml_type={other}"
            ))),
        }
    }
}

pub(in crate::moe) fn probe_and_map_checkpoint(path: &str) -> Result<MappedGgufCheckpoint> {
    let file = OpenOptions::new()
        .read(true)
        .open(path)
        .map_err(|e| HybridError::ModelLoad {
            path: path.to_owned(),
            reason: e.to_string(),
        })?;
    // SAFETY: The file is a valid, readable file descriptor opened above.
    // `map_copy` creates a private copy-on-write mapping that does not
    // write back to the underlying file.  The writable mapping is required
    // by `cuMemHostRegister_v2`, which expects a non-const pointer even
    // though it does not modify the memory contents.
    let mmap =
        unsafe { MmapOptions::new().map_copy(&file) }.map_err(|e| HybridError::ModelLoad {
            path: path.to_owned(),
            reason: format!("copy-on-write mmap failed: {e}"),
        })?;

    let parsed = parse_checkpoint_layout(&mmap, path)?;

    Ok(MappedGgufCheckpoint {
        mmap,
        tensors: parsed.tensors,
        #[cfg(feature = "cuda")]
        registered_gpu_synapse: None,
        metadata: parsed.metadata,
    })
}

impl MappedGgufCheckpoint {
    pub(in crate::moe) fn metadata(&self) -> &GgufMetadata {
        &self.metadata
    }

    #[cfg(test)]
    pub(in crate::moe) fn set_quantization_for_test(&mut self, quantization: String) {
        self.metadata.set_quantization_for_test(quantization);
    }

    #[cfg(test)]
    pub(in crate::moe) fn set_numeric_for_test(&mut self, key: &str, value: Option<u64>) {
        self.metadata.set_numeric_for_test(key, value);
    }

    pub(in crate::moe) fn has_tensor(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }

    pub(in crate::moe) fn find_first_tensor_with_suffix(&self, suffix: &str) -> Option<&str> {
        self.tensors
            .keys()
            .map(String::as_str)
            .filter(|name| name.ends_with(suffix))
            .min_by_key(|name| tensor_block_sort_key(name))
    }

    pub(in crate::moe) fn tensor_info<'a>(
        &'a self,
        name: &str,
        path: &str,
    ) -> Result<&'a GgufTensorInfo> {
        self.tensors
            .get(name)
            .ok_or_else(|| HybridError::MissingTensor {
                name: name.to_owned(),
                path: path.to_owned(),
            })
    }

    pub(in crate::moe) fn f32_tensor<'a>(&'a self, name: &str, path: &str) -> Result<&'a [f32]> {
        let info = self.tensor_info(name, path)?;
        if info.ggml_type != GGML_TYPE_F32 {
            return Err(HybridError::UnsupportedFormat(format!(
                "tensor '{name}' must be F32, got ggml_type={}",
                info.ggml_type
            )));
        }

        let bytes = self.tensor_bytes(info, size_of::<f32>(), info.n_elements, path, name)?;
        let start = info.absolute_offset;
        if !start.is_multiple_of(std::mem::align_of::<f32>()) {
            return Err(HybridError::ModelLoad {
                path: path.to_owned(),
                reason: format!("tensor '{name}' has misaligned F32 data offset {start}"),
            });
        }

        // SAFETY: tensor_bytes checked the complete range and the offset is
        // aligned. Every f32 bit pattern is valid. The slice borrows the mmap.
        Ok(unsafe { slice::from_raw_parts(bytes.as_ptr().cast(), info.n_elements) })
    }

    fn tensor_bytes(
        &self,
        info: &GgufTensorInfo,
        stride: usize,
        count: usize,
        path: &str,
        name: &str,
    ) -> Result<&[u8]> {
        let start = info.absolute_offset;
        stride
            .checked_mul(count)
            .and_then(|len| start.checked_add(len))
            .and_then(|end| self.mmap.get(start..end))
            .ok_or_else(|| HybridError::ModelLoad {
                path: path.to_owned(),
                reason: format!("tensor '{name}' extends beyond mapped file"),
            })
    }

    fn packed_bytes(
        &self,
        info: &GgufTensorInfo,
        first: usize,
        count: usize,
        path: &str,
        name: &str,
    ) -> Result<&[u8]> {
        let stride = packed_row_size(info.ggml_type, info.dims[0])
            .map_err(|e| HybridError::UnsupportedFormat(e.to_string()))?;
        // Callers request one validated token or the entire rank-2 tensor.
        let bytes = self.tensor_bytes(info, stride, first + count, path, name)?;
        Ok(&bytes[first * stride..])
    }

    #[cfg(feature = "cuda")]
    pub(in crate::moe) fn registered_f16_tensor<'a>(
        &'a mut self,
        name: &str,
        path: &str,
    ) -> Result<&'a [u16]> {
        let info = self.tensor_info(name, path)?.clone();
        if info.ggml_type != GGML_TYPE_F16 {
            return Err(HybridError::UnsupportedFormat(format!(
                "tensor '{name}' must be F16, got ggml_type={}",
                info.ggml_type
            )));
        }

        if self
            .registered_gpu_synapse
            .as_ref()
            .map(|registered| registered.tensor_name.as_str() == name)
            .unwrap_or(false)
        {
            return Ok(self
                .registered_gpu_synapse
                .as_ref()
                .expect("checked above")
                .as_slice());
        }

        self.registered_gpu_synapse = Some(RegisteredTensorSliceU16::register(
            name,
            &self.mmap,
            info.absolute_offset,
            info.n_elements,
            path,
        )?);

        Ok(self
            .registered_gpu_synapse
            .as_ref()
            .expect("registered above")
            .as_slice())
    }

    #[cfg(any(feature = "cuda", test))]
    pub(in crate::moe) fn dequantize_tensor(
        &self,
        name: &str,
        path: &str,
        expected_type: u32,
    ) -> Result<Vec<f32>> {
        let info = self.tensor_info(name, path)?;
        if info.ggml_type != expected_type || info.dims.len() != 2 {
            return Err(HybridError::UnsupportedFormat(format!(
                "expected rank-2 tensor '{name}' of type {}, got {:?} type {}",
                engram_parser::ggml_type_label(expected_type),
                info.dims,
                info.ggml_type
            )));
        }
        let bytes = self.packed_bytes(info, 0, info.dims[1], path, name)?;
        decode_packed(info.ggml_type, bytes, &info.dims)
    }
}

fn tensor_block_sort_key(name: &str) -> (usize, &str) {
    let block = name
        .strip_prefix("blk.")
        .and_then(|rest| rest.split_once('.'))
        .and_then(|(idx, _)| idx.parse::<usize>().ok())
        .unwrap_or(usize::MAX);
    (block, name)
}
