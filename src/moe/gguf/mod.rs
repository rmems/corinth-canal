// SPDX-License-Identifier: Apache-2.0 OR MIT
//! Corinth owns GGUF directory compatibility and CUDA registration.
//! engram-parser owns the packed layouts and decode kernels.

mod cuda_register;
mod dequant;
mod map;
mod metadata;

#[cfg(test)]
pub(super) use dequant::decode_packed;
pub(super) use map::{MappedGgufCheckpoint, probe_and_map_checkpoint};
pub(super) use metadata::{GgufMetadata, GgufTensorInfo};
