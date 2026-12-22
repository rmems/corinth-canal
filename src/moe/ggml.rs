// SPDX-License-Identifier: Apache-2.0 OR MIT
//! GGUF format policy for Corinth's GPU synapse loader.
#[cfg(test)]
pub(super) use engram_parser::GGML_TYPE_Q4_0_4_4;
pub use engram_parser::ggml_type_label;
pub(super) use engram_parser::{
    GGML_TYPE_F16, GGML_TYPE_F32, GGML_TYPE_IQ3_M_BLOCK, GGML_TYPE_IQ3_S, GGML_TYPE_Q5_K,
    GGML_TYPE_Q6_K, GGML_TYPE_Q8_0,
};

pub(super) const GGUF_MAGIC: [u8; 4] = *b"GGUF";
pub(super) const GGUF_VERSION: u32 = 3;

/// Wire type 31 is Q4_0_4_4. Only the internal IQ3_M block id has a decoder.
pub fn synapse_dequant_path_supported(ggml_type: u32) -> bool {
    matches!(
        ggml_type,
        GGML_TYPE_F16 | GGML_TYPE_Q8_0 | GGML_TYPE_Q5_K | GGML_TYPE_Q6_K | GGML_TYPE_IQ3_M_BLOCK
    )
}
