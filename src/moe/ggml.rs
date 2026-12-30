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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_ggml_type_label_covers_all_constants() {
        // Exercise every named constant through ggml_type_label
        let cases = [
            (GGML_TYPE_Q4_0_4_4, "Q4_0_4_4"),
            (GGML_TYPE_F32, "F32"),
            (GGML_TYPE_F16, "F16"),
            (GGML_TYPE_Q8_0, "Q8_0"),
            (GGML_TYPE_Q5_K, "Q5_K"),
            (GGML_TYPE_Q6_K, "Q6_K"),
            (GGML_TYPE_IQ3_S, "IQ3_S"),
            (GGML_TYPE_IQ3_M_BLOCK, "IQ3_M_BLOCK"),
        ];
        for (ty, expected) in cases {
            assert_eq!(ggml_type_label(ty), expected, "ggml_type={ty}");
        }
    }

    #[test]
    fn ggml_wire_labels_match_the_diagnostic_contract() {
        let all_cases = [
            (0u32, "F32"),
            (1, "F16"),
            (2, "Q4_0"),
            (3, "Q4_1"),
            (6, "Q5_0"),
            (7, "Q5_1"),
            (8, "Q8_0"),
            (9, "Q8_1"),
            (10, "Q2_K"),
            (11, "Q3_K"),
            (12, "Q4_K"),
            (13, "Q5_K"),
            (14, "Q6_K"),
            (15, "Q8_K"),
            (16, "IQ2_XXS"),
            (17, "IQ2_XS"),
            (18, "IQ3_XXS"),
            (19, "IQ1_S"),
            (20, "IQ4_NL"),
            (21, "IQ3_S"),
            (22, "IQ2_S"),
            (23, "IQ4_XS"),
            (24, "I8"),
            (25, "I16"),
            (26, "I32"),
            (27, "I64"),
            (28, "F64"),
            (29, "IQ1_M"),
            (30, "BF16"),
            (31, "Q4_0_4_4"),
        ];
        for (ty, expected) in all_cases {
            assert_eq!(ggml_type_label(ty), expected, "ggml_type={ty}");
        }
        assert_eq!(ggml_type_label(9999), "unknown");
    }

    #[test]
    fn test_synapse_dequant_path_supported_comprehensive() {
        for ty in [
            GGML_TYPE_F16,
            GGML_TYPE_Q8_0,
            GGML_TYPE_Q5_K,
            GGML_TYPE_Q6_K,
            GGML_TYPE_IQ3_M_BLOCK,
        ] {
            assert!(synapse_dequant_path_supported(ty), "ggml_type={ty}");
        }
        // Wire type 31 is Q4_0_4_4. IQ3_M_BLOCK is an internal identifier.
        for ty in [
            GGML_TYPE_F32,
            GGML_TYPE_IQ3_S,
            GGML_TYPE_Q4_0_4_4,
            0,
            2,
            12,
            15,
            20,
            21,
            31,
            9999,
        ] {
            assert!(!synapse_dequant_path_supported(ty), "ggml_type={ty}");
        }
    }
}
