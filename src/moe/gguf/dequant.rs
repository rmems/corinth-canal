// SPDX-License-Identifier: Apache-2.0 OR MIT
//! Convert engram-parser decode failures to Corinth's public error type.

use crate::error::{HybridError, Result};
use engram_parser::DType;

pub(in crate::moe) fn decode_packed(
    ggml_type: u32,
    bytes: &[u8],
    dims: &[usize],
) -> Result<Vec<f32>> {
    engram_parser::dequantize_packed(DType::from_ggml_type(ggml_type), bytes, dims)
        .map_err(|e| HybridError::UnsupportedFormat(e.to_string()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use engram_parser::{
        GGML_TYPE_IQ3_M_BLOCK, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K, GGML_TYPE_Q8_0,
        f16_bits_to_f32 as f16_to_f32, packed_row_size,
    };

    /// `f16` reference values, computed independently of this implementation.
    ///
    /// The subnormal rows are the regression guard: the previous `exp == 0`
    /// branch reused the shifted mantissa as an f32 bit pattern and returned
    /// ~1.1e-41 / ~1.2e-38 for the first and last subnormal instead of the
    /// true 5.96e-8 / 6.10e-5.
    #[test]
    fn f16_to_f32_matches_ieee754_reference() {
        let cases: &[(u16, f32)] = &[
            (0x0000, 0.0),
            (0x8000, -0.0),
            (0x0001, 5.960_464_5e-8),  // smallest positive subnormal
            (0x0002, 1.192_092_9e-7),  // subnormal
            (0x0200, 3.051_757_8e-5),  // mid subnormal
            (0x03FF, 6.097_555e-5),    // largest subnormal
            (0x8001, -5.960_464_5e-8), // signed subnormal
            (0x0400, 6.103_515_6e-5),  // smallest normal
            (0x3C00, 1.0),
            (0xBC00, -1.0),
            (0x4000, 2.0),
            (0x7BFF, 65504.0), // largest finite
        ];

        for &(bits, expected) in cases {
            let got = f16_to_f32(bits);
            assert_eq!(
                got.to_bits(),
                expected.to_bits(),
                "f16 0x{bits:04X}: expected {expected:e}, got {got:e}"
            );
        }
    }

    #[test]
    fn f16_to_f32_handles_infinities_and_nan() {
        assert_eq!(f16_to_f32(0x7C00), f32::INFINITY);
        assert_eq!(f16_to_f32(0xFC00), f32::NEG_INFINITY);
        assert!(f16_to_f32(0x7E00).is_nan());
    }

    /// Subnormals must stay strictly ordered and land in the correct decade.
    /// The old implementation compressed the entire range into ~1e-41..1e-38.
    #[test]
    fn f16_subnormals_are_monotonic_and_correctly_scaled() {
        let mut previous = 0.0_f32;
        for mantissa in 1..=0x03FFu16 {
            let value = f16_to_f32(mantissa);
            assert!(
                value > previous,
                "subnormal 0x{mantissa:04X} not increasing: {value:e} <= {previous:e}"
            );
            previous = value;
        }
        // Largest subnormal must be just below the smallest normal.
        assert!(previous < f16_to_f32(0x0400));
        assert!(previous > 6.0e-5, "subnormal range collapsed: {previous:e}");
    }

    #[test]
    fn dequantize_row_q8_0_rejects_short_rows() {
        // One block short of the 2 required for width 64.
        let row = vec![0u8; 34];
        let err = decode_packed(GGML_TYPE_Q8_0, &row, &[64]).unwrap_err();
        assert!(
            err.to_string().contains("packed length mismatch"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn dequantize_row_q5_k_rejects_short_rows() {
        let row = vec![0u8; 100];
        let err = decode_packed(GGML_TYPE_Q5_K, &row, &[256]).unwrap_err();
        assert!(
            err.to_string().contains("packed length mismatch"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn dequantize_row_q8_0_decodes_a_known_block() {
        // d = 1.0 (f16 0x3C00), quants 0..32 as i8.
        let mut row = vec![0u8; 34];
        row[0..2].copy_from_slice(&0x3C00u16.to_le_bytes());
        for (i, slot) in row[2..34].iter_mut().enumerate() {
            *slot = i as u8;
        }
        let out = decode_packed(GGML_TYPE_Q8_0, &row, &[32]).expect("decode");
        assert_eq!(out.len(), 32);
        for (i, value) in out.iter().enumerate() {
            assert_eq!(*value, i as f32, "index {i}");
        }
    }

    /// Golden fixtures decoded by gguf-py (llama.cpp's reference package), not by
    /// this crate, so a layout mistake in `dequant.rs` cannot also hide in the
    /// expected values. Regenerate with `tests/fixtures/dequant/generate_golden.py`.
    /// Uniform test payloads cannot catch ordering or field-offset
    /// bugs because every element decodes to the same value.
    fn golden_f32(bytes: &[u8]) -> Vec<f32> {
        let (words, remainder) = bytes.as_chunks::<4>();
        assert!(remainder.is_empty());
        words.iter().copied().map(f32::from_le_bytes).collect()
    }

    fn assert_bit_exact(label: &str, actual: &[f32], expected: &[f32]) {
        assert_eq!(actual.len(), expected.len(), "{label}: length mismatch");
        let mismatches: Vec<usize> = (0..expected.len())
            .filter(|&i| actual[i].to_bits() != expected[i].to_bits())
            .collect();
        assert!(
            mismatches.is_empty(),
            "{label}: {} of {} values differ from gguf-py; first at index {} (got {}, expected {})",
            mismatches.len(),
            expected.len(),
            mismatches[0],
            actual[mismatches[0]],
            expected[mismatches[0]],
        );
    }

    #[test]
    fn test_q6_k_dequant_matches_gguf_py_golden() {
        let blocks = include_bytes!("../../../tests/fixtures/dequant/q6_k.blocks.bin");
        let expected = golden_f32(include_bytes!(
            "../../../tests/fixtures/dequant/q6_k.expected.f32"
        ));
        let actual = decode_packed(GGML_TYPE_Q6_K, blocks, &[expected.len()])
            .expect("Q6_K golden row decodes");
        assert_bit_exact("Q6_K", &actual, &expected);
    }

    #[test]
    fn test_q5_k_dequant_matches_gguf_py_golden() {
        let blocks = include_bytes!("../../../tests/fixtures/dequant/q5_k.blocks.bin");
        let expected = golden_f32(include_bytes!(
            "../../../tests/fixtures/dequant/q5_k.expected.f32"
        ));
        let actual = decode_packed(GGML_TYPE_Q5_K, blocks, &[expected.len()])
            .expect("Q5_K golden row decodes");
        assert_bit_exact("Q5_K", &actual, &expected);
    }

    #[test]
    fn test_iq3_m_dequantization_synthetic() {
        // Build a minimal IQ3_M block for width=256
        // Block layout: d(2) + hmask(32) + qs(64) + scales(12) + scales_h(1) = 111 bytes
        let mut row = [0u8; 111];
        row[..2].copy_from_slice(&0x3c00u16.to_le_bytes()); // d = 1
        row[34..98].fill(0x55); // low two bits = 1, zero scales
        let dequantized = decode_packed(GGML_TYPE_IQ3_M_BLOCK, &row, &[256]).unwrap();
        assert_eq!(dequantized.len(), 256);
        // With d=1.0, scale=0, all values should be 0 regardless of q
        for &val in &dequantized {
            assert_eq!(val, 0.0, "expected 0.0 with zero scales, got {val}");
        }
    }

    #[test]
    fn test_tensor_row_size_iq3_m() {
        // IQ3_M block size: 111 bytes per 256 elements
        assert_eq!(packed_row_size(GGML_TYPE_IQ3_M_BLOCK, 256).unwrap(), 111);
        assert_eq!(packed_row_size(GGML_TYPE_IQ3_M_BLOCK, 512).unwrap(), 222);
        // Width must be divisible by 256
        assert!(packed_row_size(GGML_TYPE_IQ3_M_BLOCK, 255).is_err());
    }

    #[test]
    fn test_dequantize_row_iq3_m_error_paths() {
        // Test width not divisible by 256
        let result = decode_packed(GGML_TYPE_IQ3_M_BLOCK, &[0u8; 111], &[255]);
        assert!(result.is_err());

        // Test row length mismatch
        let result = decode_packed(GGML_TYPE_IQ3_M_BLOCK, &[0u8; 110], &[256]);
        assert!(result.is_err());
    }
}
