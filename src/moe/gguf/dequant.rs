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
    use engram_parser::{GGML_TYPE_Q5_K, GGML_TYPE_Q8_0, f16_bits_to_f32 as f16_to_f32};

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
}
