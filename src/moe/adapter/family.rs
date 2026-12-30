// SPDX-License-Identifier: Apache-2.0 OR MIT
//! Shared family inference for GGUF and Safetensors architecture names.

use crate::error::{HybridError, Result};
use crate::types::ModelFamily;
use std::path::Path;

fn check_family_compatibility(expected: ModelFamily, inferred: ModelFamily) -> bool {
    expected == inferred
        || matches!(
            (expected, inferred),
            (ModelFamily::Moonlight16BA3B, ModelFamily::DeepSeek2)
                | (ModelFamily::DeepSeek2, ModelFamily::Moonlight16BA3B)
        )
}

/// Discriminator for architecture-string tables (GGUF vs Safetensors/HF names).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ArchFormat {
    Gguf,
    Safetensors,
}

impl ArchFormat {
    fn label(self) -> &'static str {
        match self {
            Self::Gguf => "GGUF",
            Self::Safetensors => "Safetensors",
        }
    }
}

/// Per-family architecture aliases for GGUF `general.architecture` and
/// Safetensors/HF `architectures[]` class names.
///
/// Adding a family (or an alias) is a single table row — no second match arm.
/// Empty `safetensors` means that family is GGUF-only for inference today
/// (override + Moonlight/DeepSeek2 compatibility still apply separately).
struct FamilyArchNames {
    family: ModelFamily,
    gguf: &'static [&'static str],
    safetensors: &'static [&'static str],
}

/// Single source of truth for architecture → [`ModelFamily`] maps.
///
/// Order is not significant for lookup; keep rows aligned with
/// [`ModelFamily`] variant order for reviewability. `NemotronLegacy` is a
/// serde alias of Nemotron and is not listed (same arch strings as Nemotron).
const FAMILY_ARCHES: &[FamilyArchNames] = &[
    FamilyArchNames {
        family: ModelFamily::Olmoe,
        gguf: &["olmoe"],
        // allenai/Emo_1b14b_1T (emo_1b14b_cloud) ships EmoForCausalLM.
        safetensors: &["OlmoeForCausalLM", "EmoForCausalLM"],
    },
    FamilyArchNames {
        family: ModelFamily::Qwen3Moe,
        gguf: &["qwen3moe"],
        // Qwen3.6-35B-A3B multimodal MoE ships Qwen3_5MoeForConditionalGeneration.
        safetensors: &["Qwen3MoeForCausalLM", "Qwen3_5MoeForConditionalGeneration"],
    },
    FamilyArchNames {
        family: ModelFamily::Gemma4,
        gguf: &["gemma4"],
        // Shipped google/gemma-4-* packages use ConditionalGeneration + text_config.
        safetensors: &["Gemma4ForCausalLM", "Gemma4ForConditionalGeneration"],
    },
    FamilyArchNames {
        family: ModelFamily::DeepSeek2,
        gguf: &["deepseek2"],
        // DeepseekV4ForCausalLM left unmapped: V4 has num_hash_layers / hash_moe
        // bootstrap gates; probing layers.0/1 as top-k MoE silently misroutes.
        // Re-add only with hash-aware layer selection (not on this PR).
        safetensors: &["DeepseekV2ForCausalLM"],
    },
    FamilyArchNames {
        family: ModelFamily::LlamaMoe,
        gguf: &["llama"],
        // Llama 4 Scout / multimodal MoE packs use Llama4ForConditionalGeneration.
        safetensors: &["LlamaMoeForCausalLM", "Llama4ForConditionalGeneration"],
    },
    FamilyArchNames {
        family: ModelFamily::Moonlight16BA3B,
        // Moonlight-16B-A3B and Kimi-VL-A3B (Moonshot language decoder).
        // llama.cpp GGUF packages set general.architecture = deepseek2 — there
        // is no moonlight GGUF arch — so these aliases rarely match the KV.
        // infer_family also matches them against the GGUF filename.
        gguf: &["moonlight", "kimi", "kimi_vl_a3b", "kimi_vl_a3b_q6_k"],
        // DeepseekV3 is the HF architecture tag used by Moonlight-16B-A3B ST packs.
        safetensors: &["MoonlightForCausalLM", "DeepseekV3ForCausalLM"],
    },
    FamilyArchNames {
        family: ModelFamily::Granite31A800M,
        gguf: &["granite", "granitemoe"],
        // Dense GraniteForCausalLM intentionally omitted (MoE A800M only).
        safetensors: &["GraniteMoeForCausalLM"],
    },
    FamilyArchNames {
        family: ModelFamily::Nemotron,
        gguf: &["nemotronh"],
        safetensors: &["NemotronHForCausalLM"],
    },
    FamilyArchNames {
        family: ModelFamily::Lfm2Moe,
        gguf: &["lfm2", "lfm2moe"],
        safetensors: &["Lfm2MoeForCausalLM"],
    },
    FamilyArchNames {
        family: ModelFamily::SlimMoe,
        gguf: &["phimoe", "slimmoe"],
        safetensors: &["PhiMoEForCausalLM"],
    },
    FamilyArchNames {
        family: ModelFamily::Zaya,
        gguf: &["zaya"],
        // ST left unsupported: official ZAYA1 uses an MLP router, not
        // model.layers.0.mlp.gate.weight (Codex P2). GGUF path remains.
        safetensors: &[],
    },
    FamilyArchNames {
        family: ModelFamily::Glm4,
        gguf: &["glm4", "glm4moe"],
        // Dense Glm4ForCausalLM omitted (one-expert false positive). MoE-Lite
        // is the shipped tag for glm47_flash_cloud (zai-org/GLM-4.7-Flash).
        safetensors: &["Glm4MoeForCausalLM", "Glm4MoeLiteForCausalLM"],
    },
    FamilyArchNames {
        family: ModelFamily::GptOss,
        gguf: &["gptoss"],
        safetensors: &["GptOssForCausalLM"],
    },
    FamilyArchNames {
        family: ModelFamily::Step,
        gguf: &["step", "step3"],
        // Step-3.5-Flash ships Step3p5ForCausalLM.
        safetensors: &["Step3ForCausalLM", "Step3p5ForCausalLM"],
    },
    FamilyArchNames {
        family: ModelFamily::MiniMax,
        gguf: &["minimax"],
        safetensors: &["MiniMaxForCausalLM", "MiniMaxM2ForCausalLM"],
    },
    FamilyArchNames {
        family: ModelFamily::Cohere,
        gguf: &["cohere"],
        // Command A+ uses Cohere2Vision + text_config backbone.
        safetensors: &["CohereForCausalLM", "Cohere2VisionForConditionalGeneration"],
    },
    FamilyArchNames {
        family: ModelFamily::Grin,
        gguf: &["grin", "grinmoe"],
        // microsoft/GRIN-MoE reports "GRIN-MoE" as architectures[0].
        safetensors: &["GrinMoeForCausalLM", "GRIN-MoE"],
    },
    FamilyArchNames {
        family: ModelFamily::Skyworks,
        gguf: &["skyworks", "skyworkmoe"],
        // ST left unsupported: documented Skywork-MoE-Base-FP8 ships F8_*
        // routers, but extract_tensor_f32 has no F8 dequant arm yet (Codex P2).
        // GGUF path remains; re-add SkyworkForCausalLM once FP8 extraction lands.
        safetensors: &[],
    },
    FamilyArchNames {
        family: ModelFamily::Trinity,
        gguf: &["trinity"],
        // arcee-ai Trinity Nano is AFMoE (AfmoeForCausalLM).
        safetensors: &["TrinityForCausalLM", "AfmoeForCausalLM"],
    },
    FamilyArchNames {
        family: ModelFamily::Grok,
        gguf: &["grok"],
        // xai-org/grok-1 ships Grok1* class names, not GrokForCausalLM.
        // Grok2ForCausalLM (grok_2_fp8_cloud / TevunahAi/grok-2-FP8) left
        // unmapped until extract_tensor_f32 supports F8_* (same as Skywork).
        safetensors: &[
            "GrokForCausalLM",
            "Grok1ForCausalLM",
            "Grok1ModelForCausalLM",
        ],
    },
];

fn map_architecture(architecture: &str, format: ArchFormat) -> Option<ModelFamily> {
    FAMILY_ARCHES.iter().find_map(|entry| {
        let names = match format {
            ArchFormat::Gguf => entry.gguf,
            ArchFormat::Safetensors => entry.safetensors,
        };
        names.contains(&architecture).then_some(entry.family)
    })
}

/// Lowercased GGUF filename.
///
/// Stock llama.cpp writes `general.architecture = deepseek2` for both
/// DeepSeek-V2 and Moonlight/Kimi-VL, so the KV cannot tell them apart.
/// Only the filename is consulted: matching the parent would reclassify
/// `/home/kimi/DeepSeek-Coder.gguf` because `kimi` is a Moonlight alias.
fn gguf_path_family_hints(path: &str) -> String {
    Path::new(path)
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or(path)
        .to_ascii_lowercase()
}

fn moonlight_gguf_aliases() -> &'static [&'static str] {
    FAMILY_ARCHES
        .iter()
        .find(|entry| entry.family == ModelFamily::Moonlight16BA3B)
        .map(|entry| entry.gguf)
        .unwrap_or(&[])
}

/// When the GGUF KV is the shared `deepseek2` packaging tag, promote
/// Moonlight/Kimi-VL paths to [`ModelFamily::Moonlight16BA3B`].
fn disambiguate_deepseek2_gguf_family(inferred: ModelFamily, path: &str) -> ModelFamily {
    if inferred != ModelFamily::DeepSeek2 {
        return inferred;
    }
    let hints = gguf_path_family_hints(path);
    if moonlight_gguf_aliases()
        .iter()
        .any(|alias| hints.contains(*alias))
    {
        ModelFamily::Moonlight16BA3B
    } else {
        inferred
    }
}

/// Unified family inference for GGUF and Safetensors architecture strings.
///
/// Format-specific arch tables live in [`map_architecture`]; override
/// compatibility and error formatting are shared here.
fn infer_family_for_format(
    architecture: &str,
    family_override: Option<ModelFamily>,
    path: &str,
    format: ArchFormat,
) -> Result<ModelFamily> {
    let inferred = map_architecture(architecture, format).ok_or_else(|| {
        HybridError::UnsupportedFormat(format!(
            "unsupported {} architecture '{architecture}' in '{path}'",
            format.label()
        ))
    })?;
    let inferred = if format == ArchFormat::Gguf {
        disambiguate_deepseek2_gguf_family(inferred, path)
    } else {
        inferred
    };

    if let Some(expected) = family_override {
        if !check_family_compatibility(expected, inferred) {
            return Err(HybridError::InvalidConfig(format!(
                "model_family override {:?} does not match {} architecture '{architecture}'",
                expected,
                format.label()
            )));
        }
        Ok(expected)
    } else {
        Ok(inferred)
    }
}

/// GGUF entry point (kept for call sites and unit tests).
pub(super) fn infer_family(
    architecture: &str,
    family_override: Option<ModelFamily>,
    path: &str,
) -> Result<ModelFamily> {
    infer_family_for_format(architecture, family_override, path, ArchFormat::Gguf)
}

/// Safetensors entry point (kept for call sites and unit tests).
pub(super) fn infer_family_safetensors(
    architecture: &str,
    family_override: Option<ModelFamily>,
    path: &str,
) -> Result<ModelFamily> {
    infer_family_for_format(architecture, family_override, path, ArchFormat::Safetensors)
}

#[cfg(test)]
mod tests {
    use super::infer_family;
    use crate::types::ModelFamily;

    #[test]
    fn infer_family_supports_zaya_and_glm4_architectures() {
        assert_eq!(
            infer_family("zaya", None, "test.gguf").unwrap(),
            ModelFamily::Zaya
        );
        assert_eq!(
            infer_family("glm4", None, "test.gguf").unwrap(),
            ModelFamily::Glm4
        );
        assert_eq!(
            infer_family("glm4moe", None, "test.gguf").unwrap(),
            ModelFamily::Glm4
        );
    }

    #[test]
    fn infer_family_supports_granite_architecture() {
        assert_eq!(
            infer_family("granite", None, "test.gguf").unwrap(),
            ModelFamily::Granite31A800M
        );
    }

    #[test]
    fn infer_family_supports_moonlight_architecture() {
        assert_eq!(
            infer_family("moonlight", None, "test.gguf").unwrap(),
            ModelFamily::Moonlight16BA3B
        );
    }

    #[test]
    fn infer_family_supports_granitemoe_architecture() {
        assert_eq!(
            infer_family("granitemoe", None, "test.gguf").unwrap(),
            ModelFamily::Granite31A800M
        );
    }

    #[test]
    fn infer_family_supports_nemotron_architecture() {
        assert_eq!(
            infer_family("nemotronh", None, "test.gguf").unwrap(),
            ModelFamily::Nemotron
        );
    }

    #[test]
    fn infer_family_supports_new_cloud_architectures() {
        assert_eq!(
            infer_family("gptoss", None, "test.gguf").unwrap(),
            ModelFamily::GptOss
        );
        assert_eq!(
            infer_family("step3", None, "test.gguf").unwrap(),
            ModelFamily::Step
        );
        assert_eq!(
            infer_family("grinmoe", None, "test.gguf").unwrap(),
            ModelFamily::Grin
        );
        assert_eq!(
            infer_family("skyworks", None, "test.gguf").unwrap(),
            ModelFamily::Skyworks
        );
        assert_eq!(
            infer_family("trinity", None, "test.gguf").unwrap(),
            ModelFamily::Trinity
        );
        assert_eq!(
            infer_family("grok", None, "test.gguf").unwrap(),
            ModelFamily::Grok
        );
    }

    #[test]
    fn infer_family_safetensors_moonlight_and_granite_moe_tags() {
        assert_eq!(
            super::infer_family_safetensors("DeepseekV3ForCausalLM", None, "test.safetensors")
                .unwrap(),
            ModelFamily::Moonlight16BA3B
        );
        assert_eq!(
            super::infer_family_safetensors("MoonlightForCausalLM", None, "test.safetensors")
                .unwrap(),
            ModelFamily::Moonlight16BA3B
        );
        assert_eq!(
            super::infer_family_safetensors("GraniteMoeForCausalLM", None, "test.safetensors")
                .unwrap(),
            ModelFamily::Granite31A800M
        );
        // Dense Granite is not the MoE A800M family.
        assert!(
            super::infer_family_safetensors("GraniteForCausalLM", None, "test.safetensors")
                .is_err()
        );
    }

    #[test]
    fn infer_family_safetensors_shipped_cloud_architecture_aliases() {
        use super::infer_family_safetensors as st;
        assert_eq!(
            st("Step3p5ForCausalLM", None, "t").unwrap(),
            ModelFamily::Step
        );
        assert_eq!(
            st("MiniMaxM2ForCausalLM", None, "t").unwrap(),
            ModelFamily::MiniMax
        );
        assert_eq!(st("GRIN-MoE", None, "t").unwrap(), ModelFamily::Grin);
        assert_eq!(
            st("AfmoeForCausalLM", None, "t").unwrap(),
            ModelFamily::Trinity
        );
        assert_eq!(
            st("Grok1ForCausalLM", None, "t").unwrap(),
            ModelFamily::Grok
        );
        assert_eq!(
            st("Glm4MoeLiteForCausalLM", None, "t").unwrap(),
            ModelFamily::Glm4
        );
        assert_eq!(
            st("Llama4ForConditionalGeneration", None, "t").unwrap(),
            ModelFamily::LlamaMoe
        );
        assert_eq!(
            st("Gemma4ForConditionalGeneration", None, "t").unwrap(),
            ModelFamily::Gemma4
        );
        assert_eq!(
            st("Cohere2VisionForConditionalGeneration", None, "t").unwrap(),
            ModelFamily::Cohere
        );
        assert_eq!(
            st("Qwen3_5MoeForConditionalGeneration", None, "t").unwrap(),
            ModelFamily::Qwen3Moe
        );
        assert_eq!(st("EmoForCausalLM", None, "t").unwrap(), ModelFamily::Olmoe);
        // V4 hash-MoE, Grok2-FP8, dense GLM4, Zaya, Skywork-FP8: fail closed.
        assert!(st("DeepseekV4ForCausalLM", None, "t").is_err());
        assert!(st("Grok2ForCausalLM", None, "t").is_err());
        assert!(st("Glm4ForCausalLM", None, "t").is_err());
        assert!(st("ZayaForCausalLM", None, "t").is_err());
        assert!(st("SkyworkForCausalLM", None, "t").is_err());
        assert!(st("SkyworkMoeForCausalLM", None, "t").is_err());
    }

    #[test]
    fn infer_family_disambiguates_kimi_and_moonlight_gguf_paths() {
        // llama.cpp packages both as general.architecture = deepseek2.
        assert_eq!(
            infer_family("deepseek2", None, "test.gguf").unwrap(),
            ModelFamily::DeepSeek2
        );
        assert_eq!(
            infer_family(
                "deepseek2",
                None,
                "DeepSeek-Coder-V2-Lite-Instruct-Q6_K_L.gguf"
            )
            .unwrap(),
            ModelFamily::DeepSeek2
        );
        assert_eq!(
            infer_family("deepseek2", None, "Kimi-VL-A3B-Instruct-Q6_K.gguf").unwrap(),
            ModelFamily::Moonlight16BA3B
        );
        assert_eq!(
            infer_family("deepseek2", None, "moonlight-16b-a3b-bnb-4bit-q4_k_m.gguf").unwrap(),
            ModelFamily::Moonlight16BA3B
        );
        // Parent-directory names are ignored so a username `kimi` cannot
        // reclassify DeepSeek-Coder, and a generic `model.gguf` in a Kimi
        // folder stays DeepSeek2 unless the operator overrides.
        assert_eq!(
            infer_family(
                "deepseek2",
                None,
                "models/Kimi-VL-A3B-Instruct-GGUF_Q6_K/model.gguf"
            )
            .unwrap(),
            ModelFamily::DeepSeek2
        );
        assert_eq!(
            infer_family("deepseek2", None, "/home/kimi/DeepSeek-Coder-V2.gguf").unwrap(),
            ModelFamily::DeepSeek2
        );
        // Compatibility still lets a DeepSeek2 override win; autodiscovery
        // must not supply that override or artifacts get mis-stamped.
        assert_eq!(
            infer_family(
                "deepseek2",
                Some(ModelFamily::DeepSeek2),
                "Kimi-VL-A3B-Instruct-Q6_K.gguf"
            )
            .unwrap(),
            ModelFamily::DeepSeek2
        );
    }

    #[test]
    fn test_family_compatibility_overrides() {
        // Test Moonlight/DeepSeek2 compatibility checks for GGUF path
        assert_eq!(
            infer_family("moonlight", Some(ModelFamily::DeepSeek2), "test.gguf").unwrap(),
            ModelFamily::DeepSeek2
        );
        assert_eq!(
            infer_family("deepseek2", Some(ModelFamily::Moonlight16BA3B), "test.gguf").unwrap(),
            ModelFamily::Moonlight16BA3B
        );

        // Verify that incompatible overrides still error
        assert!(infer_family("olmoe", Some(ModelFamily::DeepSeek2), "test.gguf").is_err());

        // Test Moonlight/DeepSeek2 compatibility checks for Safetensors path
        assert_eq!(
            super::infer_family_safetensors(
                "DeepseekV2ForCausalLM",
                Some(ModelFamily::Moonlight16BA3B),
                "test.safetensors"
            )
            .unwrap(),
            ModelFamily::Moonlight16BA3B
        );
        assert_eq!(
            super::infer_family_safetensors("DeepseekV2ForCausalLM", None, "test.safetensors")
                .unwrap(),
            ModelFamily::DeepSeek2
        );
        assert!(
            super::infer_family_safetensors(
                "OlmoeForCausalLM",
                Some(ModelFamily::DeepSeek2),
                "test.safetensors"
            )
            .is_err()
        );
    }
}
