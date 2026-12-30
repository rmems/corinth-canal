// SPDX-License-Identifier: Apache-2.0 OR MIT
//! Checkpoint identification and model-family aliases.

use std::path::Path;

use serde::{Deserialize, Serialize};

/// Supported GGUF model families for the router bridge.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum ModelFamily {
    #[default]
    Olmoe,
    Qwen3Moe,
    Gemma4,
    DeepSeek2,
    LlamaMoe,
    Moonlight16BA3B,
    Granite31A800M,
    Nemotron,
    #[serde(alias = "Nemotron3Nano4B")]
    NemotronLegacy,
    Lfm2Moe,
    SlimMoe,
    Zaya,
    Glm4,
    GptOss,
    Step,
    MiniMax,
    Cohere,
    Grin,
    Skyworks,
    Trinity,
    Grok,
}

impl ModelFamily {
    pub fn slug(self) -> &'static str {
        match self {
            Self::Olmoe => "olmoe",
            Self::Qwen3Moe => "qwen3_moe",
            Self::Gemma4 => "gemma4",
            Self::DeepSeek2 => "deepseek2",
            Self::LlamaMoe => "llama_moe",
            Self::Moonlight16BA3B => "moonlight_16b_a3b",
            Self::Granite31A800M => "granite_3_1_a800m",
            Self::Nemotron => "nemotron",
            Self::NemotronLegacy => "nemotron",
            Self::Lfm2Moe => "lfm2_moe",
            Self::SlimMoe => "slim_moe",
            Self::Zaya => "zaya",
            Self::Glm4 => "glm4",
            Self::GptOss => "gpt_oss",
            Self::Step => "step",
            Self::MiniMax => "minimax",
            Self::Cohere => "cohere",
            Self::Grin => "grin",
            Self::Skyworks => "skyworks",
            Self::Trinity => "trinity",
            Self::Grok => "grok",
        }
    }

    /// Canonical spelling table for human-authored `ModelFamily` values.
    ///
    /// This is the single source of truth for both the `MODEL_FAMILY`
    /// environment variable and lineup-config `family` entries, which
    /// previously had separate hand-rolled tables that drifted apart. Input
    /// is trimmed and matched case-insensitively.
    ///
    /// Returns `None` for unrecognised values so callers can treat that as a
    /// soft validation error (leave family for probe inference, or keep the
    /// configured default) rather than aborting a sweep.
    ///
    /// **`NemotronLegacy`:** not selected by any human alias. Operator and
    /// lineup strings `nemotron` / `nemotron_3_nano_4b` / `nemotron3nano4b`
    /// resolve to [`Self::Nemotron`]. `NemotronLegacy` remains a serde-only
    /// variant for historical checkpoint metadata (`Nemotron3Nano4B` alias)
    /// and still reports slug `"nemotron"` via [`Self::slug`].
    pub fn from_alias(value: &str) -> Option<Self> {
        match value.trim().to_ascii_lowercase().as_str() {
            "olmoe" => Some(Self::Olmoe),
            "qwen3moe" | "qwen3_moe" | "qwen" => Some(Self::Qwen3Moe),
            "gemma4" | "gemma_4" | "gemma" => Some(Self::Gemma4),
            "deepseek2" | "deepseek_v2" | "deepseek" => Some(Self::DeepSeek2),
            "llama" | "llama_moe" | "llama3_moe" => Some(Self::LlamaMoe),
            "moonlight" | "moonlight_moe" | "moonlight_16b_a3b" => Some(Self::Moonlight16BA3B),
            "granite" | "granite_3_1" | "granite_3_1_a800m" | "granite31a800m" => {
                Some(Self::Granite31A800M)
            }
            "nemotron" | "nemotron_3_nano_4b" | "nemotron3nano4b" => Some(Self::Nemotron),
            "lfm2" | "lfm2_moe" | "lfm2moe" => Some(Self::Lfm2Moe),
            "slim_moe" | "slimmoe" | "phi_moe" | "phimoe" => Some(Self::SlimMoe),
            "zaya" | "zaya1" | "zaya1_8b" => Some(Self::Zaya),
            "glm4" | "glm_4" | "glm4moe" | "glm" => Some(Self::Glm4),
            "gpt_oss" | "gptoss" => Some(Self::GptOss),
            "step" | "step3" | "step_3_5" => Some(Self::Step),
            "minimax" | "minimax_m2" => Some(Self::MiniMax),
            "cohere" | "command_a" => Some(Self::Cohere),
            "grin" | "grin_moe" => Some(Self::Grin),
            "skyworks" | "skywork" => Some(Self::Skyworks),
            "trinity" | "trinity_nano" => Some(Self::Trinity),
            "grok" | "grok_1" | "grok_2" => Some(Self::Grok),
            _ => None,
        }
    }
}

/// Supported checkpoint formats for model loading.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum CheckpointFormat {
    #[default]
    Gguf,
    Safetensors,
}

impl CheckpointFormat {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Gguf => "gguf",
            Self::Safetensors => "safetensors",
        }
    }
}

/// Infer [`CheckpointFormat`] from a checkpoint path without touching the
/// filesystem.
///
/// This is the CPU-reachable counterpart of the GGUF vs Safetensors branch
/// in `Router::probe_and_map`. That branch uses `Path::is_dir()`, which a
/// unit test cannot exercise without a real checkpoint on disk. The
/// heuristics here match how the two lineups actually name checkpoints:
///
/// * `.gguf` (any case) → [`CheckpointFormat::Gguf`]. GGUF lineups always
///   point at a single file.
/// * `.safetensors`, `*.safetensors.index.json`, a HF shard such as
///   `model-00001-of-00003.safetensors`, or a path with no GGUF extension
///   (HF model directories) → [`CheckpointFormat::Safetensors`].
/// * Empty / whitespace-only → [`CheckpointFormat::Gguf`], matching
///   [`ModelConfig::default`](super::ModelConfig::default) used by the synthetic stub path.
///
/// Trailing separators are stripped so a directory path still classifies
/// the same way with or without a final `/`.
pub fn checkpoint_format_for_path(path: &str) -> CheckpointFormat {
    let trimmed = path.trim().trim_end_matches(['/', '\\']);
    if trimmed.is_empty() {
        return CheckpointFormat::Gguf;
    }
    let file_name = Path::new(trimmed)
        .file_name()
        .and_then(|name| name.to_str())
        .or_else(|| trimmed.rsplit(['/', '\\']).find(|part| !part.is_empty()))
        .unwrap_or(trimmed);
    if Path::new(file_name)
        .extension()
        .is_some_and(|ext| ext.eq_ignore_ascii_case("gguf"))
    {
        CheckpointFormat::Gguf
    } else {
        CheckpointFormat::Safetensors
    }
}

#[cfg(test)]
mod tests {
    use super::{CheckpointFormat, ModelFamily, checkpoint_format_for_path};

    #[test]
    fn checkpoint_format_for_path_gguf_files_stay_gguf() {
        for path in [
            "model.gguf",
            "MODEL.GGUF",
            "dir/foo.Gguf",
            "/abs/path/OLMoE-1B-7B-0125-Instruct-F16.gguf",
            r"C:\models\ZAYA1-8B-Q8_0.gguf",
            "Kimi-VL-A3B-Instruct-Q6_K.gguf/",
        ] {
            assert_eq!(
                checkpoint_format_for_path(path),
                CheckpointFormat::Gguf,
                "expected Gguf for {path:?}"
            );
            assert_eq!(
                checkpoint_format_for_path(path).as_str(),
                "gguf",
                "manifest stamp for {path:?}"
            );
        }
        // Synthetic / unset path keeps ModelConfig::default's GGUF stamp.
        assert_eq!(checkpoint_format_for_path(""), CheckpointFormat::Gguf);
        assert_eq!(checkpoint_format_for_path("   "), CheckpointFormat::Gguf);
    }

    /// Safetensors lineups point at a single file, a shard, an HF index, or
    /// a model directory. All of those must stamp `safetensors`, not inherit
    /// `ModelConfig::default`'s GGUF (GH#196 / RM-1208).
    #[test]
    fn checkpoint_format_for_path_safetensors_lineup_shapes() {
        for path in [
            ".models/safetensors/nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16/model.safetensors",
            "model-00001-of-00003.safetensors",
            "model.safetensors.index.json",
            "MODEL.SAFETENSORS",
            ".models/safetensors/lfm2-8b-a1b",
            "/absolute/path/to/.models/safetensors/allenai/OLMoE-1B-7B-0125-Instruct",
            "ibm-granite/granite-3.1-3b-a800m-base/",
            r"D:\models\trinity-nano-base",
        ] {
            assert_eq!(
                checkpoint_format_for_path(path),
                CheckpointFormat::Safetensors,
                "expected Safetensors for {path:?}"
            );
            assert_eq!(
                checkpoint_format_for_path(path).as_str(),
                "safetensors",
                "manifest stamp for {path:?}"
            );
        }
    }

    #[test]
    fn model_family_slug_covers_new_variants() {
        assert_eq!(ModelFamily::Zaya.slug(), "zaya");
        assert_eq!(ModelFamily::Glm4.slug(), "glm4");
        assert_eq!(ModelFamily::Moonlight16BA3B.slug(), "moonlight_16b_a3b");
        assert_eq!(ModelFamily::Granite31A800M.slug(), "granite_3_1_a800m");
        assert_eq!(ModelFamily::Nemotron.slug(), "nemotron");
        assert_eq!(ModelFamily::NemotronLegacy.slug(), "nemotron");
        assert_eq!(ModelFamily::Lfm2Moe.slug(), "lfm2_moe");
        assert_eq!(ModelFamily::SlimMoe.slug(), "slim_moe");
        assert_eq!(ModelFamily::GptOss.slug(), "gpt_oss");
        assert_eq!(ModelFamily::Step.slug(), "step");
        assert_eq!(ModelFamily::MiniMax.slug(), "minimax");
        assert_eq!(ModelFamily::Cohere.slug(), "cohere");
        assert_eq!(ModelFamily::Grin.slug(), "grin");
        assert_eq!(ModelFamily::Skyworks.slug(), "skyworks");
        assert_eq!(ModelFamily::Trinity.slug(), "trinity");
        assert_eq!(ModelFamily::Grok.slug(), "grok");
    }

    #[test]
    fn nemotron3_nano_4b_deserializes_to_legacy() {
        let family: ModelFamily = serde_json::from_str("\"Nemotron3Nano4B\"")
            .expect("Nemotron3Nano4B should deserialize via alias");
        assert_eq!(family, ModelFamily::NemotronLegacy);
        assert_eq!(family.slug(), "nemotron");
    }

    /// Contract for both the `MODEL_FAMILY` env var and lineup-config
    /// `family` entries. Tables lived in both `examples/support/mod.rs` and
    /// `lineup.rs` and could drift independently.
    #[test]
    fn model_family_from_alias_accepts_every_documented_spelling() {
        let cases: &[(&ModelFamily, &[&str])] = &[
            (&ModelFamily::Olmoe, &["olmoe", "OLMOE", " olmoe "]),
            (
                &ModelFamily::Qwen3Moe,
                &["qwen3moe", "qwen3_moe", "qwen", " QWEN "],
            ),
            (
                &ModelFamily::Gemma4,
                &["gemma4", "gemma_4", "gemma", " Gemma4 "],
            ),
            (
                &ModelFamily::DeepSeek2,
                &["deepseek2", "deepseek_v2", "deepseek", " DEEPSEEK "],
            ),
            (
                &ModelFamily::LlamaMoe,
                &["llama", "llama_moe", "llama3_moe", " LLAMA "],
            ),
            (
                &ModelFamily::Moonlight16BA3B,
                &[
                    "moonlight",
                    "moonlight_moe",
                    "moonlight_16b_a3b",
                    "MOONLIGHT",
                ],
            ),
            (
                &ModelFamily::Granite31A800M,
                &[
                    "granite",
                    "granite_3_1",
                    "granite_3_1_a800m",
                    "granite31a800m",
                    " GRANITE ",
                ],
            ),
            (
                &ModelFamily::Nemotron,
                &[
                    "nemotron",
                    "nemotron_3_nano_4b",
                    "nemotron3nano4b",
                    " NEMOTRON ",
                ],
            ),
            (
                &ModelFamily::Lfm2Moe,
                &["lfm2", "lfm2_moe", "lfm2moe", " LFM2 "],
            ),
            (
                &ModelFamily::SlimMoe,
                &["slim_moe", "slimmoe", "phi_moe", "phimoe", " SLIMMOE "],
            ),
            (&ModelFamily::Zaya, &["zaya", "zaya1", "zaya1_8b", " ZAYA "]),
            (
                &ModelFamily::Glm4,
                &["glm4", "glm_4", "glm4moe", "glm", " GLM "],
            ),
            (&ModelFamily::GptOss, &["gpt_oss", "gptoss", " GPTOSS "]),
            (&ModelFamily::Step, &["step", "step3", "step_3_5", " STEP "]),
            (
                &ModelFamily::MiniMax,
                &["minimax", "minimax_m2", " MINIMAX "],
            ),
            (&ModelFamily::Cohere, &["cohere", "command_a", " COHERE "]),
            (&ModelFamily::Grin, &["grin", "grin_moe", " GRIN "]),
            (
                &ModelFamily::Skyworks,
                &["skyworks", "skywork", " SKYWORK "],
            ),
            (
                &ModelFamily::Trinity,
                &["trinity", "trinity_nano", " TRINITY "],
            ),
            (&ModelFamily::Grok, &["grok", "grok_1", "grok_2", " GROK "]),
        ];
        for &(family, aliases) in cases {
            for value in aliases {
                assert_eq!(
                    ModelFamily::from_alias(value),
                    Some(*family),
                    "expected {family:?} for {value:?}"
                );
            }
        }
        // NemotronLegacy is serde-only; no human alias selects it.
        assert_eq!(
            ModelFamily::from_alias("nemotron"),
            Some(ModelFamily::Nemotron),
            "nemotron must not resolve to NemotronLegacy"
        );
    }

    #[test]
    fn model_family_from_alias_rejects_unknown_values() {
        for value in [
            "",
            "unknown_family",
            "moe",
            "olmo",
            "nemotron_legacy",
            "nemotronlegacy",
        ] {
            assert_eq!(
                ModelFamily::from_alias(value),
                None,
                "expected None for {value:?}"
            );
        }
    }

    /// Every human-selectable variant must round-trip through its slug, so a
    /// new variant cannot ship without a `from_alias` arm.
    #[test]
    fn model_family_slug_round_trips_through_from_alias() {
        for family in [
            ModelFamily::Olmoe,
            ModelFamily::Qwen3Moe,
            ModelFamily::Gemma4,
            ModelFamily::DeepSeek2,
            ModelFamily::LlamaMoe,
            ModelFamily::Moonlight16BA3B,
            ModelFamily::Granite31A800M,
            ModelFamily::Nemotron,
            // NemotronLegacy intentionally omitted: serde-only, slug collides.
            ModelFamily::Lfm2Moe,
            ModelFamily::SlimMoe,
            ModelFamily::Zaya,
            ModelFamily::Glm4,
            ModelFamily::GptOss,
            ModelFamily::Step,
            ModelFamily::MiniMax,
            ModelFamily::Cohere,
            ModelFamily::Grin,
            ModelFamily::Skyworks,
            ModelFamily::Trinity,
            ModelFamily::Grok,
        ] {
            assert_eq!(
                ModelFamily::from_alias(family.slug()),
                Some(family),
                "slug {:?} must round-trip for {family:?}",
                family.slug()
            );
        }
    }
}
