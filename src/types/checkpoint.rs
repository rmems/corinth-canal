// SPDX-License-Identifier: Apache-2.0 OR MIT
//! Checkpoint identification and model-family aliases.

use std::path::Path;

use serde::{Deserialize, Serialize};

// An alias list makes the slug selectable from config, even when the list is
// empty. A serde-only variant omits the list and still has a slug.
macro_rules! model_families {
    ($(
        $(#[$attr:meta])*
        $variant:ident => $slug:literal $([$($alias:literal),*])?
    ),+ $(,)?) => {
        /// Supported GGUF model families for the router bridge.
        #[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
        pub enum ModelFamily {
            $(
                $(#[$attr])*
                $variant,
            )+
        }

        impl ModelFamily {
            pub fn slug(self) -> &'static str {
                match self {
                    $(Self::$variant => $slug,)+
                }
            }

            /// Parse a human-authored model family from `MODEL_FAMILY` or a
            /// lineup's `family` entry. Input is trimmed and matched
            /// case-insensitively using ASCII casing.
            ///
            /// Returns `None` for unknown spellings so callers can keep their
            /// default or infer the family from the checkpoint.
            ///
            /// The `"nemotron"` slug and its aliases select
            /// [`Self::Nemotron`]. [`Self::NemotronLegacy`] shares the slug
            /// for historical checkpoint metadata and is available through
            /// serde, which also accepts `"Nemotron3Nano4B"`.
            pub fn from_alias(value: &str) -> Option<Self> {
                match value.trim().to_ascii_lowercase().as_str() {
                    $($($slug $(| $alias)* => Some(Self::$variant),)?)+
                    _ => None,
                }
            }
        }
    };
}

model_families! {
    #[default]
    Olmoe => "olmoe" [],
    Qwen3Moe => "qwen3_moe" ["qwen3moe", "qwen"],
    Gemma4 => "gemma4" ["gemma_4", "gemma"],
    DeepSeek2 => "deepseek2" ["deepseek_v2", "deepseek"],
    LlamaMoe => "llama_moe" ["llama", "llama3_moe"],
    Moonlight16BA3B => "moonlight_16b_a3b" ["moonlight", "moonlight_moe"],
    Granite31A800M => "granite_3_1_a800m" ["granite", "granite_3_1", "granite31a800m"],
    Nemotron => "nemotron" ["nemotron_3_nano_4b", "nemotron3nano4b"],
    #[serde(alias = "Nemotron3Nano4B")]
    NemotronLegacy => "nemotron",
    Lfm2Moe => "lfm2_moe" ["lfm2", "lfm2moe"],
    SlimMoe => "slim_moe" ["slimmoe", "phi_moe", "phimoe"],
    Zaya => "zaya" ["zaya1", "zaya1_8b"],
    Glm4 => "glm4" ["glm_4", "glm4moe", "glm"],
    GptOss => "gpt_oss" ["gptoss"],
    Step => "step" ["step3", "step_3_5"],
    MiniMax => "minimax" ["minimax_m2"],
    Cohere => "cohere" ["command_a"],
    Grin => "grin" ["grin_moe"],
    Skyworks => "skyworks" ["skywork"],
    Trinity => "trinity" ["trinity_nano"],
    Grok => "grok" ["grok_1", "grok_2"],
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
    use ModelFamily::*;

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

    // Keep the expected wire spellings independent of the production catalog.
    const FAMILY_SPELLINGS: &[(ModelFamily, &str, &[&str])] = &[
        (Olmoe, "olmoe", &[]),
        (Qwen3Moe, "qwen3_moe", &["qwen3moe", "qwen"]),
        (Gemma4, "gemma4", &["gemma_4", "gemma"]),
        (DeepSeek2, "deepseek2", &["deepseek_v2", "deepseek"]),
        (LlamaMoe, "llama_moe", &["llama", "llama3_moe"]),
        (
            Moonlight16BA3B,
            "moonlight_16b_a3b",
            &["moonlight", "moonlight_moe"],
        ),
        (
            Granite31A800M,
            "granite_3_1_a800m",
            &["granite", "granite_3_1", "granite31a800m"],
        ),
        (
            Nemotron,
            "nemotron",
            &["nemotron_3_nano_4b", "nemotron3nano4b"],
        ),
        (Lfm2Moe, "lfm2_moe", &["lfm2", "lfm2moe"]),
        (SlimMoe, "slim_moe", &["slimmoe", "phi_moe", "phimoe"]),
        (Zaya, "zaya", &["zaya1", "zaya1_8b"]),
        (Glm4, "glm4", &["glm_4", "glm4moe", "glm"]),
        (GptOss, "gpt_oss", &["gptoss"]),
        (Step, "step", &["step3", "step_3_5"]),
        (MiniMax, "minimax", &["minimax_m2"]),
        (Cohere, "cohere", &["command_a"]),
        (Grin, "grin", &["grin_moe"]),
        (Skyworks, "skyworks", &["skywork"]),
        (Trinity, "trinity", &["trinity_nano"]),
        (Grok, "grok", &["grok_1", "grok_2"]),
    ];

    #[test]
    fn model_family_slugs_are_stable() {
        for &(family, slug, _) in FAMILY_SPELLINGS {
            assert_eq!(family.slug(), slug, "slug for {family:?}");
        }
        assert_eq!(NemotronLegacy.slug(), "nemotron");
    }

    #[test]
    fn nemotron3_nano_4b_deserializes_to_legacy() {
        let family: ModelFamily = serde_json::from_str("\"Nemotron3Nano4B\"")
            .expect("Nemotron3Nano4B should deserialize via alias");
        assert_eq!(family, NemotronLegacy);
        assert_eq!(family.slug(), "nemotron");
    }

    #[test]
    fn model_family_from_alias_accepts_every_documented_spelling() {
        for &(family, slug, aliases) in FAMILY_SPELLINGS {
            for value in std::iter::once(slug).chain(aliases.iter().copied()) {
                assert_eq!(ModelFamily::from_alias(value), Some(family), "{value:?}");
                let with_padding = format!(" {} ", value.to_ascii_uppercase());
                assert_eq!(
                    ModelFamily::from_alias(&with_padding),
                    Some(family),
                    "{with_padding:?}"
                );
            }
        }
        assert_eq!(ModelFamily::from_alias(" Gemma4 "), Some(Gemma4));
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
}
