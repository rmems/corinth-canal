// SPDX-License-Identifier: Apache-2.0 OR MIT
//! Telemetry input, configuration, and output for the hybrid pipeline.

use std::path::PathBuf;

use serde::{Deserialize, Serialize};

use super::checkpoint::{CheckpointFormat, ModelFamily};

/// Dimensionality of the dense embedding the projector hands to Router.
pub const EMBEDDING_DIM: usize = 2048;

/// Minimal local telemetry payload used to seed deterministic spike patterns.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct TelemetrySnapshot {
    pub gpu_temp_c: f32,
    pub gpu_power_w: f32,
    pub cpu_tctl_c: f32,
    pub cpu_package_power_w: f32,
    pub timestamp_ms: u64,
}

impl TelemetrySnapshot {
    pub fn thermal_stress(&self) -> f32 {
        ((self.gpu_temp_c - 60.0) / 30.0).clamp(0.0, 1.0)
    }
}

/// Top-level configuration for the hybrid quantization pipeline.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelConfig {
    pub checkpoint_path: String,
    /// Stamp written to `run_manifest.json`. Derived from
    /// [`checkpoint_format_for_path`](super::checkpoint_format_for_path) at config construction; the loader
    /// inspects the path independently and does not read this field.
    pub checkpoint_format: CheckpointFormat,
    pub model_family: Option<ModelFamily>,
    pub gpu_synapse_tensor_name: String,
    pub num_experts: usize,
    pub top_k_experts: usize,
    pub routing_mode: RoutingMode,
    pub snn_steps: usize,
    pub projection_mode: ProjectionMode,
    /// Destination path for the GPU routing telemetry CSV written by
    /// `Model::forward_gpu_temporal` (and `Model::forward` on the GPU path).
    /// When `None`, the runtime falls back to the legacy CWD-relative
    /// filename `snn_gpu_routing_telemetry.csv`. Prefer an absolute path
    /// anchored in the caller's per-run artifact directory.
    #[serde(default)]
    pub gpu_routing_telemetry_path: Option<PathBuf>,
}

impl Default for ModelConfig {
    fn default() -> Self {
        Self {
            checkpoint_path: String::new(),
            checkpoint_format: CheckpointFormat::Gguf,
            model_family: None,
            gpu_synapse_tensor_name: String::new(),
            num_experts: 8,
            top_k_experts: 1,
            routing_mode: RoutingMode::SpikingSim,
            snn_steps: 20,
            projection_mode: ProjectionMode::SpikingTernary,
            gpu_routing_telemetry_path: None,
        }
    }
}

/// Strategy used to convert spike activity into a Router embedding.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum ProjectionMode {
    RateSum,
    TemporalHistogram,
    MembraneSnapshot,
    #[default]
    SpikingTernary,
}

impl ProjectionMode {
    /// Canonical spelling table for human-authored `ProjectionMode` values.
    ///
    /// This is the single source of truth for the `PROJECTION_MODE`
    /// environment variable. Input is trimmed and matched case-insensitively.
    /// PascalCase variant names (`RateSum`) are accepted because that is
    /// the spelling operators used when the env var was first ignored
    /// (GH#162, 2026-08-22).
    ///
    /// Returns `None` for unrecognised values so callers can fail fast
    /// instead of silently falling back to [`Self::SpikingTernary`].
    pub fn from_alias(value: &str) -> Option<Self> {
        match value.trim().to_ascii_lowercase().as_str() {
            "ratesum" | "rate_sum" | "rate-sum" => Some(Self::RateSum),
            "temporalhistogram" | "temporal_histogram" | "temporal-histogram" => {
                Some(Self::TemporalHistogram)
            }
            "membranesnapshot" | "membrane_snapshot" | "membrane-snapshot" => {
                Some(Self::MembraneSnapshot)
            }
            "spikingternary" | "spiking_ternary" | "spiking-ternary" => Some(Self::SpikingTernary),
            _ => None,
        }
    }

    /// Stable stamp used in `run_manifest.json` / `summary.json`.
    pub fn as_label(self) -> &'static str {
        match self {
            Self::RateSum => "rate_sum",
            Self::TemporalHistogram => "temporal_histogram",
            Self::MembraneSnapshot => "membrane_snapshot",
            Self::SpikingTernary => "spiking_ternary",
        }
    }

    /// Parse an optional `PROJECTION_MODE` env value.
    ///
    /// * `None` or whitespace-only → `Ok(None)` so callers keep the
    ///   [`Self::SpikingTernary`] default.
    /// * Recognised alias → `Ok(Some(mode))`.
    /// * Anything else → `Err`, so the operator path can fail fast instead
    ///   of silently falling back (the 2026-08-22 `PROJECTION_MODE=RateSum`
    ///   miss happened because the env var was ignored entirely).
    pub fn parse_env_override(value: Option<&str>) -> Result<Option<Self>, String> {
        let Some(raw) = value else {
            return Ok(None);
        };
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return Ok(None);
        }
        Self::from_alias(trimmed).map(Some).ok_or_else(|| {
            format!(
                "PROJECTION_MODE={raw:?} is not a recognised projection mode \
                 (expected RateSum|rate_sum|rate-sum|\
                 TemporalHistogram|temporal_histogram|temporal-histogram|\
                 MembraneSnapshot|membrane_snapshot|membrane-snapshot|\
                 SpikingTernary|spiking_ternary|spiking-ternary)"
            )
        })
    }

    /// Fail-fast wrapper over a raw [`std::env::var`] lookup.
    ///
    /// `NotPresent` keeps the unset semantics (`Ok(None)`), but `NotUnicode`
    /// is reported as an error rather than flattened into "unset". Collapsing
    /// it with `.ok()` would stamp the `SpikingTernary` default onto artifacts
    /// for a malformed value — the exact silent-fallback failure GH#162 is
    /// about.
    pub fn parse_env_result(
        value: Result<String, std::env::VarError>,
    ) -> Result<Option<Self>, String> {
        match value {
            Ok(raw) => Self::parse_env_override(Some(raw.as_str())),
            Err(std::env::VarError::NotPresent) => Ok(None),
            Err(std::env::VarError::NotUnicode(raw)) => Err(format!(
                "PROJECTION_MODE={raw:?} is not valid Unicode; refusing to fall back to \
                 the SpikingTernary default (GH#162)"
            )),
        }
    }

    /// Effective mode with operator precedence used by calibration runs:
    /// `env_override` (`PROJECTION_MODE`) > `lineup` > `default`
    /// (`ModelConfig` / `default_spiking_model_config`, which is
    /// [`Self::SpikingTernary`]).
    pub fn resolve(env_override: Option<Self>, lineup: Option<Self>, default: Self) -> Self {
        env_override.or(lineup).unwrap_or(default)
    }
}

/// Execution mode used by the Router router.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum RoutingMode {
    StubUniform,
    DenseSim,
    #[default]
    SpikingSim,
}

impl RoutingMode {
    /// Canonical spelling table for human-authored `RoutingMode` values.
    ///
    /// This is the single source of truth for both the `ROUTING_MODE`
    /// environment variable and lineup-config `routing_mode` entries, which
    /// previously had separate hand-rolled tables that drifted apart. Input
    /// is trimmed and matched case-insensitively.
    ///
    /// Returns `None` for unrecognised values so callers can treat that as a
    /// soft validation error and keep their configured default, rather than
    /// aborting a sweep.
    pub fn from_alias(value: &str) -> Option<Self> {
        match value.trim().to_ascii_lowercase().as_str() {
            "dense" | "dense_sim" => Some(Self::DenseSim),
            "stub" | "stub_uniform" => Some(Self::StubUniform),
            "spiking" | "spiking_sim" => Some(Self::SpikingSim),
            _ => None,
        }
    }

    /// Effective mode with operator precedence used by calibration runs:
    /// `env_override` (`ROUTING_MODE`) > `lineup` (per-model TOML) > `default`
    /// (`ModelConfig` / `default_spiking_model_config`).
    pub fn resolve(env_override: Option<Self>, lineup: Option<Self>, default: Self) -> Self {
        env_override.or(lineup).unwrap_or(default)
    }
}

/// Output of one `Model::forward` pass.
#[derive(Debug, Clone)]
pub struct ModelOutput {
    pub spike_train: Vec<Vec<usize>>,
    pub firing_rates: Vec<f32>,
    pub membrane_potentials: Vec<f32>,
    pub embedding: Vec<f32>,
    pub expert_weights: Option<Vec<f32>>,
    pub selected_experts: Option<Vec<usize>>,
    pub reasoning: Option<String>,
}

#[cfg(test)]
mod tests {
    use super::{ProjectionMode, RoutingMode};

    /// Contract for both the `ROUTING_MODE` env var and lineup-config
    /// `routing_mode` entries. These had separate hand-rolled tables that
    /// drifted: the env path accepted only `dense`/`stub`, so
    /// `ROUTING_MODE=dense_sim` was silently dropped and the config default
    /// won — a sweep could report a routing mode it had not actually run in.
    #[test]
    fn routing_mode_from_alias_accepts_every_documented_spelling() {
        for value in ["dense", "dense_sim", "DENSE_SIM", " dense_sim "] {
            assert_eq!(
                RoutingMode::from_alias(value),
                Some(RoutingMode::DenseSim),
                "expected DenseSim for {value:?}"
            );
        }
        for value in ["stub", "stub_uniform", "STUB_UNIFORM", " stub "] {
            assert_eq!(
                RoutingMode::from_alias(value),
                Some(RoutingMode::StubUniform),
                "expected StubUniform for {value:?}"
            );
        }
        for value in ["spiking", "spiking_sim", "Spiking_Sim", " spiking "] {
            assert_eq!(
                RoutingMode::from_alias(value),
                Some(RoutingMode::SpikingSim),
                "expected SpikingSim for {value:?}"
            );
        }
    }

    /// Unknown values stay `None` so callers keep their configured default
    /// instead of aborting a sweep.
    #[test]
    fn routing_mode_from_alias_rejects_unknown_values() {
        for value in ["", "densesim", "uniform", "spike", "dense-sim"] {
            assert_eq!(
                RoutingMode::from_alias(value),
                None,
                "expected None for {value:?}"
            );
        }
    }

    /// Contract for the `PROJECTION_MODE` env var. PascalCase variant names
    /// (`RateSum`) must parse: that is the spelling operators used when the
    /// env var was ignored (GH#162).
    #[test]
    fn projection_mode_from_alias_accepts_every_documented_spelling() {
        for value in ["RateSum", "rate_sum", "rate-sum", "RATESUM", " ratesum "] {
            assert_eq!(
                ProjectionMode::from_alias(value),
                Some(ProjectionMode::RateSum),
                "expected RateSum for {value:?}"
            );
        }
        for value in [
            "TemporalHistogram",
            "temporal_histogram",
            "temporal-histogram",
            "TEMPORALHISTOGRAM",
            " temporal_histogram ",
        ] {
            assert_eq!(
                ProjectionMode::from_alias(value),
                Some(ProjectionMode::TemporalHistogram),
                "expected TemporalHistogram for {value:?}"
            );
        }
        for value in [
            "MembraneSnapshot",
            "membrane_snapshot",
            "membrane-snapshot",
            "MEMBRANESNAPSHOT",
            " membrane_snapshot ",
        ] {
            assert_eq!(
                ProjectionMode::from_alias(value),
                Some(ProjectionMode::MembraneSnapshot),
                "expected MembraneSnapshot for {value:?}"
            );
        }
        for value in [
            "SpikingTernary",
            "spiking_ternary",
            "spiking-ternary",
            "SPIKINGTERNARY",
            " spiking_ternary ",
        ] {
            assert_eq!(
                ProjectionMode::from_alias(value),
                Some(ProjectionMode::SpikingTernary),
                "expected SpikingTernary for {value:?}"
            );
        }
    }

    #[test]
    fn projection_mode_default_is_spiking_ternary() {
        assert_eq!(ProjectionMode::default(), ProjectionMode::SpikingTernary);
        assert_eq!(ProjectionMode::parse_env_override(None).unwrap(), None);
        assert_eq!(ProjectionMode::parse_env_override(Some("")).unwrap(), None);
        assert_eq!(
            ProjectionMode::parse_env_override(Some("   ")).unwrap(),
            None
        );
        assert_eq!(
            ProjectionMode::resolve(None, None, ProjectionMode::SpikingTernary),
            ProjectionMode::SpikingTernary,
            "unset env and lineup must keep the SpikingTernary default"
        );
    }

    /// Unrecognised values stay `None` / `Err` so the operator path can
    /// fail fast instead of silently falling back to `SpikingTernary`.
    #[test]
    fn projection_mode_invalid_value_fails_fast() {
        for value in ["not_a_mode", "spike", "ternary", "Rate", "dense", "Spiking"] {
            assert_eq!(
                ProjectionMode::from_alias(value),
                None,
                "expected None for {value:?}"
            );
            let err = ProjectionMode::parse_env_override(Some(value))
                .expect_err("invalid PROJECTION_MODE must fail fast");
            assert!(
                err.contains("not a recognised projection mode"),
                "error should name the env var contract, got {err:?}"
            );
        }
        assert_eq!(
            ProjectionMode::parse_env_override(Some("RateSum")).unwrap(),
            Some(ProjectionMode::RateSum)
        );
    }

    /// `NotPresent` means unset, but a non-Unicode `PROJECTION_MODE` must not
    /// be flattened into the unset path — that would stamp `SpikingTernary`
    /// onto artifacts for a value the operator did set.
    #[test]
    fn projection_mode_env_result_separates_unset_from_malformed() {
        assert_eq!(
            ProjectionMode::parse_env_result(Err(std::env::VarError::NotPresent)).unwrap(),
            None
        );
        assert_eq!(
            ProjectionMode::parse_env_result(Ok("rate-sum".to_string())).unwrap(),
            Some(ProjectionMode::RateSum)
        );
        assert!(
            ProjectionMode::parse_env_result(Ok("not_a_mode".to_string())).is_err(),
            "unrecognised values must still fail fast"
        );
    }

    #[cfg(unix)]
    #[test]
    fn projection_mode_env_result_rejects_non_unicode() {
        use std::os::unix::ffi::OsStringExt;

        let raw = std::ffi::OsString::from_vec(vec![0x52, 0x61, 0x74, 0x65, 0x80]);
        let err = ProjectionMode::parse_env_result(Err(std::env::VarError::NotUnicode(raw)))
            .expect_err("non-Unicode PROJECTION_MODE must fail fast");
        assert!(
            err.contains("not valid Unicode"),
            "error should name the Unicode contract, got {err:?}"
        );
    }

    #[test]
    fn projection_mode_label_round_trips_through_from_alias() {
        for mode in [
            ProjectionMode::RateSum,
            ProjectionMode::TemporalHistogram,
            ProjectionMode::MembraneSnapshot,
            ProjectionMode::SpikingTernary,
        ] {
            assert_eq!(
                ProjectionMode::from_alias(mode.as_label()),
                Some(mode),
                "stamp {:?} must round-trip for {mode:?}",
                mode.as_label()
            );
        }
    }

    #[test]
    fn projection_mode_resolve_precedence_env_over_lineup_over_default() {
        assert_eq!(
            ProjectionMode::resolve(
                Some(ProjectionMode::RateSum),
                Some(ProjectionMode::MembraneSnapshot),
                ProjectionMode::SpikingTernary,
            ),
            ProjectionMode::RateSum,
            "env override must win over lineup"
        );
        assert_eq!(
            ProjectionMode::resolve(
                None,
                Some(ProjectionMode::TemporalHistogram),
                ProjectionMode::SpikingTernary
            ),
            ProjectionMode::TemporalHistogram,
            "lineup must win when env is unset"
        );
        assert_eq!(
            ProjectionMode::resolve(None, None, ProjectionMode::SpikingTernary),
            ProjectionMode::SpikingTernary,
            "default when both optional sources are absent"
        );
    }

    #[test]
    fn routing_mode_resolve_precedence_env_over_lineup_over_default() {
        assert_eq!(
            RoutingMode::resolve(
                Some(RoutingMode::DenseSim),
                Some(RoutingMode::StubUniform),
                RoutingMode::SpikingSim,
            ),
            RoutingMode::DenseSim,
            "env override must win over lineup"
        );
        assert_eq!(
            RoutingMode::resolve(
                None,
                Some(RoutingMode::StubUniform),
                RoutingMode::SpikingSim
            ),
            RoutingMode::StubUniform,
            "lineup must win when env is unset"
        );
        assert_eq!(
            RoutingMode::resolve(None, None, RoutingMode::SpikingSim),
            RoutingMode::SpikingSim,
            "default when both optional sources are absent"
        );
    }
}
