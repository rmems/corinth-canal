// SPDX-License-Identifier: Apache-2.0 OR MIT
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Interpretation of `avg_pop_firing_rate_hz` in a run's latent CSV.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LatentFiringRateMetadata {
    /// Origin of the time used in the denominator.
    pub time_basis: String,
    /// Milliseconds attributed to one tick by that time basis.
    pub nominal_tick_ms: u64,
    /// Number of SNN steps contributing spikes to each tick.
    pub snn_steps_per_tick: usize,
    /// How the spike counts from those steps are combined.
    pub aggregation: String,
}

impl LatentFiringRateMetadata {
    /// Both calibration runners use consecutive tick indices as their clock.
    /// They sum hidden spikes across steps before dividing by population size
    /// and one nominal millisecond per tick.
    pub fn legacy_tick_index(snn_steps_per_tick: usize) -> Self {
        Self {
            time_basis: "synthetic_tick_index".to_owned(),
            nominal_tick_ms: 1,
            snn_steps_per_tick,
            aggregation: "sum_hidden_spikes_over_steps".to_owned(),
        }
    }
}

/// Top-level manifest for a single SAAQ experiment run.
///
/// Emitted as `run_manifest.json` inside every run directory.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExperimentManifest {
    pub run_id: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub run_tag: Option<String>,
    pub created_at: String,
    pub repo: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub commit_sha: Option<String>,

    pub model_slug: String,
    pub model_family: String,
    pub architecture: String,
    pub checkpoint_path: String,
    pub checkpoint_format: String,
    pub routing_tensor_name: String,
    pub synapse_source: String,

    pub prompt_embedding_source: String,
    pub prompt_profile: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prompt_text: Option<String>,
    /// Multiplier applied to the prompt embedding before GPU upload. It sets
    /// the drive into the GIF layer, so runs that differ only in this value
    /// produce different latent telemetry. Absent on runs that apply no gain
    /// and on historical manifests, where the value was not recorded.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub input_drive_gain: Option<f32>,

    pub ticks: usize,
    pub saaq_rule: String,
    pub saaq_primary_rule: String,
    pub saaq_dual_emit: bool,
    /// Absent on historical runs whose firing-rate basis was not recorded.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub latent_firing_rate: Option<LatentFiringRateMetadata>,

    pub telemetry_source: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub telemetry_csv_path: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub telemetry_row_count: Option<usize>,
    /// Data rows the telemetry CSV loader dropped as malformed or non-finite;
    /// they are not part of `telemetry_row_count`. Absent when no CSV was
    /// parsed and on historical manifests, which must not be read as zero.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub telemetry_rows_skipped: Option<usize>,

    pub wraparound_enabled: bool,
    pub wraparound_loops: u64,
    pub ticks_effective: usize,

    pub run_dir: String,
    pub output_root: String,
    pub repeat_idx: usize,
    pub repeat_count: usize,

    pub validation_status: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,

    #[serde(skip_serializing_if = "Option::is_none")]
    pub routing_mode: Option<String>,

    /// Projector strategy used for this run (`rate_sum`,
    /// `temporal_histogram`, `membrane_snapshot`, `spiking_ternary`).
    /// Absent on historical manifests written before GH#162.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub projection_mode: Option<String>,

    /// Declared `[[model]]` count from `LINEUP_CONFIG`. Absent when the run
    /// did not come from a GGUF lineup file (checkpoint / autodiscovery).
    /// GH#197 / RM-1209.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lineup_declared_count: Option<usize>,
    /// How many of those entries resolved on disk. A gap versus
    /// `lineup_declared_count` means skip-and-continue dropped models.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lineup_resolved_count: Option<usize>,

    pub generated_files: Vec<String>,
}

/// Wraparound bookkeeping for a CSV-replay run (RM-1449).
///
/// Stamped into [`ExperimentManifest::wraparound_enabled`] and
/// [`ExperimentManifest::wraparound_loops`]. The two fields answer different
/// questions:
///
/// - `enabled`: did *any* tick read a looped row (`ticks > rows`)? This is the
///   predicate for "could the regressor have seen looped endings at all",
///   including a partial second pass.
/// - `loops`: how many *complete* extra passes beyond the first were made,
///   i.e. `ticks / rows - 1` when `ticks > rows`. `ticks == rows` is one pass
///   with zero wraparound (the SR.jl corpus sweet spot); `ticks == 2*rows` is
///   exactly one wraparound; `rows < ticks < 2*rows` is `enabled == true` with
///   `loops == 0` — a partial loop is reported by `enabled`, not rounded up.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WraparoundStats {
    pub enabled: bool,
    pub loops: u64,
}

impl WraparoundStats {
    /// Compute wraparound stats for `ticks` over a telemetry source with
    /// `telemetry_row_count` rows. `None` or `Some(0)` rows (synthetic
    /// telemetry, empty CSV) never wraps.
    pub fn compute(ticks: usize, telemetry_row_count: Option<usize>) -> Self {
        match telemetry_row_count {
            Some(rows) if rows > 0 && ticks > rows => Self {
                enabled: true,
                loops: (ticks / rows) as u64 - 1,
            },
            _ => Self {
                enabled: false,
                loops: 0,
            },
        }
    }
}

/// Compact, stable per-run summary consumed by downstream aggregators.
///
/// Emitted as `summary.json` inside every run directory.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExperimentSummary {
    pub run_id: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub run_tag: Option<String>,
    pub model_slug: String,
    pub model_family: String,
    pub telemetry_source: String,
    pub repeat_idx: usize,
    pub repeat_count: usize,
    pub saaq_rule: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub projection_mode: Option<String>,
    pub validation_status: String,
    pub run_dir: String,
    pub manifest_path: String,
    pub tick_telemetry_path: String,
    pub latent_telemetry_path: String,
    pub metrics: ExperimentMetrics,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub repeat_determinism: Option<String>,
}

/// Quantitative metrics for a single experiment run.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ExperimentMetrics {
    pub ticks_completed: usize,
    pub latent_rows: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mean_tick_elapsed_us: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub first_timestamp_ms: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub last_timestamp_ms: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub weight_mse: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub weight_cosine: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_abs_error: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub block_output_cosine: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub block_output_rmse: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub router_top1_agreement: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub router_top2_set_agreement: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub expert_load_delta: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub expert_load_js_divergence: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub compression_estimate: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub runtime_seconds: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub peak_memory_gib: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub warnings_count: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub failure_count: Option<usize>,
}

/// Standardized warning record.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExperimentWarning {
    pub category: String,
    pub message: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tensor_name: Option<String>,
}

/// Output bundle emitted by every SAAQ run.
///
/// This is the top-level structure that `Surrogate_Viz.jl` expects to ingest.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExperimentBundle {
    pub manifest: ExperimentManifest,
    pub summary: ExperimentSummary,
    #[serde(skip_serializing_if = "Vec::is_empty", default)]
    pub warnings: Vec<ExperimentWarning>,
    #[serde(skip_serializing_if = "BTreeMap::is_empty", default)]
    pub metadata: BTreeMap<String, String>,
}

#[cfg(test)]
mod tests {
    use super::{
        ExperimentManifest, ExperimentMetrics, ExperimentSummary, LatentFiringRateMetadata,
        WraparoundStats,
    };

    #[test]
    fn wraparound_stats_match_documented_extra_pass_count() {
        // (ticks, rows) -> (enabled, loops). RM-1449.
        let table: &[(usize, Option<usize>, bool, u64)] = &[
            // No row count (synthetic) or empty CSV: never wraps.
            (512, None, false, 0),
            (512, Some(0), false, 0),
            // Fewer ticks than rows: partial first pass, no wraparound.
            (3, Some(5), false, 0),
            // Exactly one pass: zero wraparound (SR.jl corpus sweet spot).
            (5, Some(5), false, 0),
            // Partial second pass: enabled, but not a full extra loop.
            (6, Some(5), true, 0),
            (9, Some(5), true, 0),
            // Exactly two passes: one wraparound.
            (10, Some(5), true, 1),
            // Two full passes plus a partial third: still one complete loop.
            (11, Some(5), true, 1),
            (14, Some(5), true, 1),
            // Three passes: two wraparounds.
            (15, Some(5), true, 2),
            // Single-row CSV: every tick after the first is a loop.
            (1, Some(1), false, 0),
            (4, Some(1), true, 3),
        ];
        for &(ticks, rows, enabled, loops) in table {
            let stats = WraparoundStats::compute(ticks, rows);
            assert_eq!(
                stats,
                WraparoundStats { enabled, loops },
                "ticks={ticks} rows={rows:?}"
            );
        }
    }

    #[test]
    fn wraparound_loops_zero_implies_not_more_than_two_passes() {
        // `loops == 0 && enabled` means strictly less than two full passes.
        for rows in 1..=8usize {
            for ticks in 1..=40usize {
                let stats = WraparoundStats::compute(ticks, Some(rows));
                assert_eq!(stats.enabled, ticks > rows);
                if stats.enabled {
                    assert!((stats.loops as usize + 1) * rows <= ticks);
                    assert!((stats.loops as usize + 2) * rows > ticks);
                }
            }
        }
    }

    fn sample_manifest(
        lineup_declared_count: Option<usize>,
        lineup_resolved_count: Option<usize>,
    ) -> ExperimentManifest {
        ExperimentManifest {
            run_id: "t".into(),
            run_tag: None,
            created_at: "now".into(),
            repo: "corinth-canal".into(),
            commit_sha: None,
            model_slug: "olmoe".into(),
            model_family: "Olmoe".into(),
            architecture: "MoE".into(),
            checkpoint_path: "model.gguf".into(),
            checkpoint_format: "gguf".into(),
            routing_tensor_name: "ffn_gate_inp".into(),
            synapse_source: "real".into(),
            prompt_embedding_source: "synthetic".into(),
            prompt_profile: "default".into(),
            prompt_text: None,
            input_drive_gain: None,
            ticks: 1,
            saaq_rule: "SaaqV1_5SqrtRate".into(),
            saaq_primary_rule: "SaaqV1_5SqrtRate".into(),
            saaq_dual_emit: true,
            latent_firing_rate: None,
            telemetry_source: "synthetic".into(),
            telemetry_csv_path: None,
            telemetry_row_count: None,
            telemetry_rows_skipped: None,
            wraparound_enabled: false,
            wraparound_loops: 0,
            ticks_effective: 1,
            run_dir: "artifacts/x".into(),
            output_root: "artifacts".into(),
            repeat_idx: 0,
            repeat_count: 1,
            validation_status: "completed".into(),
            error: None,
            routing_mode: None,
            projection_mode: None,
            lineup_declared_count,
            lineup_resolved_count,
            generated_files: Vec::new(),
        }
    }

    fn sample_summary(projection_mode: Option<String>) -> ExperimentSummary {
        ExperimentSummary {
            run_id: "t".into(),
            run_tag: None,
            model_slug: "olmoe".into(),
            model_family: "Olmoe".into(),
            telemetry_source: "synthetic".into(),
            repeat_idx: 0,
            repeat_count: 1,
            saaq_rule: "SaaqV1_5SqrtRate".into(),
            projection_mode,
            validation_status: "completed".into(),
            run_dir: "artifacts/x".into(),
            manifest_path: "artifacts/x/run_manifest.json".into(),
            tick_telemetry_path: "artifacts/x/tick_telemetry.txt".into(),
            latent_telemetry_path: "artifacts/x/latent_telemetry.csv".into(),
            metrics: ExperimentMetrics::default(),
            repeat_determinism: None,
        }
    }

    #[test]
    fn experiment_summary_stamps_projection_mode() {
        let summary = sample_summary(Some("rate_sum".into()));
        let json = serde_json::to_value(&summary).expect("serialize summary");
        assert_eq!(json["projection_mode"], "rate_sum");
    }

    #[test]
    fn experiment_summary_missing_projection_mode_deserializes() {
        let summary = sample_summary(Some("spiking_ternary".into()));
        let json = serde_json::to_value(&summary).expect("serialize summary");
        let mut obj = json
            .as_object()
            .cloned()
            .expect("summary serializes as object");
        obj.remove("projection_mode");
        let parsed: ExperimentSummary = serde_json::from_value(serde_json::Value::Object(obj))
            .expect("old summary without field");
        assert_eq!(parsed.projection_mode, None);
    }

    #[test]
    fn experiment_manifest_stamps_lineup_counts() {
        let manifest = sample_manifest(Some(8), Some(1));
        let json = serde_json::to_value(&manifest).expect("serialize manifest");
        assert_eq!(json["lineup_declared_count"], 8);
        assert_eq!(json["lineup_resolved_count"], 1);
    }

    #[test]
    fn experiment_manifest_omits_lineup_counts_when_unset() {
        let manifest = sample_manifest(None, None);
        let json = serde_json::to_value(&manifest).expect("serialize manifest");
        assert!(json.get("lineup_declared_count").is_none());
        assert!(json.get("lineup_resolved_count").is_none());
    }

    #[test]
    fn experiment_manifest_missing_lineup_counts_deserializes() {
        let manifest = sample_manifest(Some(8), Some(1));
        let json = serde_json::to_value(&manifest).expect("serialize manifest");
        let mut obj = json
            .as_object()
            .cloned()
            .expect("manifest serializes as object");
        obj.remove("lineup_declared_count");
        obj.remove("lineup_resolved_count");
        let parsed: ExperimentManifest = serde_json::from_value(serde_json::Value::Object(obj))
            .expect("old manifest without lineup counts");
        assert_eq!(parsed.lineup_declared_count, None);
        assert_eq!(parsed.lineup_resolved_count, None);
    }

    #[test]
    fn experiment_manifest_stamps_telemetry_rows_skipped() {
        let mut manifest = sample_manifest(None, None);
        manifest.telemetry_rows_skipped = Some(600);
        let json = serde_json::to_value(&manifest).expect("serialize manifest");
        assert_eq!(json["telemetry_rows_skipped"], 600);

        // A clean CSV stamps an explicit zero: that is a measurement, unlike
        // the absent field on a run that parsed no CSV.
        manifest.telemetry_rows_skipped = Some(0);
        let json = serde_json::to_value(&manifest).expect("serialize manifest");
        assert_eq!(json["telemetry_rows_skipped"], 0);
    }

    #[test]
    fn experiment_manifest_without_telemetry_rows_skipped_stays_unknown() {
        let manifest = sample_manifest(None, None);
        let json = serde_json::to_value(&manifest).expect("serialize manifest");
        assert!(json.get("telemetry_rows_skipped").is_none());
        let parsed: ExperimentManifest =
            serde_json::from_value(json).expect("old manifest without the field");
        assert_eq!(parsed.telemetry_rows_skipped, None);
    }

    #[test]
    fn experiment_manifest_stamps_input_drive_gain() {
        let mut manifest = sample_manifest(None, None);
        manifest.input_drive_gain = Some(32.0);
        let json = serde_json::to_value(&manifest).expect("serialize manifest");
        assert_eq!(json["input_drive_gain"], 32.0);

        // Zero is a real configuration (no drive), not an unset value.
        manifest.input_drive_gain = Some(0.0);
        let json = serde_json::to_value(&manifest).expect("serialize manifest");
        assert_eq!(json["input_drive_gain"], 0.0);
    }

    #[test]
    fn experiment_manifest_without_input_drive_gain_stays_unknown() {
        let manifest = sample_manifest(None, None);
        let json = serde_json::to_value(&manifest).expect("serialize manifest");
        assert!(json.get("input_drive_gain").is_none());
        let parsed: ExperimentManifest =
            serde_json::from_value(json).expect("old manifest without the field");
        assert_eq!(parsed.input_drive_gain, None);
    }

    #[test]
    fn experiment_manifest_round_trips_latent_firing_rate() {
        let mut manifest = sample_manifest(None, None);
        manifest.latent_firing_rate = Some(LatentFiringRateMetadata::legacy_tick_index(8));
        let json = serde_json::to_value(&manifest).expect("serialize manifest");
        let parsed: ExperimentManifest = serde_json::from_value(json).expect("read manifest");
        assert_eq!(parsed.latent_firing_rate, manifest.latent_firing_rate);
    }

    #[test]
    fn experiment_manifest_without_latent_firing_rate_stays_unknown() {
        let manifest = sample_manifest(None, None);
        let json = serde_json::to_value(&manifest).expect("serialize manifest");
        assert!(json.get("latent_firing_rate").is_none());
        let parsed: ExperimentManifest =
            serde_json::from_value(json).expect("old manifest without firing-rate metadata");
        assert_eq!(parsed.latent_firing_rate, None);
    }
}
