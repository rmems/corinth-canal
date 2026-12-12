// SPDX-License-Identifier: Apache-2.0 OR MIT
mod support;

use corinth_canal::{
    ExperimentManifest, ExperimentMetrics, ExperimentSummary, FunnelActivity, SaaqUpdateRule,
    SnnDualLatentCalibrator, SnnLatentCsvExporter,
    experiment::{LatentFiringRateMetadata, WraparoundStats, artifact_io},
    gpu::GpuAccelerator,
    model::Model,
};
use std::collections::BTreeMap;
use std::fs::{self, File, OpenOptions};
use std::io::{BufRead, BufReader, BufWriter, Error, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;
use support::{
    ResolvedTelemetry, RunConfig, TelemetrySource, ValidationModelSpec,
    default_spiking_model_config, input_drive_gain_from_env,
    observability::{self, CommandObserver, SafeDiagnosticData},
    prompt_embedding_for_validation, telemetry_snapshot_for_tick,
};

// The validation loop calls tick_gpu_temporal once and records one step of
// hidden spikes per latent row.
const SNN_STEPS_PER_TICK: usize = 1;

/// Row buffered in-memory during a sweep, flushed once at end-of-`main`
/// into `artifacts/index.csv`. Append-only by construction: every row is
/// written exactly once, after the strict-repeat pass has had a chance to
/// stamp `repeat_determinism`.
#[derive(Debug, Clone)]
struct PendingIndexRow {
    run_id: String,
    run_tag: Option<String>,
    model_slug: String,
    model_family: String,
    telemetry_source: String,
    repeat_idx: usize,
    repeat_count: usize,
    saaq_rule: &'static str,
    validation_status: &'static str,
    run_dir: String,
    ticks_completed: usize,
    latent_rows: usize,
    mean_tick_elapsed_us: Option<f64>,
    /// Absolute path to `latent_telemetry.csv` — consumed only by the
    /// strict-repeat pass; never written out to the CSV index.
    latent_path: PathBuf,
    /// Absolute path to `summary.json` for in-place determinism stamping.
    summary_path: PathBuf,
    repeat_determinism: Option<&'static str>,
}

fn emit_validation_finish(
    observer: &CommandObserver,
    ctx: &RunContext<'_>,
    started: Instant,
    status: &'static str,
    error: Option<&str>,
) {
    let category = observability::error_category(Some(status), error);
    observer.annotate(
        SafeDiagnosticData::default()
            .with_model_slug(&ctx.spec.slug)
            .with_telemetry_source(&ctx.resolved.source_label)
            .with_validation_status(status)
            .with_error_category(category),
    );
    tracing::info!(
        event = "validation_finish",
        repo = "corinth-canal",
        command = "saaq_latent_calibration",
        run_id = %ctx.run_id,
        git_sha = %observability::git_sha(),
        model_slug = %ctx.spec.slug,
        repeat_idx = ctx.repeat_idx,
        repeat_count = ctx.repeat_count,
        ticks = ctx.ticks,
        latency_ms = started.elapsed().as_millis() as u64,
        success = status == "completed",
        error_category = category,
        "validation_finish"
    );
}

/// Paths written for one validation run (manifest, summary, telemetry CSVs).
struct RunArtifactPaths {
    run_dir: PathBuf,
    tick_path: PathBuf,
    latent_path: PathBuf,
    manifest_path: PathBuf,
    summary_path: PathBuf,
    routing_csv_path: PathBuf,
}

/// Shared terminal epilogue for `run_validation` failure/success paths.
///
/// Does **not** borrow `Model`: the tick loop needs `&mut model`, so `model`
/// is passed into [`Finalizer::finish`] only.
struct Finalizer<'a> {
    observer: &'a CommandObserver,
    ctx: &'a RunContext<'a>,
    config: &'a corinth_canal::model::ModelConfig,
    paths: &'a RunArtifactPaths,
    prompt_embedding_source: &'a str,
    saaq_rule: SaaqUpdateRule,
    started: Instant,
}

impl Finalizer<'_> {
    fn finish(
        &self,
        model: &Model,
        metrics: &ExperimentMetrics,
        pending: &mut Vec<PendingIndexRow>,
        status: &'static str,
        error: Option<&str>,
    ) -> Result<(), Box<dyn std::error::Error>> {
        write_manifest_and_summary(
            self.ctx,
            self.config,
            model,
            &self.paths.run_dir,
            &self.paths.manifest_path,
            &self.paths.summary_path,
            &self.paths.tick_path,
            &self.paths.latent_path,
            self.prompt_embedding_source,
            self.saaq_rule,
            status,
            error.map(str::to_owned),
            metrics,
            collect_generated_files(
                &self.paths.manifest_path,
                &self.paths.summary_path,
                &[
                    &self.paths.tick_path,
                    &self.paths.latent_path,
                    &self.paths.routing_csv_path,
                ],
            ),
        )?;
        pending.push(pending_row_from_state(
            self.ctx,
            model,
            &self.paths.run_dir,
            &self.paths.latent_path,
            &self.paths.summary_path,
            metrics,
            status,
        ));
        emit_validation_finish(self.observer, self.ctx, self.started, status, error);
        Ok(())
    }

    fn write_status(
        &self,
        model: &Model,
        metrics: &ExperimentMetrics,
        status: &'static str,
        error: Option<String>,
    ) -> Result<(), Box<dyn std::error::Error>> {
        write_manifest_and_summary(
            self.ctx,
            self.config,
            model,
            &self.paths.run_dir,
            &self.paths.manifest_path,
            &self.paths.summary_path,
            &self.paths.tick_path,
            &self.paths.latent_path,
            self.prompt_embedding_source,
            self.saaq_rule,
            status,
            error,
            metrics,
            collect_generated_files(
                &self.paths.manifest_path,
                &self.paths.summary_path,
                &[
                    &self.paths.tick_path,
                    &self.paths.latent_path,
                    &self.paths.routing_csv_path,
                ],
            ),
        )
    }
}

struct RunContext<'a> {
    spec: &'a ValidationModelSpec,
    prompt_profile: &'a str,
    prompt_text: &'a str,
    ticks: usize,
    repeat_idx: usize,
    repeat_count: usize,
    resolved: &'a ResolvedTelemetry,
    run_id: String,
    output_root: PathBuf,
    model_family_override: Option<corinth_canal::ModelFamily>,
    /// `ROUTING_MODE` env override from `RunConfig`. When set, wins over
    /// lineup `routing_mode` so archived manifests match the operator intent.
    routing_mode_override: Option<corinth_canal::moe::RoutingMode>,
    /// `PROJECTION_MODE` env override from `RunConfig`. When set, wins over
    /// the `SpikingTernary` default so archived manifests match the
    /// operator intent (GH#162).
    projection_mode_override: Option<corinth_canal::projector::ProjectionMode>,
    saaq_rule: SaaqUpdateRule,
    /// Already-sanitized run tag (or `None`). Sanitization is performed
    /// once in `main()` so manifest/summary/run_id all see the same value.
    run_tag: Option<&'a str>,
    /// Declared `[[model]]` count from `LINEUP_CONFIG`. `None` when the
    /// run did not come from a GGUF lineup file.
    lineup_declared_count: Option<usize>,
    /// How many of those entries resolved on disk.
    lineup_resolved_count: Option<usize>,
    /// `INPUT_DRIVE_GAIN`, read once in `run_main` so the tick loop and every
    /// manifest written for the sweep record the same value.
    input_drive_gain: f32,
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let _ = dotenvy::from_filename(".env.local");
    let _sentry_guard = observability::init_sentry("saaq_latent_calibration");
    let observer = observability::start_command("saaq_latent_calibration");
    let result = run_main(&observer);
    observer.finish(&result, SafeDiagnosticData::default());
    result
}

fn run_main(observer: &CommandObserver) -> Result<(), Box<dyn std::error::Error>> {
    let cfg = RunConfig::from_env();
    observer
        .annotate(SafeDiagnosticData::default().with_telemetry_source(&cfg.telemetry.source_label));

    // Effective tick count: when TICKS=0 and CSV replay is live, use the full
    // CSV length so SR.jl corpus runs cover exactly one loop with zero
    // wraparound contamination (per plan: wraparound is for smoke only).
    let effective_ticks = match (cfg.ticks, cfg.telemetry.source, cfg.telemetry.row_count()) {
        (0, TelemetrySource::Csv, Some(rows)) if rows > 0 => rows,
        (0, _, _) => 1, // degenerate guard; never emit a zero-tick run
        (other, _, _) => other,
    };

    if let Some(rows) = cfg.telemetry.row_count()
        && effective_ticks > rows
    {
        let message = format!(
            "wraparound: ticks={effective_ticks} > rows={rows}; regression corpus may be contaminated by looped endings. Prefer TICKS=0 or TICKS<={rows}.",
        );
        if cfg.strict_wraparound {
            // Fail closed before any model loads so a campaign never trains
            // on a looped corpus and then reports it as a baseline (RM-1449).
            return Err(Error::other(format!("STRICT_WRAPAROUND=1: {message}")).into());
        }
        eprintln!("{message}");
    }

    println!(
        "saaq_latent_calibration: telemetry_source={} ticks={} repeat_count={} output_root={}",
        cfg.telemetry.source_label,
        effective_ticks,
        cfg.repeat_count,
        cfg.output_root.display(),
    );

    if cfg.validation_models.is_empty() {
        return Err(Error::other(
            "No GGUF validation models discovered. Set CHECKPOINT_PATH or place models under ~/Downloads/SNN_Quantization.",
        )
        .into());
    }

    // Sanitize the run tag once so run_id, manifest, and summary all agree
    // on the canonical form.
    let sanitized_tag: Option<String> = cfg.run_tag.as_deref().map(sanitize_run_tag);
    let run_tag_ref: Option<&str> = sanitized_tag.as_deref();
    let input_drive_gain = input_drive_gain_from_env();

    // In-memory index buffer. Every successful write_manifest_and_summary
    // call at a TERMINAL status pushes a row here; the CSV is materialized
    // exactly once at the end of main() after strict-repeat stamping.
    let mut pending: Vec<PendingIndexRow> = Vec::new();

    let sweep_result =
        (|pending: &mut Vec<PendingIndexRow>| -> Result<(), Box<dyn std::error::Error>> {
            for spec in &cfg.validation_models {
                for repeat_idx in 0..cfg.repeat_count {
                    let run_id = build_run_id(&cfg.prompt_profile, repeat_idx, run_tag_ref);
                    let ctx = RunContext {
                        spec,
                        prompt_profile: &cfg.prompt_profile,
                        prompt_text: cfg.prompt_text,
                        ticks: effective_ticks,
                        repeat_idx,
                        repeat_count: cfg.repeat_count,
                        resolved: &cfg.telemetry,
                        run_id,
                        output_root: cfg.output_root.clone(),
                        model_family_override: cfg.model_family_override,
                        routing_mode_override: cfg.routing_mode_override,
                        projection_mode_override: cfg.projection_mode_override,
                        saaq_rule: cfg.saaq_rule,
                        run_tag: run_tag_ref,
                        lineup_declared_count: cfg.lineup_declared_count,
                        lineup_resolved_count: cfg.lineup_resolved_count,
                        input_drive_gain,
                    };
                    run_validation(observer, &ctx, pending)?;
                }
            }
            Ok(())
        })(&mut pending);

    // Strict-repeat verdict only runs on a clean sweep; partial sweeps can't
    // give a trustworthy grouping. On opt-in + success, stamp verdicts into
    // `pending` AND rewrite the referenced summary.json files in-place.
    let mut strict_mismatch = false;
    if sweep_result.is_ok() && cfg.strict_repeat_check && cfg.repeat_count >= 2 {
        strict_mismatch = apply_strict_repeat_check(&mut pending)?;
    }

    // Flush the append-only index last, so every row already carries its
    // final `repeat_determinism` verdict.
    flush_index_csv(&cfg.output_root, &pending)?;

    sweep_result?;

    if strict_mismatch {
        return Err(Error::other(
            "strict_repeat_check: latent_telemetry.csv mismatch between repeats; see summary.json files stamped repeat_determinism=\"mismatch\"",
        )
        .into());
    }

    Ok(())
}

fn run_validation(
    observer: &CommandObserver,
    ctx: &RunContext<'_>,
    pending: &mut Vec<PendingIndexRow>,
) -> Result<(), Box<dyn std::error::Error>> {
    let validation_started = Instant::now();
    observer.annotate(
        SafeDiagnosticData::default()
            .with_model_slug(&ctx.spec.slug)
            .with_telemetry_source(&ctx.resolved.source_label),
    );
    tracing::info!(
        event = "validation_start",
        repo = "corinth-canal",
        command = "saaq_latent_calibration",
        run_id = %ctx.run_id,
        git_sha = %observability::git_sha(),
        model_slug = %ctx.spec.slug,
        repeat_idx = ctx.repeat_idx,
        repeat_count = ctx.repeat_count,
        ticks = ctx.ticks,
        "validation_start"
    );

    // Pre-create the run directory so we can anchor the GPU routing
    // telemetry CSV inside it via ModelConfig and avoid polluting CWD.
    let run_dir = build_run_dir(ctx)?;
    fs::create_dir_all(&run_dir)?;
    // fsync the freshly created directory chain (run_dir up to output_root)
    // so the directories that name the artifacts survive a power loss; the
    // files themselves are synced by write_*_atomic (RM-1447).
    if let Err(error) = artifact_io::sync_dir_chain(&run_dir, &ctx.output_root) {
        eprintln!(
            "warning: directory fsync after mkdir failed; run artifacts may not survive a power loss: {error}"
        );
    }
    let routing_csv_path = run_dir.join("snn_gpu_routing_telemetry.csv");

    let mut config = default_spiking_model_config(ctx.spec.path.clone(), SNN_STEPS_PER_TICK);
    config.model_family = ctx.model_family_override.or(ctx.spec.family);
    config.gpu_routing_telemetry_path = Some(routing_csv_path.clone());
    // Precedence: ROUTING_MODE env > lineup routing_mode > ModelConfig default.
    config.routing_mode = corinth_canal::moe::RoutingMode::resolve(
        ctx.routing_mode_override,
        ctx.spec.routing_mode,
        config.routing_mode,
    );
    // Precedence: PROJECTION_MODE env > ModelConfig default (SpikingTernary).
    config.projection_mode = corinth_canal::projector::ProjectionMode::resolve(
        ctx.projection_mode_override,
        None,
        config.projection_mode,
    );
    // The tick loop below hands `forward_activity` a single-tick spike train
    // (`vec![active_neurons]`). `Projector::build_feature_vector` derives the
    // histogram bin as `((t * bins) / steps).min(bins - 1)`, so with
    // `steps == 1` every spike lands in bin 0 and bins 1..4 are unreachable —
    // TemporalHistogram degenerates into a rescaled RateSum carrying no
    // temporal information. Stamping `temporal_histogram` on that run would
    // assert something the run did not do, which is the silent-fallback class
    // GH#162 exists to remove. Refuse the combination until the loop can feed
    // a real multi-tick window.
    if config.projection_mode == corinth_canal::projector::ProjectionMode::TemporalHistogram {
        // Return an error rather than `process::exit` so `main` still runs
        // `observer.finish` (Sentry/OTel flush) and the index CSV is
        // materialised for the runs that did complete (RM-1447).
        let message = "PROJECTION_MODE=TemporalHistogram is not supported by saaq_latent_calibration: \
             the tick loop feeds a single-tick spike train, so histogram bins 1-3 are \
             structurally zero and the mode collapses to a rescaled RateSum. Refusing to \
             stamp projection_mode=temporal_histogram on a run that did not perform it. \
             Use RateSum, MembraneSnapshot or SpikingTernary; TemporalHistogram needs a \
             multi-tick window (tracked follow-up to GH#162).";
        emit_validation_finish(
            observer,
            ctx,
            validation_started,
            "projection_mode_unsupported",
            Some(message),
        );
        return Err(Error::other(message).into());
    }
    let saaq_rule = ctx.saaq_rule;

    let mut accelerator = GpuAccelerator::new();
    let mut model = match Model::new(config.clone()) {
        Ok(model) => model,
        Err(error) => {
            let error_message = error.to_string();
            emit_validation_finish(
                observer,
                ctx,
                validation_started,
                "model_setup_failed",
                Some(&error_message),
            );
            return Err(Box::new(error));
        }
    };

    if !model.router_loaded() {
        let error = format!("router did not load for checkpoint '{}'", ctx.spec.slug);
        emit_validation_finish(
            observer,
            ctx,
            validation_started,
            "router_load_failed",
            Some(&error),
        );
        return Err(Error::other(error).into());
    }

    let paths = RunArtifactPaths {
        tick_path: run_dir.join("tick_telemetry.txt"),
        latent_path: run_dir.join("latent_telemetry.csv"),
        manifest_path: run_dir.join("run_manifest.json"),
        summary_path: run_dir.join("summary.json"),
        run_dir,
        routing_csv_path,
    };

    // Metrics accumulator. Populated during the tick loop; stamped into
    // summary.json at every terminal status (completed / *_failed).
    let mut metrics = ExperimentMetrics::default();

    let target_neurons = model.projector_mut().input_neurons();
    let (prompt_embedding, prompt_embedding_source) =
        match prompt_embedding_for_validation(ctx.prompt_text, target_neurons) {
            Ok(result) => result,
            Err(error) => {
                let error_message = error.to_string();
                let finalizer = Finalizer {
                    observer,
                    ctx,
                    config: &config,
                    paths: &paths,
                    prompt_embedding_source: "unavailable",
                    saaq_rule,
                    started: validation_started,
                };
                finalizer.finish(
                    &model,
                    &metrics,
                    pending,
                    "prompt_embedding_failed",
                    Some(&error_message),
                )?;
                return Err(error);
            }
        };

    let finalizer = Finalizer {
        observer,
        ctx,
        config: &config,
        paths: &paths,
        prompt_embedding_source: &prompt_embedding_source,
        saaq_rule,
        started: validation_started,
    };

    finalizer.write_status(&model, &metrics, "preflight", None)?;

    if let Err(error) = model.prepare_gpu_temporal(&mut accelerator) {
        let error_message = error.to_string();
        finalizer.finish(
            &model,
            &metrics,
            pending,
            "gpu_setup_failed",
            Some(&error_message),
        )?;
        return Err(Box::new(error));
    }

    let mut tick_writer = BufWriter::new(File::create(&paths.tick_path)?);
    let mut latent_exporter = SnnLatentCsvExporter::create(&paths.latent_path)?;
    let mut calibrator = SnnDualLatentCalibrator::new(saaq_rule);
    let drive_gain = ctx.input_drive_gain;
    println!(
        "validation_start model_slug={} family={:?} architecture={} ticks={} repeat={}/{} routing_tensor={} synapse_source={} routing_mode={} projection_mode={} telemetry_source={} input_drive_gain={:.1}",
        ctx.spec.slug,
        model.router_family(),
        model.router_architecture(),
        ctx.ticks,
        ctx.repeat_idx + 1,
        ctx.repeat_count,
        model.routing_tensor_name(),
        model.synapse_source(),
        routing_mode_label(config.routing_mode),
        config.projection_mode.as_label(),
        ctx.resolved.source_label,
        drive_gain,
    );

    let mut elapsed_sum_us: u128 = 0;
    let mut elapsed_count: usize = 0;
    let run_result = (|| -> Result<(), Box<dyn std::error::Error>> {
        for tick in 0..ctx.ticks {
            let snap = telemetry_snapshot_for_tick(tick, ctx.resolved);
            let input_spikes: Vec<f32> = prompt_embedding
                .iter()
                .map(|value| value * drive_gain)
                .collect();

            // First/last timestamp bookkeeping. `telemetry_snapshot_for_tick`
            // rewrites timestamps to `tick + 1` for 1-to-1 CSV join but we
            // still want the summary to reflect the exact values emitted.
            if metrics.first_timestamp_ms.is_none() {
                metrics.first_timestamp_ms = Some(snap.timestamp_ms);
            }
            metrics.last_timestamp_ms = Some(snap.timestamp_ms);

            let started = Instant::now();
            let best_walker = model.tick_gpu_temporal(&mut accelerator, &input_spikes)?;
            let elapsed_us = started.elapsed().as_micros();
            elapsed_sum_us = elapsed_sum_us.saturating_add(elapsed_us);
            elapsed_count += 1;
            metrics.ticks_completed = elapsed_count;

            let spikes = accelerator.temporal_spikes_to_vec(target_neurons)?;
            let active_neurons: Vec<usize> = spikes
                .iter()
                .enumerate()
                .filter(|(_, value)| **value != 0)
                .map(|(idx, _)| idx)
                .collect();
            let potentials = accelerator
                .temporal_membrane_to_vec(target_neurons)?
                .into_iter()
                .map(|value| value.clamp(0.0, 1.0))
                .collect::<Vec<f32>>();
            let activity = FunnelActivity {
                ternary_events: [0; 4],
                input_spike_train: vec![active_neurons.clone()],
                spike_train: vec![active_neurons],
                potentials: potentials.clone(),
                iz_potentials: vec![0.0; 5],
            };
            let output = model.forward_activity(
                &activity.spike_train,
                &activity.potentials,
                &activity.iz_potentials,
            )?;
            let latent = calibrator.observe(&snap, &activity, &output)?;
            latent_exporter.write_row(&latent)?;
            metrics.latent_rows += 1;

            writeln!(
                tick_writer,
                "tick={} best_walker={} elapsed_us={} gpu_temp_c={:.3} gpu_power_w={:.3} cpu_tctl_c={:.3} cpu_package_power_w={:.3}",
                tick + 1,
                best_walker,
                elapsed_us,
                snap.gpu_temp_c,
                snap.gpu_power_w,
                snap.cpu_tctl_c,
                snap.cpu_package_power_w,
            )?;
        }

        latent_exporter.flush()?;
        tick_writer.flush()?;
        Ok(())
    })();

    // Finalize mean-tick metric (f64 microseconds). Safe for any
    // elapsed_count <= usize::MAX; `as f64` lossiness is acceptable here.
    if elapsed_count > 0 {
        metrics.mean_tick_elapsed_us = Some(elapsed_sum_us as f64 / elapsed_count as f64);
    }

    if let Err(error) = run_result {
        let error_message = error.to_string();
        let _ = latent_exporter.flush();
        let _ = tick_writer.flush();
        drop(latent_exporter);
        drop(tick_writer);
        finalizer.finish(
            &model,
            &metrics,
            pending,
            "tick_failed",
            Some(&error_message),
        )?;
        return Err(error);
    }

    finalizer.finish(&model, &metrics, pending, "completed", None)?;

    println!(
        "validation_complete model_slug={} repeat={}/{} run_dir={}",
        ctx.spec.slug,
        ctx.repeat_idx + 1,
        ctx.repeat_count,
        paths.run_dir.display()
    );

    drop(model);
    drop(accelerator);

    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn build_manifest(
    ctx: &RunContext<'_>,
    config: &corinth_canal::model::ModelConfig,
    model: &Model,
    run_dir: &std::path::Path,
    prompt_embedding_source: &str,
    saaq_rule: SaaqUpdateRule,
    validation_status: &'static str,
    error: Option<String>,
    generated_files: Vec<String>,
) -> ExperimentManifest {
    let telemetry_row_count = ctx.resolved.row_count();
    // `enabled` is the "did any tick read a looped row" predicate; `loops`
    // counts only *complete* extra passes beyond the first (`ticks == rows`
    // is one pass with zero wraparound, `ticks == 2*rows` is one wraparound,
    // a partial second pass is `enabled` with `loops == 0`). The math lives
    // in `WraparoundStats::compute` so hosted `--lib` CI covers it (RM-1449).
    let WraparoundStats {
        enabled: wraparound_enabled,
        loops: wraparound_loops,
    } = WraparoundStats::compute(ctx.ticks, telemetry_row_count);

    ExperimentManifest {
        run_id: ctx.run_id.clone(),
        run_tag: ctx.run_tag.map(|s| s.to_owned()),
        created_at: artifact_io::now_rfc3339_utc(),
        repo: "corinth-canal".to_owned(),
        // Same source Sentry/OTel use for `git_sha`; `None` only when it
        // resolved to the "unknown" sentinel (RM-1447).
        commit_sha: Some(observability::git_sha()).filter(|sha| sha != "unknown"),
        model_slug: ctx.spec.slug.clone(),
        model_family: format!("{:?}", model.router_family()),
        architecture: model.router_architecture().to_owned(),
        checkpoint_path: ctx.spec.path.clone(),
        checkpoint_format: config.checkpoint_format.as_str().to_owned(),
        routing_tensor_name: model.routing_tensor_name().to_owned(),
        synapse_source: model.synapse_source().to_owned(),
        prompt_embedding_source: prompt_embedding_source.to_owned(),
        prompt_profile: ctx.prompt_profile.to_owned(),
        prompt_text: Some(ctx.prompt_text.to_owned()),
        input_drive_gain: Some(ctx.input_drive_gain),
        ticks: ctx.ticks,
        saaq_rule: saaq_rule_label(saaq_rule).to_owned(),
        saaq_primary_rule: saaq_rule_label(saaq_rule).to_owned(),
        saaq_dual_emit: true,
        latent_firing_rate: Some(LatentFiringRateMetadata::legacy_tick_index(
            SNN_STEPS_PER_TICK,
        )),
        validation_status: validation_status.to_owned(),
        error,
        telemetry_source: ctx.resolved.source_label.clone(),
        telemetry_csv_path: ctx
            .resolved
            .csv_path
            .as_ref()
            .map(|path| path.to_string_lossy().into_owned()),
        telemetry_row_count,
        telemetry_rows_skipped: ctx.resolved.rows_skipped,
        wraparound_enabled,
        wraparound_loops,
        ticks_effective: ctx.ticks,
        run_dir: run_dir.to_string_lossy().into_owned(),
        output_root: ctx.output_root.to_string_lossy().into_owned(),
        repeat_idx: ctx.repeat_idx,
        repeat_count: ctx.repeat_count,
        routing_mode: Some(routing_mode_label(config.routing_mode).to_owned()),
        projection_mode: Some(config.projection_mode.as_label().to_owned()),
        lineup_declared_count: ctx.lineup_declared_count,
        lineup_resolved_count: ctx.lineup_resolved_count,
        generated_files,
    }
}

fn routing_mode_label(mode: corinth_canal::moe::RoutingMode) -> &'static str {
    use corinth_canal::moe::RoutingMode::*;
    match mode {
        StubUniform => "stub_uniform",
        DenseSim => "dense_sim",
        SpikingSim => "spiking_sim",
    }
}

fn write_manifest(
    manifest_path: &Path,
    manifest: ExperimentManifest,
) -> Result<(), Box<dyn std::error::Error>> {
    // temp-file + fsync + rename: a crash mid-write never leaves a
    // truncated manifest for summarize_local_saaq to trip over (RM-1447).
    warn_dir_sync(artifact_io::write_json_atomic(manifest_path, &manifest)?);
    Ok(())
}

/// A parent-directory fsync failure after a successful rename is a
/// durability warning, not a failed write; log it and carry on.
fn warn_dir_sync(outcome: artifact_io::AtomicWriteOutcome) {
    if let Some(warning) = outcome.dir_sync_warning {
        eprintln!("warning: {warning}");
    }
}

fn write_summary(
    summary_path: &std::path::Path,
    summary: &ExperimentSummary,
) -> Result<(), Box<dyn std::error::Error>> {
    warn_dir_sync(artifact_io::write_json_atomic(summary_path, summary)?);
    Ok(())
}

/// Convenience wrapper that builds + writes both `run_manifest.json` and
/// `summary.json`. Lives here (not in config.rs) because it pulls on
/// several run-local paths + live model state.
#[allow(clippy::too_many_arguments)]
fn write_manifest_and_summary(
    ctx: &RunContext<'_>,
    config: &corinth_canal::model::ModelConfig,
    model: &Model,
    run_dir: &std::path::Path,
    manifest_path: &Path,
    summary_path: &std::path::Path,
    tick_path: &std::path::Path,
    latent_path: &std::path::Path,
    prompt_embedding_source: &str,
    saaq_rule: SaaqUpdateRule,
    validation_status: &'static str,
    error: Option<String>,
    metrics: &ExperimentMetrics,
    generated_files: Vec<String>,
) -> Result<(), Box<dyn std::error::Error>> {
    write_manifest(
        manifest_path,
        build_manifest(
            ctx,
            config,
            model,
            run_dir,
            prompt_embedding_source,
            saaq_rule,
            validation_status,
            error,
            generated_files,
        ),
    )?;
    write_summary(
        summary_path,
        &build_summary(
            ctx,
            model.router_family(),
            config.projection_mode,
            run_dir,
            manifest_path,
            tick_path,
            latent_path,
            saaq_rule,
            validation_status,
            metrics,
        ),
    )?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn build_summary(
    ctx: &RunContext<'_>,
    model_family: corinth_canal::ModelFamily,
    projection_mode: corinth_canal::projector::ProjectionMode,
    run_dir: &std::path::Path,
    manifest_path: &std::path::Path,
    tick_path: &std::path::Path,
    latent_path: &std::path::Path,
    saaq_rule: SaaqUpdateRule,
    validation_status: &'static str,
    metrics: &ExperimentMetrics,
) -> ExperimentSummary {
    ExperimentSummary {
        run_id: ctx.run_id.clone(),
        run_tag: ctx.run_tag.map(|s| s.to_owned()),
        model_slug: ctx.spec.slug.clone(),
        model_family: format!("{model_family:?}"),
        telemetry_source: ctx.resolved.source_label.clone(),
        repeat_idx: ctx.repeat_idx,
        repeat_count: ctx.repeat_count,
        saaq_rule: saaq_rule_label(saaq_rule).to_owned(),
        projection_mode: Some(projection_mode.as_label().to_owned()),
        validation_status: validation_status.to_owned(),
        run_dir: run_dir.to_string_lossy().into_owned(),
        manifest_path: manifest_path.to_string_lossy().into_owned(),
        tick_telemetry_path: tick_path.to_string_lossy().into_owned(),
        latent_telemetry_path: latent_path.to_string_lossy().into_owned(),
        metrics: ExperimentMetrics {
            ticks_completed: metrics.ticks_completed,
            latent_rows: metrics.latent_rows,
            mean_tick_elapsed_us: metrics.mean_tick_elapsed_us,
            first_timestamp_ms: metrics.first_timestamp_ms,
            last_timestamp_ms: metrics.last_timestamp_ms,
            ..Default::default()
        },
        repeat_determinism: None,
    }
}

fn saaq_rule_label(rule: SaaqUpdateRule) -> &'static str {
    match rule {
        SaaqUpdateRule::LegacyV1_0 => "LegacyV1_0",
        SaaqUpdateRule::SaaqV1_5SqrtRate => "SaaqV1_5SqrtRate",
    }
}

/// Build a `PendingIndexRow` from the live model + run state. Mirrors the
/// shape of the CSV header and keeps paths that `apply_strict_repeat_check`
/// and `flush_index_csv` both need.
fn pending_row_from_state(
    ctx: &RunContext<'_>,
    model: &Model,
    run_dir: &Path,
    latent_path: &Path,
    summary_path: &Path,
    metrics: &ExperimentMetrics,
    validation_status: &'static str,
) -> PendingIndexRow {
    PendingIndexRow {
        run_id: ctx.run_id.clone(),
        run_tag: ctx.run_tag.map(|s| s.to_owned()),
        model_slug: ctx.spec.slug.clone(),
        model_family: format!("{:?}", model.router_family()),
        telemetry_source: ctx.resolved.source_label.clone(),
        repeat_idx: ctx.repeat_idx,
        repeat_count: ctx.repeat_count,
        saaq_rule: saaq_rule_label(ctx.saaq_rule),
        validation_status,
        run_dir: run_dir.to_string_lossy().into_owned(),
        ticks_completed: metrics.ticks_completed,
        latent_rows: metrics.latent_rows,
        mean_tick_elapsed_us: metrics.mean_tick_elapsed_us,
        latent_path: latent_path.to_path_buf(),
        summary_path: summary_path.to_path_buf(),
        repeat_determinism: None,
    }
}

/// Build the `generated_files` list stamped into `run_manifest.json`,
/// including only files that actually exist on disk at the moment of the
/// call. `manifest_path` and `summary_path` are added unconditionally:
/// they are about to be (or have just been) written by the calling
/// `write_manifest_and_summary`. Optional paths are filtered by
/// `Path::exists()` so failure-path manifests no longer claim files like
/// `tick_telemetry.txt` or `latent_telemetry.csv` when those terminal
/// statuses (`prompt_embedding_failed`, `gpu_setup_failed`) bail out
/// before the corresponding writers are opened.
fn collect_generated_files(
    manifest_path: &Path,
    summary_path: &Path,
    optional_paths: &[&Path],
) -> Vec<String> {
    let mut files = Vec::with_capacity(2 + optional_paths.len());
    files.push(
        manifest_path
            .file_name()
            .unwrap()
            .to_string_lossy()
            .into_owned(),
    );
    files.push(
        summary_path
            .file_name()
            .unwrap()
            .to_string_lossy()
            .into_owned(),
    );
    for path in optional_paths {
        if path.exists() {
            files.push(path.file_name().unwrap().to_string_lossy().into_owned());
        }
    }
    files
}

const INDEX_CSV_HEADER: &str = "run_id,run_tag,model_slug,model_family,telemetry_source,repeat_idx,repeat_count,saaq_rule,validation_status,run_dir,ticks_completed,latent_rows,mean_tick_elapsed_us,repeat_determinism";

/// Append every buffered row to `<output_root>/index.csv`. The file is
/// opened once per `main()` invocation with `append(true)`; if it's empty
/// (new file or zero-byte), the header is emitted first.
///
/// If an existing `index.csv` has a header that does not match the current
/// `INDEX_CSV_HEADER` (e.g. left over from a prior schema), it is rotated
/// out of the way to `index.csv.legacy-<unix_ts>` so new rows never get
/// appended under a stale, mismatched header. The legacy file is preserved
/// untouched for offline migration.
fn flush_index_csv(
    output_root: &Path,
    rows: &[PendingIndexRow],
) -> Result<(), Box<dyn std::error::Error>> {
    if rows.is_empty() {
        return Ok(());
    }
    fs::create_dir_all(output_root)?;
    let path = output_root.join("index.csv");
    let needs_header = ensure_index_header_compatible(&path)?;
    let file = OpenOptions::new().create(true).append(true).open(&path)?;
    let mut writer = BufWriter::new(file);
    if needs_header {
        writeln!(writer, "{INDEX_CSV_HEADER}")?;
    }
    for row in rows {
        writeln!(writer, "{}", format_index_row(row))?;
    }
    writer.flush()?;
    Ok(())
}

/// Inspect `path` to decide whether `flush_index_csv` should write a fresh
/// header. Returns `Ok(true)` for missing / empty files and for files whose
/// existing header matches the current schema slot-for-slot. Returns
/// `Ok(true)` after rotating a schema-mismatched file out of the way to
/// `index.csv.legacy-<unix_ts>`. Returns `Ok(false)` only when the existing
/// file already has the correct header and rows can be appended safely.
fn ensure_index_header_compatible(path: &Path) -> Result<bool, Box<dyn std::error::Error>> {
    let file = match File::open(path) {
        Ok(f) => f,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(true),
        Err(err) => return Err(err.into()),
    };
    let mut first_line = String::new();
    BufReader::new(file).read_line(&mut first_line)?;
    let trimmed = first_line.trim_end_matches(['\r', '\n']);
    if trimmed.is_empty() {
        return Ok(true);
    }
    if trimmed == INDEX_CSV_HEADER {
        return Ok(false);
    }
    let suffix = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let backup = path.with_file_name(format!("index.csv.legacy-{suffix}"));
    fs::rename(path, &backup)?;
    eprintln!(
        "saaq_latent_calibration: rotated incompatible index.csv schema -> {}",
        backup.display()
    );
    Ok(true)
}

fn format_index_row(row: &PendingIndexRow) -> String {
    let mean_us = row
        .mean_tick_elapsed_us
        .map(|v| format!("{v:.3}"))
        .unwrap_or_default();
    let tag = row.run_tag.as_deref().unwrap_or("");
    let determinism = row.repeat_determinism.unwrap_or("");
    let fields = [
        csv_escape(&row.run_id),
        csv_escape(tag),
        csv_escape(&row.model_slug),
        csv_escape(&row.model_family),
        csv_escape(&row.telemetry_source),
        row.repeat_idx.to_string(),
        row.repeat_count.to_string(),
        csv_escape(row.saaq_rule),
        csv_escape(row.validation_status),
        csv_escape(&row.run_dir),
        row.ticks_completed.to_string(),
        row.latent_rows.to_string(),
        mean_us,
        csv_escape(determinism),
    ];
    fields.join(",")
}

/// Minimal RFC-4180-style escaping: wrap in double quotes iff the field
/// contains a comma, quote, CR, or LF, and double any embedded quotes.
fn csv_escape(s: &str) -> String {
    if s.bytes().any(|b| matches!(b, b',' | b'"' | b'\r' | b'\n')) {
        let mut out = String::with_capacity(s.len() + 2);
        out.push('"');
        for ch in s.chars() {
            if ch == '"' {
                out.push_str("\"\"");
            } else {
                out.push(ch);
            }
        }
        out.push('"');
        out
    } else {
        s.to_owned()
    }
}

/// Strict-repeat verdict pass. Groups rows by
/// `(model_slug, telemetry_source, saaq_rule)` and compares
/// each repeat `k >= 1`'s `latent_telemetry.csv` to repeat `0`'s byte-wise.
///
/// Only rows with `validation_status == "completed"` participate — partial
/// / failed runs can't meaningfully claim determinism. Groups with fewer
/// than two completed repeats are skipped silently (they can't mismatch).
///
/// Side effects:
///   - Stamps `repeat_determinism` on every participating row in-place.
///   - Rewrites each participating row's `summary.json` with the verdict.
///
/// Returns `true` if any mismatch was recorded.
fn apply_strict_repeat_check(
    rows: &mut [PendingIndexRow],
) -> Result<bool, Box<dyn std::error::Error>> {
    type GroupKey = (String, String, &'static str);
    let mut groups: BTreeMap<GroupKey, Vec<usize>> = BTreeMap::new();
    for (idx, row) in rows.iter().enumerate() {
        if row.validation_status != "completed" {
            continue;
        }
        let key = (
            row.model_slug.clone(),
            row.telemetry_source.clone(),
            row.saaq_rule,
        );
        groups.entry(key).or_default().push(idx);
    }

    let mut any_mismatch = false;
    for (_, indices) in groups {
        if indices.len() < 2 {
            continue;
        }
        // Order repeats by repeat_idx so we always compare against the
        // canonical repeat 0.
        let mut sorted = indices.clone();
        sorted.sort_by_key(|i| rows[*i].repeat_idx);
        let baseline_idx = sorted[0];
        let baseline_bytes = fs::read(&rows[baseline_idx].latent_path)?;

        let mut group_mismatch = false;
        for &i in sorted.iter().skip(1) {
            let candidate_bytes = fs::read(&rows[i].latent_path)?;
            if candidate_bytes != baseline_bytes {
                rows[i].repeat_determinism = Some("mismatch");
                rewrite_summary_determinism(&rows[i].summary_path, "mismatch")?;
                group_mismatch = true;
                any_mismatch = true;
            }
        }
        if group_mismatch {
            // Mark baseline as mismatch too so the group has a single verdict.
            rows[baseline_idx].repeat_determinism = Some("mismatch");
            rewrite_summary_determinism(&rows[baseline_idx].summary_path, "mismatch")?;
        } else {
            for &i in &sorted {
                rows[i].repeat_determinism = Some("matched");
                rewrite_summary_determinism(&rows[i].summary_path, "matched")?;
            }
        }
    }
    Ok(any_mismatch)
}

/// Rewrite `summary.json` in place to stamp `repeat_determinism`. We load
/// the JSON, mutate one field, and write it back pretty-printed. This is
/// the only rewrite path in the whole runner and only fires when
/// strict-repeat check is active and produced a verdict.
fn rewrite_summary_determinism(
    summary_path: &Path,
    verdict: &'static str,
) -> Result<(), Box<dyn std::error::Error>> {
    let raw = fs::read_to_string(summary_path)?;
    let mut value: serde_json::Value = serde_json::from_str(&raw)?;
    if let Some(obj) = value.as_object_mut() {
        obj.insert(
            "repeat_determinism".to_owned(),
            serde_json::Value::String(verdict.to_owned()),
        );
    }
    warn_dir_sync(artifact_io::write_json_atomic(summary_path, &value)?);
    Ok(())
}

fn build_run_id(prompt_profile: &str, repeat_idx: usize, run_tag: Option<&str>) -> String {
    let timestamp = format_local_timestamp_compact();
    match run_tag {
        Some(tag) if !tag.is_empty() => {
            format!("{timestamp}_{prompt_profile}_r{repeat_idx}_{tag}")
        }
        _ => format!("{timestamp}_{prompt_profile}_r{repeat_idx}"),
    }
}

/// Keep only `[A-Za-z0-9._-]` from the raw tag; any other character becomes
/// `_`. Runs of `_` are collapsed so the result never produces the visual
/// `__` join with the preceding `r<idx>_`. Empty / whitespace-only -> `""`.
fn sanitize_run_tag(raw: &str) -> String {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return String::new();
    }
    let mut out = String::with_capacity(trimmed.len());
    let mut last_was_underscore = false;
    for ch in trimmed.chars() {
        let ok = ch.is_ascii_alphanumeric() || matches!(ch, '.' | '_' | '-');
        let c = if ok { ch } else { '_' };
        if c == '_' {
            if !last_was_underscore {
                out.push('_');
            }
            last_was_underscore = true;
        } else {
            out.push(c);
            last_was_underscore = false;
        }
    }
    // Trim leading/trailing underscores introduced by sanitization so we
    // never append `_r0__tag` or `_r0_tag_`.
    out.trim_matches('_').to_owned()
}

fn build_run_dir(ctx: &RunContext<'_>) -> Result<PathBuf, Box<dyn std::error::Error>> {
    Ok(ctx
        .output_root
        .join(&ctx.spec.slug)
        .join(&ctx.resolved.source_label)
        .join(&ctx.run_id))
}

/// Return a compact UTC timestamp `YYYYMMDDTHHMMSS` suitable for sortable
/// directory naming. Shares the civil-date breakdown with
/// `artifact_io::now_rfc3339_utc`, which stamps `created_at`.
fn format_local_timestamp_compact() -> String {
    use std::time::{SystemTime, UNIX_EPOCH};

    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);

    let (year, month, day, hour, minute, second) = artifact_io::civil_from_unix_secs(secs as i64);
    format!("{year:04}{month:02}{day:02}T{hour:02}{minute:02}{second:02}")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gpu_validation_manifest_records_single_step_legacy_scale() {
        let spec = ValidationModelSpec {
            slug: "stub_olmoe".to_owned(),
            family: None,
            path: String::new(),
            routing_mode: None,
        };
        let resolved = support::resolve_telemetry_from(TelemetrySource::Synthetic, PathBuf::new());
        let ctx = RunContext {
            spec: &spec,
            prompt_profile: "test",
            prompt_text: "test",
            ticks: 1,
            repeat_idx: 0,
            repeat_count: 1,
            resolved: &resolved,
            run_id: "test".to_owned(),
            output_root: PathBuf::new(),
            model_family_override: None,
            routing_mode_override: None,
            projection_mode_override: None,
            saaq_rule: SaaqUpdateRule::SaaqV1_5SqrtRate,
            run_tag: None,
            lineup_declared_count: None,
            lineup_resolved_count: None,
            input_drive_gain: 32.0,
        };
        // Model construction with an empty path uses a synthetic router and
        // does not open a checkpoint or initialize a GPU.
        let config = default_spiking_model_config(spec.path.clone(), SNN_STEPS_PER_TICK);
        let model = Model::new(config.clone()).expect("model without a checkpoint");
        let manifest = build_manifest(
            &ctx,
            &config,
            &model,
            Path::new("test"),
            "test",
            ctx.saaq_rule,
            "completed",
            None,
            Vec::new(),
        );
        let json = serde_json::to_value(manifest).expect("serialize GPU validation manifest");
        assert_eq!(
            json["latent_firing_rate"],
            serde_json::json!({
                "time_basis": "synthetic_tick_index",
                "nominal_tick_ms": 1,
                "snn_steps_per_tick": 1,
                "aggregation": "sum_hidden_spikes_over_steps"
            })
        );
    }
}
