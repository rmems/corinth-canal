// SPDX-License-Identifier: Apache-2.0 OR MIT
//! CSV replay example: ingest canonical telemetry CSV into Model.
//!
//! Canonical CSV format: timestamp_ms,gpu_temp_c,gpu_power_w,cpu_tctl_c,cpu_package_power_w

mod support;

use support::RunConfig;
use support::default_spiking_model_config;
use support::observability::{self, CommandObserver, SafeDiagnosticData};
use support::telemetry_csv::{TELEMETRY_CSV_HEADER, parse_telemetry_row};

use corinth_canal::{
    EMBEDDING_DIM, FUNNEL_HIDDEN_NEURONS, HybridError, TelemetryFunnel, model::Model,
};

const TELEMETRY_THRESHOLDS: [f32; 4] = [1.0, 5.0, 1.0, 5.0];

fn main() -> corinth_canal::Result<()> {
    let _ = dotenvy::from_filename(".env.local");

    // Validate args before initializing Sentry/observer so usage errors exit cleanly.
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 2 {
        eprintln!("Usage: cargo run --example csv_replay <telemetry.csv>");
        eprintln!("CSV format: {TELEMETRY_CSV_HEADER}");
        std::process::exit(1);
    }

    let _sentry_guard = observability::init_sentry("csv_replay");
    let observer = observability::start_command("csv_replay");
    let result = run(&observer, &args);
    observer.finish(&result, SafeDiagnosticData::default());
    result
}

fn run(observer: &CommandObserver, args: &[String]) -> corinth_canal::Result<()> {
    let csv_path = &args[1];
    let run_cfg = RunConfig::from_env();
    observer.annotate(SafeDiagnosticData {
        model_slug: run_cfg.checkpoint_slug.as_deref(),
        telemetry_source: Some("csv"),
        ..Default::default()
    });

    let cfg = default_spiking_model_config(run_cfg.checkpoint_path, 20);
    let mut funnel = TelemetryFunnel::new(TELEMETRY_THRESHOLDS, cfg.snn_steps);
    let mut model = Model::new_with_projector_neurons(cfg, FUNNEL_HIDDEN_NEURONS)?;
    let csv_content = std::fs::read_to_string(csv_path)?;
    let mut lines = csv_content.lines();
    let header = lines
        .next()
        .ok_or_else(|| HybridError::InvalidConfig("empty CSV file".to_owned()))?
        .trim();
    validate_header(header)?;
    process_rows(&mut model, &mut funnel, lines)
}

fn validate_header(header: &str) -> corinth_canal::Result<()> {
    if header != TELEMETRY_CSV_HEADER {
        return Err(HybridError::InvalidConfig(format!(
            "invalid CSV header: expected '{TELEMETRY_CSV_HEADER}', got '{header}'"
        )));
    }
    Ok(())
}

fn process_rows(
    model: &mut Model,
    funnel: &mut TelemetryFunnel,
    lines: std::str::Lines<'_>,
) -> corinth_canal::Result<()> {
    let mut total_loss = 0.0_f32;
    let mut rows_processed = 0_usize;
    let mut rows_skipped = 0_usize;
    let mut total_input_spikes = 0_usize;
    let mut total_hidden_spikes = 0_usize;

    for (idx, line) in lines.map(str::trim).enumerate() {
        let Some(snap) = parse_telemetry_row(line) else {
            rows_skipped += 1;
            if !line.is_empty() {
                let row = idx + 2;
                match line.split(',').count() {
                    5 => eprintln!("Skipping malformed row {row}: parse/finite check failed"),
                    count => {
                        eprintln!("Skipping malformed row {row}: expected 5 columns, got {count}")
                    }
                }
            }
            continue;
        };
        let activity = funnel.encode_snapshot(&snap);
        let output = model.forward_activity(
            &activity.spike_train,
            &activity.potentials,
            &activity.iz_potentials,
        )?;
        let input_spikes = activity
            .input_spike_train
            .iter()
            .map(Vec::len)
            .sum::<usize>();
        let hidden_spikes = activity.spike_train.iter().map(Vec::len).sum::<usize>();
        // Replay measures MSE against an all-zero target of EMBEDDING_DIM.
        let embedding = &output.embedding[..output.embedding.len().min(EMBEDDING_DIM)];
        let loss = embedding.iter().map(|x| x * x).sum::<f32>() / embedding.len().max(1) as f32;
        total_loss += loss;
        rows_processed += 1;
        total_input_spikes += input_spikes;
        total_hidden_spikes += hidden_spikes;
        if rows_processed.is_multiple_of(100) || rows_processed <= 5 {
            println!(
                "step={:>4} gpu_temp={:5.1}C gpu_power={:6.1}W cpu_temp={:5.1}C ternary={:?} input_spikes={:>3} hidden_spikes={:>4} loss={:.6}",
                rows_processed,
                snap.gpu_temp_c,
                snap.gpu_power_w,
                snap.cpu_tctl_c,
                activity.ternary_events,
                input_spikes,
                hidden_spikes,
                loss
            );
        }
    }
    print_summary(
        rows_processed,
        rows_skipped,
        total_loss,
        total_input_spikes,
        total_hidden_spikes,
        model,
    );
    Ok(())
}

fn print_summary(
    rows_processed: usize,
    rows_skipped: usize,
    total_loss: f32,
    total_input_spikes: usize,
    total_hidden_spikes: usize,
    model: &Model,
) {
    let avg_loss = if rows_processed > 0 {
        total_loss / rows_processed as f32
    } else {
        0.0
    };
    println!("\n=== Replay Summary ===");
    println!("rows_processed={}", rows_processed);
    println!("rows_skipped={}", rows_skipped);
    println!("avg_loss={:.6}", avg_loss);
    println!(
        "avg_input_spikes_per_row={:.3}",
        if rows_processed > 0 {
            total_input_spikes as f32 / rows_processed as f32
        } else {
            0.0
        }
    );
    println!(
        "avg_hidden_spikes_per_row={:.3}",
        if rows_processed > 0 {
            total_hidden_spikes as f32 / rows_processed as f32
        } else {
            0.0
        }
    );
    println!("global_step={}", model.global_step());
    println!("router_loaded={}", model.router_loaded());
}
