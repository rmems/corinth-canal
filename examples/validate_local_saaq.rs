// SPDX-License-Identifier: Apache-2.0 OR MIT
//! Dry-run validation for the local SAAQ experiment matrix.
//!
//! Usage:
//!   cargo run --example validate_local_saaq --no-default-features -- <matrix.toml> [--check-paths]
//!   cargo run --example validate_local_saaq --no-default-features -- --count-usable-rows <telemetry.csv>
//!
//! `just saaq-campaign` reads the count from stdout. Use the replay loader
//! so malformed and non-finite rows are skipped exactly as in the runner.
//!
//! Matrix mode checks the plan, formats and policies. `--check-paths` also
//! checks local inputs and rejects an existing `<output_root>/<run_id>`.
//! This guards fresh sweeps only. The runner uses timestamped directories.
//! Runtime and disk budgets are declarations, with no enforcement here.
//! Both modes exit 0 on success and 1 on failure.

#[path = "support/matrix_cli.rs"]
mod matrix_cli;
#[allow(
    dead_code,
    reason = "Only the CSV reader is needed here. Calibration uses the replay helpers."
)]
#[path = "support/telemetry_csv.rs"]
mod telemetry_csv;

use corinth_canal::RunEntry;
use std::env;
use std::path::Path;
use std::process::ExitCode;

fn main() -> ExitCode {
    // User-supplied paths and flags are inputs to validation.
    let args: Vec<_> = env::args().skip(1).collect(); // nosemgrep: rust.lang.security.args.args
    matrix_cli::report(run(&args))
}

pub(crate) fn run(args: &[String]) -> Result<String, String> {
    match args.first().map(String::as_str) {
        Some("--count-usable-rows") => {
            let path = args
                .get(1)
                .ok_or("Usage: validate_local_saaq --count-usable-rows <telemetry.csv>")?;
            let rows = telemetry_csv::load_csv_telemetry_rows(Path::new(path))
                .map_err(|e| format!("Error: {e}"))?;
            Ok(rows.len().to_string())
        }
        Some(path) => validate_local(path, args.iter().any(|arg| arg == "--check-paths")),
        None => Err("Usage: validate_local_saaq <matrix.toml> [--check-paths]".into()),
    }
}

fn validate_local(path: &str, check_paths: bool) -> Result<String, String> {
    let matrix = matrix_cli::load_plan(path)?;
    let mut errors = Vec::new();
    for run in matrix.runs.iter().filter(|r| r.skip_reason.is_none()) {
        check_fields(run, &mut errors);
        if check_paths {
            check_local_paths(run, &mut errors);
        }
    }

    if errors.is_empty() {
        Ok(matrix_cli::summary(&matrix))
    } else {
        Err(format!(
            "Validation failed with {} error(s):\n  - {}",
            errors.len(),
            errors.join("\n  - ")
        ))
    }
}

fn check_fields(run: &RunEntry, errors: &mut Vec<String>) {
    const FORMATS: &[&str] = &["gguf", "safetensors", "custom_artifact"];
    const POLICIES: &[&str] = &["protect", "quantize", "drop"];
    for (field, value, allowed) in [
        ("source_format", &run.source_format, FORMATS),
        ("router_policy", &run.router_policy, POLICIES),
        ("norm_policy", &run.norm_policy, POLICIES),
    ] {
        if !allowed.contains(&value.as_str()) {
            errors.push(format!(
                "run '{}': invalid {field} '{value}' (expected {})",
                run.run_id,
                allowed.join("|")
            ));
        }
    }
}

// Expand only the leading $NAME, keeping the original path suffix verbatim.
fn resolve_env_path(raw: &str) -> Result<String, &str> {
    let Some(rest) = raw.strip_prefix('$') else {
        return Ok(raw.to_owned());
    };
    let (name, suffix) = rest.split_at(rest.find('/').unwrap_or(rest.len()));
    env::var(name).map(|base| base + suffix).map_err(|_| name)
}

fn check_local_paths(run: &RunEntry, errors: &mut Vec<String>) {
    let id = &run.run_id;
    let model = &run.model_id_or_path;
    match resolve_env_path(model) {
        Err(name) => errors.push(format!(
            "run '{id}': env var '{name}' not set (from model_id_or_path '{model}')"
        )),
        Ok(path) if run.source_format != "custom_artifact" && !Path::new(&path).exists() => {
            errors.push(format!(
                "run '{id}': model path not found: {path} (resolved from '{model}')"
            ));
        }
        _ => {}
    }

    // An unset output root cannot collide with a previous run.
    let Ok(root) = resolve_env_path(&run.output_root) else {
        return;
    };
    let root = Path::new(&root);
    let dir = root.join(id);
    if root.exists() && dir.exists() {
        errors.push(format!(
            "run '{id}': output directory already exists (anti-clobber; this validator does not resume runs — clear or rename it): {}",
            dir.display()
        ));
    }
}
