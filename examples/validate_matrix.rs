// SPDX-License-Identifier: Apache-2.0 OR MIT
//! Validate a SAAQ run matrix TOML file.
//!
//! Usage:
//!   cargo run --example validate_matrix --no-default-features -- <path/to/matrix.toml>
//!
//! Validates the matrix as a plan (declared budgets, explicit policies,
//! known families, Grok-1 readiness gate). `max_runtime_minutes` and
//! `max_disk_gib` are declared budgets only; no runner enforces them.
//!
//! Exits with code 0 on success, 1 on validation failure.

#[path = "support/matrix_cli.rs"]
mod matrix_cli;

use std::env;
use std::process::ExitCode;

fn main() -> ExitCode {
    // The executable name is discarded. The remaining argument is a plan path.
    let args: Vec<_> = env::args().skip(1).collect(); // nosemgrep: rust.lang.security.args.args
    let [path] = args.as_slice() else {
        eprintln!("Usage: validate_matrix <path/to/matrix.toml>");
        return ExitCode::FAILURE;
    };
    matrix_cli::report(validate(path))
}

fn validate(path: &str) -> Result<String, String> {
    let matrix = matrix_cli::load_plan(path)?;
    let mut summary = matrix_cli::summary(&matrix);
    for run in matrix.runs {
        if let Some(reason) = run.skip_reason {
            summary.push_str(&format!("\n    - {}: {reason}", run.run_id));
        }
    }
    Ok(summary)
}
