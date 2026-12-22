// SPDX-License-Identifier: Apache-2.0 OR MIT
//! Shared plan checks and output for the two matrix validators.

use corinth_canal::RunMatrix;
use std::fs;
use std::process::ExitCode;

pub fn load_plan(path: &str) -> Result<RunMatrix, String> {
    let contents = fs::read_to_string(path).map_err(|e| format!("Error reading '{path}': {e}"))?;
    let matrix: RunMatrix =
        toml::from_str(&contents).map_err(|e| format!("Error parsing '{path}': {e}"))?;
    println!("Loaded {} run(s) from '{path}'", matrix.runs.len());
    matrix
        .validate()
        .map_err(|e| format!("Validation failed: {e}"))?;
    Ok(matrix)
}

pub fn summary(matrix: &RunMatrix) -> String {
    let enabled = matrix
        .runs
        .iter()
        .filter(|r| r.skip_reason.is_none())
        .count();
    let skipped = matrix.runs.len() - enabled;
    format!("Validation passed.\n  Enabled runs: {enabled}\n  Skipped runs: {skipped}")
}

pub fn report(result: Result<String, String>) -> ExitCode {
    match result {
        Ok(output) => {
            println!("{output}");
            ExitCode::SUCCESS
        }
        Err(error) => {
            eprintln!("{error}");
            ExitCode::FAILURE
        }
    }
}
