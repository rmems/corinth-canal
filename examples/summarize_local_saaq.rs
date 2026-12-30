// SPDX-License-Identifier: Apache-2.0 OR MIT
//! Summarize SAAQ run artifacts for a sprint-level report.
//!
//! Usage:
//!   cargo run --example summarize_local_saaq -- <runs-dir>
//!
//! Recursively reads all `run_manifest.json` / `summary.json` files under
//! `<runs-dir>` and emits a markdown summary table to stdout.

use corinth_canal::{ExperimentManifest, experiment::artifact_io};
use std::env;
use std::fs;
use std::path::Path;

fn classify_status(validation: String) -> String {
    match validation.as_str() {
        "completed" | "ok" => "ok".into(),
        "error" | "manifest_unreadable" => "error".into(),
        _ if validation.ends_with("_failed") => "error".into(),
        _ => validation,
    }
}

fn collect_run_summaries(runs_dir: &Path, entries: &mut Vec<RunSummary>) {
    let subdirs = match fs::read_dir(runs_dir) {
        Ok(subdirs) => subdirs,
        Err(error) => {
            // A directory that denies traversal is an error row, not a
            // silent skip: the report must not exit cleanly over data it
            // could not read.
            eprintln!(
                "error: unreadable directory {}: {error}",
                runs_dir.display()
            );
            entries.push(RunSummary::unreadable(runs_dir));
            return;
        }
    };
    for entry in subdirs {
        let path = match entry {
            Ok(entry) => entry.path(),
            Err(error) => {
                eprintln!("error: unreadable entry in {}: {error}", runs_dir.display());
                entries.push(RunSummary::unreadable(runs_dir));
                continue;
            }
        };
        if !path.is_dir() {
            continue;
        }

        let manifest_path = path.join("run_manifest.json");

        match manifest_path.try_exists() {
            Err(error) => {
                // A stat failure (e.g. permission denied) means the run may
                // hold a manifest we cannot see — an error row, not a skip.
                eprintln!("error: cannot stat {}: {error}", manifest_path.display());
                entries.push(RunSummary::unreadable(&path));
            }
            Ok(false) => collect_run_summaries(&path, entries),
            Ok(true) => {
                let mut summary = RunSummary::unreadable(&path);
                match artifact_io::read_json::<ExperimentManifest>(&manifest_path) {
                    Ok(manifest) => {
                        summary.model_slug = manifest.model_slug;
                        summary.model_family = manifest.model_family;
                        summary.ticks = manifest.ticks;
                        summary.status = classify_status(manifest.validation_status);
                        summary.manifest_unreadable = false;
                    }
                    Err(error) => eprintln!("error: unreadable run_manifest.json: {error}"),
                }
                summary.has_summary = path.join("summary.json").exists();
                summary.has_telemetry = path.join("tick_telemetry.txt").exists()
                    || path.join("latent_telemetry.csv").exists();
                entries.push(summary);
            }
        }
    }
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() != 2 {
        eprintln!("Usage: summarize_local_saaq <runs-dir>");
        std::process::exit(1);
    }

    let runs_dir = Path::new(&args[1]);
    if !runs_dir.is_dir() {
        eprintln!("Error: '{}' is not a directory", runs_dir.display());
        std::process::exit(1);
    }

    std::process::exit(run(runs_dir));
}

/// Emit the report for `runs_dir`. Returns the process exit status: `0`
/// when every readable run resolved, `2` when any directory, entry or
/// manifest could not be read.
fn run(runs_dir: &Path) -> i32 {
    let mut entries: Vec<RunSummary> = Vec::new();
    collect_run_summaries(runs_dir, &mut entries);

    if entries.is_empty() {
        println!("No run directories found under `{}`.", runs_dir.display());
        return 0;
    }

    println!("# SAAQ Sprint Summary");
    println!();
    println!("**Runs directory:** `{}`", runs_dir.display());
    println!("**Total runs:** {}", entries.len());
    println!();

    let ok_count = entries.iter().filter(|e| e.status == "ok").count();
    let err_count = entries.iter().filter(|e| e.status == "error").count();
    let missing_count = entries.iter().filter(|e| e.status == "missing").count();
    let other_count = entries.len() - ok_count - err_count - missing_count;

    println!("| Status | Count |");
    println!("|--------|-------|");
    println!("| ok | {} |", ok_count);
    println!("| error | {} |", err_count);
    println!("| missing | {} |", missing_count);
    if other_count > 0 {
        println!("| other | {} |", other_count);
    }
    println!();

    println!("| Run ID | Model | Family | Ticks | Status | Manifest | Summary | Telemetry |");
    println!("|--------|-------|--------|-------|--------|----------|---------|-----------|");
    for e in &entries {
        println!(
            "| {} | {} | {} | {} | {} | yes | {} | {} |",
            e.run_id,
            e.model_slug,
            e.model_family,
            e.ticks,
            e.status,
            if e.has_summary { "yes" } else { "no" },
            if e.has_telemetry { "yes" } else { "no" },
        );
    }

    let unreadable = entries.iter().filter(|e| e.manifest_unreadable).count();
    if unreadable > 0 {
        eprintln!(
            "error: {unreadable} run_manifest.json file(s) could not be read; see messages above"
        );
        return 2;
    }
    0
}

impl RunSummary {
    /// Error row for a directory or manifest that could not be read at all.
    /// `manifest_unreadable` is what drives the exit-2 path.
    fn unreadable(path: &Path) -> Self {
        RunSummary {
            run_id: path
                .file_name()
                .unwrap_or_default()
                .to_string_lossy()
                .into_owned(),
            manifest_unreadable: true,
            model_slug: "?".into(),
            model_family: "?".into(),
            ticks: 0,
            status: "error".into(),
            has_summary: false,
            has_telemetry: false,
        }
    }
}

struct RunSummary {
    run_id: String,
    manifest_unreadable: bool,
    model_slug: String,
    model_family: String,
    ticks: usize,
    status: String,
    has_summary: bool,
    has_telemetry: bool,
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn temp_runs_dir(tag: &str) -> PathBuf {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("target")
            .join("summarize-local-saaq-tests")
            .join(format!("{tag}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn unreadable_manifest_exits_2() {
        let dir = temp_runs_dir("bad-manifest");
        let run_dir = dir.join("run-1");
        fs::create_dir_all(&run_dir).unwrap();
        fs::write(run_dir.join("run_manifest.json"), b"{not json").unwrap();
        assert_eq!(run(&dir), 2);
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn clean_runs_dir_exits_0() {
        let dir = temp_runs_dir("clean");
        fs::create_dir_all(dir.join("run-1")).unwrap();
        // No manifests anywhere: an empty report, not an error.
        assert_eq!(run(&dir), 0);
        fs::remove_dir_all(&dir).unwrap();
    }
}
