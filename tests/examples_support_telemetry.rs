// SPDX-License-Identifier: Apache-2.0 OR MIT
//! Include the CLI so its replay loader's own tests also run in CPU-only builds.
#[allow(dead_code)]
#[path = "../examples/validate_local_saaq.rs"]
mod validator;

use std::fs;
use std::path::Path;

fn fixture(name: &str, contents: &str) -> String {
    let path =
        Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("{name}-{}", std::process::id()));
    fs::write(&path, contents).unwrap();
    path.to_str().unwrap().to_owned()
}

#[test]
fn campaign_receives_only_the_usable_row_count() {
    let csv = fixture(
        "rows",
        "timestamp_ms,gpu_temp_c,gpu_power_w,cpu_tctl_c,cpu_package_power_w\n\
         1,20,30,40,50\n2,1e39,30,40,50\nbad\n3,21,31,41,51\n",
    );
    // The campaign invokes this CPU-only command even on CUDA hosts.
    // Check its exit status and exact stdout, including the final newline.
    let count = || {
        std::process::Command::new(env!("CARGO"))
            .args([
                "run",
                "--locked",
                "--offline",
                "--quiet",
                "--no-default-features",
                "--example",
                "validate_local_saaq",
                "--",
                "--count-usable-rows",
                &csv,
            ])
            .output()
            .expect("launch validate_local_saaq")
    };
    let valid = count();
    assert_eq!(
        valid.status.code(),
        Some(0),
        "{}",
        String::from_utf8_lossy(&valid.stderr)
    );
    assert_eq!(valid.stdout, b"2\n");
    // An invalid UTF-8 body must not mask the schema error during preflight.
    fs::write(&csv, b"wrong header\n\xff").unwrap();
    let invalid = count();
    assert_eq!(invalid.status.code(), Some(1));
    assert!(invalid.stdout.is_empty());
    assert!(String::from_utf8_lossy(&invalid.stderr).contains("header mismatch"));
    fs::write(
        &csv,
        b"timestamp_ms,gpu_temp_c,gpu_power_w,cpu_tctl_c,cpu_package_power_w\r\n1,20,30,40,50\n\xff",
    )
    .unwrap();
    let unreadable = count();
    assert_eq!(unreadable.status.code(), Some(1));
    assert!(unreadable.stdout.is_empty());
    assert!(String::from_utf8_lossy(&unreadable.stderr).contains("could not be read"));
    fs::remove_file(csv).unwrap();
}

#[test]
fn matrix_checks_only_enabled_runs_and_preserves_error_order() {
    let mut matrix: corinth_canal::RunMatrix =
        toml::from_str(include_str!("../experiments/vultr-2026-05-28/matrix.toml")).unwrap();
    matrix.runs.retain(|run| run.skip_reason.is_none());
    matrix.runs.truncate(1);
    let run = &mut matrix.runs[0];
    run.run_id = format!("existing-output-{}", std::process::id());
    run.output_root = env!("CARGO_TARGET_TMPDIR").into();
    run.model_id_or_path = "$CARGO_MANIFEST_DIR/Cargo.toml".into();
    let existing_output = Path::new(&run.output_root).join(&run.run_id);
    fs::create_dir_all(&existing_output).unwrap();
    let run_id = run.run_id.clone();
    let mut skipped = run.clone();
    skipped.run_id = "skipped".into();
    skipped.skip_reason = Some("offline".into());
    skipped.router_policy = "invalid".into();
    matrix.runs.push(skipped);

    let args = [
        fixture("plan", &toml::to_string(&matrix).unwrap()),
        "--check-paths".into(),
    ];
    assert_eq!(
        validator::run(&args[..1]).unwrap(),
        "Validation passed.\n  Enabled runs: 1\n  Skipped runs: 1"
    );
    assert!(validator::run(&args).unwrap_err().starts_with(&format!(
        "Validation failed with 1 error(s):\n  - run '{run_id}': output directory already exists"
    )));
    fs::remove_dir(&existing_output).unwrap();

    let run = &mut matrix.runs[0];
    run.source_format = "unknown".into();
    run.router_policy = "invalid".into();
    run.norm_policy = "invalid".into();
    fs::write(&args[0], toml::to_string(&matrix).unwrap()).unwrap();
    assert_eq!(
        validator::run(&args[..1]).unwrap_err(),
        format!(
            "Validation failed with 3 error(s):
  - run '{run_id}': invalid source_format 'unknown' (expected gguf|safetensors|custom_artifact)
  - run '{run_id}': invalid router_policy 'invalid' (expected protect|quantize|drop)
  - run '{run_id}': invalid norm_policy 'invalid' (expected protect|quantize|drop)"
        )
    );
    fs::remove_file(&args[0]).unwrap();
}
