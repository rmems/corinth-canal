// SPDX-License-Identifier: Apache-2.0 OR MIT
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

// Running metadata on Corinth would require cached dev-dependencies even for
// a library build. Give the lookup its own workspace under OUT_DIR.
fn write_myelin_manifest(out_dir: &Path) -> PathBuf {
    let probe = out_dir.join("myelin-sources");
    fs::create_dir_all(probe.join("src")).expect("create Myelin metadata directory");
    fs::write(probe.join("src/lib.rs"), "").expect("create metadata target");
    // Seed the isolated lookup with the locked versions Cargo already fetched.
    // Only the scratch copy can change as Cargo prunes unrelated packages.
    if Path::new("Cargo.lock").is_file() {
        println!("cargo:rerun-if-changed=Cargo.lock");
        fs::copy("Cargo.lock", probe.join("Cargo.lock")).expect("copy lockfile for Myelin lookup");
    }
    let manifest = probe.join("Cargo.toml");
    fs::write(
        &manifest,
        r#"[workspace]
[package]
name = "corinth-myelin-sources"
version = "0.0.0"
edition = "2024"

[dependencies]
myelin-accelerator = { version = "=0.2.0", default-features = false }
"#,
    )
    .expect("write Myelin metadata manifest");
    manifest
}

// Ask Cargo where it unpacked the pinned crate, respecting source replacement.
fn myelin_sources(out_dir: &Path) -> PathBuf {
    // A one-off cargo --config source replacement is invisible to nested Cargo.
    println!("cargo:rerun-if-env-changed=CORINTH_MYELIN_CU_DIR");
    if let Some(dir) = env::var_os("CORINTH_MYELIN_CU_DIR") {
        return PathBuf::from(dir);
    }

    let output = Command::new(env::var_os("CARGO").expect("Cargo executable"))
        .args([
            "metadata",
            "--format-version=1",
            "--offline",
            "--filter-platform",
            &env::var("TARGET").unwrap(),
        ])
        .arg("--manifest-path")
        .arg(write_myelin_manifest(out_dir))
        .output()
        .expect("run cargo metadata for Myelin CUDA sources");
    assert!(
        output.status.success(),
        "cannot locate Myelin (for vendored builds set CORINTH_MYELIN_CU_DIR to Myelin's cu/ directory): {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let graph: serde_json::Value = serde_json::from_slice(&output.stdout).expect("Cargo metadata");
    let package = graph["packages"]
        .as_array()
        .unwrap()
        .iter()
        .find(|p| p["name"] == "myelin-accelerator")
        .expect("myelin-accelerator is required for CUDA");
    Path::new(package["manifest_path"].as_str().unwrap()).with_file_name("cu")
}

fn main() {
    // Bake the checkout SHA into the crate so manifests and telemetry stamp
    // the revision the executable was built from, not whatever HEAD the
    // checkout happens to sit on at run time (RM-1447). `option_env!` reads
    // it in examples/support/observability.rs.
    if let Ok(output) = Command::new("git")
        .args(["rev-parse", "--short", "HEAD"])
        .output()
        && output.status.success()
    {
        let sha = String::from_utf8_lossy(&output.stdout).trim().to_owned();
        if !sha.is_empty() {
            println!("cargo:rustc-env=CORINTH_CANAL_GIT_SHA={sha}");
        }
    }

    // Declare the cfg even when the stub feature is off. CUDA CI compiles with
    // `-D unexpected_cfgs`, and `cfg!(gpu_stub)` is still named on that path.
    println!("cargo:rustc-check-cfg=cfg(gpu_stub)");

    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let cu_dir = manifest_dir.join("src").join("gpu").join("kernels");
    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());

    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-env-changed=CUDA_HOME");
    println!("cargo:rerun-if-env-changed=CUDA_PATH");
    println!("cargo:rerun-if-env-changed=NVCC");
    println!("cargo:rerun-if-env-changed=CUDAHOSTCXX");

    // Skip all CUDA compilation for non-CUDA builds (e.g. `--no-default-features`).
    let cuda_enabled = env::var_os("CARGO_FEATURE_CUDA").is_some();
    if !cuda_enabled {
        return;
    }

    // Each entry: (CUDA source, output fatbin name embedded by the loader).
    // We deliberately ship fatbin (SASS for sm_120 + PTX for compute_120 as a
    // forward-compat fallback) so that the driver loads precompiled SASS by
    // default and only invokes the JIT when no exact-match SASS is found.
    let kernels: &[(&str, &str)] = &[
        ("corinth.cu", "spiking_network_sm_120.fatbin"),
        ("vector_similarity.cu", "vector_similarity_sm_120.fatbin"),
        ("satsolver.cu", "satsolver_sm_120.fatbin"),
    ];

    // `gpu-stub` implies `cuda` and therefore `cust`. This branch never runs
    // on a host with no CUDA library layout: `cust_raw`'s build script calls
    // `find_cuda_helper::include_cuda()` first and panics with
    // "Could not find a cuda installation". Skipping `nvcc` is not a no-CUDA build.
    let stub_enabled = env::var_os("CARGO_FEATURE_GPU_STUB").is_some();

    println!("cargo:rustc-cfg=CUDA_ENABLED");

    if stub_enabled {
        println!("cargo:rustc-cfg=gpu_stub");
        let warning = if find_nvcc().is_some() {
            "`gpu-stub` feature enabled — forcing empty fatbin stub build (nvcc is present but ignored); \
             GPU execution is unavailable at runtime"
        } else {
            "nvcc not found and `gpu-stub` feature enabled — writing empty fatbin files; \
             GPU will be unavailable at runtime"
        };
        build_cuda_stub(kernels, &out_dir, warning);
        return;
    }

    let nvcc = match find_nvcc() {
        Some(nvcc) => nvcc,
        None => {
            panic!(
                "nvcc not found. Install CUDA Toolkit (>= 12.8 for sm_120) or set NVCC=/path/to/nvcc. \
                 To allow building the CUDA API without nvcc and disable GPU execution at runtime, \
                 enable the `gpu-stub` feature (which implies `cuda`)."
            );
        }
    };
    let host_compiler = env::var_os("CUDAHOSTCXX").map(PathBuf::from);

    let myelin = myelin_sources(&out_dir);
    for include in ["common.cuh", "spiking_network.cu"] {
        println!("cargo:rerun-if-changed={}", myelin.join(include).display());
    }
    for &(cu_name, fatbin_name) in kernels {
        let source = if cu_name == "corinth.cu" {
            cu_dir.join(cu_name)
        } else {
            myelin.join(cu_name)
        };
        println!("cargo:rerun-if-changed={}", source.display());
        let output = out_dir.join(fatbin_name);

        // -fatbin asks nvcc to emit a fat binary that bundles:
        //   * device-specific SASS for sm_120 (loaded directly, no JIT), and
        //   * PTX for compute_120 (used as a JIT fallback on future archs).
        run_nvcc(
            &nvcc,
            &nvcc_args(
                host_compiler.as_deref(),
                &[
                    "-fatbin".into(),
                    "-gencode=arch=compute_120,code=sm_120".into(),
                    "-gencode=arch=compute_120,code=compute_120".into(),
                    "-std=c++20".into(),
                    "-O3".into(),
                    "--use_fast_math".into(),
                    "--restrict".into(),
                    "--threads".into(),
                    "0".into(),
                    "--allow-unsupported-compiler".into(),
                    "-I".into(),
                    myelin.display().to_string(),
                    "-o".into(),
                    output.display().to_string(),
                    source.display().to_string(),
                ],
            ),
            cu_name,
        );

        if !output.exists() {
            panic!("nvcc completed but {fatbin_name} was not produced");
        }

        println!(
            "cargo:warning=✓ compiled {cu_name} → {fatbin_name} (sm_120 SASS + compute_120 PTX)"
        );
    }
}

fn find_nvcc() -> Option<PathBuf> {
    if let Some(path) = env::var_os("NVCC") {
        let path = PathBuf::from(path);
        if path.exists() {
            return Some(path);
        }
    }

    Command::new("sh")
        .args(["-lc", "command -v nvcc"])
        .output()
        .ok()
        .filter(|output| output.status.success())
        .and_then(|output| {
            let path = String::from_utf8(output.stdout).ok()?;
            let trimmed = path.trim();
            if trimmed.is_empty() {
                None
            } else {
                Some(PathBuf::from(trimmed))
            }
        })
}

fn nvcc_args(host_compiler: Option<&Path>, base_args: &[String]) -> Vec<String> {
    let mut args = Vec::new();
    if let Some(host_compiler) = host_compiler {
        args.push("-ccbin".into());
        args.push(host_compiler.display().to_string());
    }
    args.extend(base_args.iter().cloned());
    args
}

fn run_nvcc(nvcc: &Path, args: &[String], label: &str) {
    let status = Command::new(nvcc)
        .args(args)
        .status()
        .unwrap_or_else(|e| panic!("Failed to invoke nvcc for {label}: {e}"));

    if !status.success() {
        panic!("nvcc failed while building {label}");
    }
}

fn build_cuda_stub(kernels: &[(&str, &str)], out_dir: &Path, warning: &str) {
    println!("cargo:warning={warning}");
    for &(_, fatbin_name) in kernels {
        fs::write(out_dir.join(fatbin_name), &[] as &[u8])
            .unwrap_or_else(|e| panic!("Failed to write stub fatbin {fatbin_name}: {e}"));
    }
}
