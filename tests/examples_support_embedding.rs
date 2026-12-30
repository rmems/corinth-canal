// SPDX-License-Identifier: Apache-2.0 OR MIT
//! Integration harness for `examples/support/embedding.rs`.
//!
//! Example targets do not run unit-test harnesses, so this `#[path]` include
//! is what makes the provider-resolution tests execute under
//! `cargo test --no-default-features` (self-hosted / local all-targets;
//! hosted PR CI is `--lib` only and does not run this file).

#[path = "../examples/support/embedding.rs"]
mod embedding;

#[test]
fn offline_prompt_uses_normalized_fallback_and_default_gain() {
    // Run without changing the test process's environment or contacting Ollama.
    if std::env::var_os("CORINTH_EMBEDDING_PROBE").is_none() {
        let status = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "offline_prompt_uses_normalized_fallback_and_default_gain",
            ])
            .env("CORINTH_EMBEDDING_PROBE", "1")
            .env("EMBEDDING_PROVIDER", "hash")
            .env("INPUT_DRIVE_GAIN", "NaN")
            .status()
            .unwrap();
        assert!(status.success());
        return;
    }
    let (values, source) = embedding::prompt_embedding_for_validation("test", 32);
    assert_eq!(source, "text_hash_fallback");
    assert_eq!(values.len(), 32);
    assert!((values.iter().map(|x| x * x).sum::<f32>() - 1.0).abs() < 1e-6);
    assert_eq!(embedding::input_drive_gain_from_env(), 32.0);
}
