# corinth-canal

Single-crate reference implementation of the `rmems` SNN-logic quantization
bridge.

[![License: Apache 2.0 OR MIT](https://img.shields.io/badge/license-Apache%202.0%20OR%20MIT-blue.svg)](LICENSE-APACHE)

This project is dual-licensed under the Apache 2.0 License or the MIT License (see `LICENSE-APACHE` and `LICENSE-MIT`).

## Overview

`corinth-canal` keeps the telemetry encoder, spiking hidden layer, projector,
GGUF-backed routing bridge, and SAAQ validation loop in one repository so the
full research path can be exercised end to end.

The current runtime flow is:

```text
TelemetrySnapshot
       |
       v  TelemetryEncoder (CPU) / project_snapshot_current (GPU)
ternary telemetry events (+1 / 0 / -1)
       |
       v  SignedSplitBankBridge (CPU) / GPU input_spikes
input spike train
       |
       v  SparseGifHiddenLayer (CPU) / gif_step_weighted_tick (GPU)
hidden spike train + membrane state
       |
       v  Projector
embedding [2048]
       |
       v  Router
expert_weights + selected_experts + routed hidden state
       |
       v  SAAQ latent calibration / telemetry export
```

## Scope

This repository is intentionally kept as a single crate. Proven components are
expected to graduate later into `rmems-*` crates according to
`docs/PROMOTION_RULES.md`, but `corinth-canal` itself remains the reference repo
for the full end-to-end loop.

## Implementation highlights

### Checkpoint routing

`Router` loads GGUF or Safetensors checkpoints. It uses `engram-parser`
for packed weights, `cortex-hybrid` for gate multiplication and `hybrid-fusion`
for expert selection. Corinth owns the experiment state and GPU synapse policy.
See [model loading](docs/ARCHITECTURE.md#model-loading-and-routing-bridge)
and [synapse source priority](src/lib.rs).

Supported families in code:

The `ModelFamily` enum in `src/types.rs` is the list — 21 variants at the time
of writing, including `Olmoe`, `Qwen3Moe`, `Gemma4`, `DeepSeek2`, `LlamaMoe`,
`Zaya`, `Glm4`, `Moonlight16BA3B`, `Granite31A800M`, `Nemotron`, `Lfm2Moe`,
`SlimMoe`, `GptOss`, `Step`, `MiniMax`, `Cohere`, `Grin`, `Skyworks`,
`Trinity`, `Grok` and `NemotronLegacy` — the last being a serde-only back-compat alias (`nemotron3nano4b`) with no human-facing name of its own. Consult the enum rather than this paragraph: prose lists
here have drifted before, and `ModelFamily::from_alias` is the authority.

### Model onboarding and cloud lineup

The [lineup guide](docs/model_lineup.md) links the local templates, cloud inventory,
and onboarding checklist. Copy a local template and set the paths to your checkpoints.
The [hybrid MoE example](configs/hybrid_moe_lineup.toml) also needs local paths.

The Python benchmark tests read the [adapter catalog](configs/model_adapter_configs.toml)
to check backend selection. The Rust matrix validator reads a separate run plan.

### Projection modes

- `RateSum`
- `TemporalHistogram`
- `MembraneSnapshot`
- `SpikingTernary`

### Routing modes

- `StubUniform`
- `DenseSim`
- `SpikingSim`

### Telemetry

`TelemetrySnapshot` carries:

- `gpu_temp_c`
- `gpu_power_w`
- `cpu_tctl_c`
- `cpu_package_power_w`
- `timestamp_ms`

### SAAQ calibration

The validation path uses `SnnDualLatentCalibrator`, which emits both the legacy
and v1.5 SAAQ trajectories in latent telemetry output while preserving legacy
compatibility columns.

## Primary docs

- `docs/ARCHITECTURE.md` — runtime architecture, module map, hidden control flow
- `docs/RUN_PROFILES.md` — validated commands and per-run outputs
- `docs/CUDA_VALIDATION.md` — tiered CUDA smoke, sanitizer, profiler, and hardware validation ladder
- `docs/CLOUD_MODELS.md` — cloud model delegation model and provider reference
- `docs/model_lineup.md` — rollout batch structure and required onboarding metadata
- `docs/MODEL_SOURCE_VERIFICATION_CHECKLIST.md` — pre-onboarding source verification gate
- `docs/PROMOTION_RULES.md` — module promotion rules
- `docs/MODULE_STATUS.md` — current module stability/promotion status
- `manifests/proven_components.toml` — machine-readable module status mirror
- `docs/SPIKENAUT_TELEMETRY.md` — Spikenaut JSONL → `TelemetrySnapshot` / replay CSV mapping

## Main entrypoints

- `examples/saaq_latent_calibration.rs` — primary research / validation loop
- `examples/gpu_smoke_test.rs` — GPU temporal smoke validation
- `examples/csv_replay.rs` — canonical telemetry CSV replay
- `examples/spikenaut_ingest.rs` — Spikenaut JSONL → canonical CSV + CPU dual-SAAQ smoke
- `examples/telemetry_bridge.rs` — routing demonstration
- `examples/safetensors_manifest.rs` — safetensors header inspection and manifest generation

## Validation outputs

See [validation outputs](docs/RUN_PROFILES.md#validation-outputs) for the per-run
files, latent trajectories, and the GPU routing paths that emit a separate CSV.

## Quick start

### Check the repo

Use Rust 1.99 or newer to build `hybrid-fusion` 0.4.

```bash
just setup
cargo check --all-targets --no-default-features
cargo test --no-default-features
```

On CUDA-equipped setups with `nvcc` available, `just check` and `just test`
exercise the default feature set.

Snyk security scans (SCA/SAST/etc.) are available via Snyk MCP tools instead of CI workflow (GH#108).

### Run the primary validation loop

```bash
just saaq
```

### Convert Spikenaut JSONL into replay CSV

```bash
just spikenaut-ingest tests/fixtures/spikenaut/gpu_sample.jsonl artifacts/spikenaut_gpu.csv
just spikenaut-smoke tests/fixtures/spikenaut/gpu_sample.jsonl
```

Field mapping lives in `docs/SPIKENAUT_TELEMETRY.md`. Point
`TELEMETRY_CSV_PATH` at the converted CSV for `just saaq-csv`.

### Run the GPU smoke path with a real checkpoint

```bash
CHECKPOINT_PATH=/path/to/model.gguf just smoke
```

For the full CUDA validation ladder, including host sanity checks, Compute
Sanitizer, Nsight Systems, Nsight Compute, and DCGM diagnostics, see
`docs/CUDA_VALIDATION.md`.

## Notes

- See [`SECURITY.md`](SECURITY.md) for private vulnerability reporting.
- CPU-only buildability is preserved.
- CUDA/GPU behavior is preserved behind the `cuda` feature.
- Machine-local checkpoint discovery under `$HOME/Downloads/SNN_Quantization`
  is a reference-repo convention, not a portable interface.
