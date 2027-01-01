# Architecture

`corinth-canal` is the single-crate reference implementation of the `rmems`
SNN-logic quantization bridge. It keeps the telemetry encoder, spiking hidden
layer, projector, GGUF-backed routing bridge, and validation artifacts in one
repository so the full research loop can be exercised within the required
single-crate layout.

## Block diagram

```text
TelemetrySnapshot
       │
       ▼  TelemetryEncoder (CPU) / project_snapshot_current (GPU)
[i8; 4] ternary telemetry events (+1 / 0 / -1)
       │
       ▼  SignedSplitBankBridge (CPU) / GPU input_spikes buffer
input spike train
       │
       ▼  SparseGifHiddenLayer (CPU) / gif_step_weighted_tick (GPU)
hidden spike train + membrane/adaptation state
       │
       ▼  Projector
embedding [EMBEDDING_DIM = 2048]
       │
       ▼  Router (stub | dense | spiking sim)
expert_weights + selected_experts + routed hidden state
       │
       ▼  SAAQ latent calibration / telemetry export
```

## CPU and GPU paths

### CPU path

The CPU path is assembled from pure Rust components:

- `TelemetryEncoder` converts a `TelemetrySnapshot` into `[i8; 4]` ternary
  events using per-channel delta thresholds.
- `SignedSplitBankBridge` expands those ternary events into an input spike
  train.
- `SparseGifHiddenLayer` runs a 2048-neuron GIF hidden layer with adaptive
  thresholds.
- `Projector` converts hidden activity into a 2048-dimensional embedding.
- `Router` consumes the embedding and produces expert weights / selected
  experts.

### GPU path

The GPU temporal path is orchestrated by `Model::prepare_gpu_temporal`,
`Model::tick_gpu_temporal`, and `Model::forward_gpu_temporal`.

The focused CUDA validation ladder for this path is documented in
`docs/CUDA_VALIDATION.md`.

Key pieces:

- `project_snapshot_current` projects 4-channel telemetry into the GPU temporal
  input buffer.
- `gif_step_weighted_tick` advances the resident GIF temporal state.
- GPU synapse weights are loaded from a GGUF-backed source when available.
- The GPU path reuses resident synapse weights across calls using a source
  signature cached in `GpuAccelerator`.
- `forward_gpu_temporal` writes routing telemetry through the shared CSV helper.
- `tick_gpu_temporal` advances GPU state but does not itself append routing CSV
  rows.

### GPU Observability

CUDA kernel launch failures are captured and sent to Sentry after the caller
initializes Sentry (the examples do this via `examples/support/observability.rs`
when `SENTRY_DSN` is configured). Each failure event includes:

- Kernel name and launch type (PTX/fatbin)
- Grid and block dimensions
- Shared memory allocation
- CUDA error codes and messages
- JIT compilation logs (when applicable for module load failures)

Events are fingerprinted by `[kernel_name, error_category]` for efficient
grouping in Sentry dashboards. This telemetry is opt-in: when no Sentry client
is active, the capture layer is a no-op and introduces no runtime overhead.

All CUDA launches use `cust::launch!` and the same fatbin loader. A usable
accelerator requires a context and loaded modules. The driver uses sm_120
SASS with compute_120 PTX as a fallback. Module errors include JIT logs.

| Source | Responsibility |
|---|---|
| `myelin-accelerator` 0.2.0 on crates.io | LIF, reset, spike rates, vector similarity, SAT and generic reductions |
| `src/gpu/kernels/corinth.cu` | Telemetry projection, F32/F16 weighted GIF, two-pass SAAQ winner selection and the legacy single-launch STDP entry point |
| `src/gpu/wrappers/` | Driver calls, resident buffers, telemetry and launch failure reporting |

The optional dependency is pinned because this build consumes the packaged
`cu/` files. On a real CUDA build, `build.rs` uses offline Cargo metadata to
locate them and compiles them with Corinth's flags. Enabling Myelin's own
`cuda` feature would compile a second set of kernels and require nvcc in
`gpu-stub`. The stub skips source lookup and compilation. CPU builds omit Myelin.

Cargo picks up source replacement from a project `.cargo/config.toml`.
If you supply it only via `cargo --config`, the nested offline lookup cannot
see it. Set `CORINTH_MYELIN_CU_DIR` to the pinned crate's `cu/` directory
to skip that lookup. For example, after `cargo vendor --versioned-dirs` use
`CORINTH_MYELIN_CU_DIR="$PWD/vendor/myelin-accelerator-0.2.0/cu"`.

## Module map

| Module | Role |
|--------|------|
| `src/model/core.rs` | Runtime orchestration, config validation, forward paths |
| `src/model/temporal.rs` | GPU temporal loop (`prepare_gpu_temporal`, `tick_gpu_temporal`, `forward_gpu_temporal`) |
| `src/model/telemetry_io.rs` | Shared CSV writer for GPU routing telemetry |
| `src/moe/mod.rs` | `Router` host with routing-mode dispatch |
| `src/moe/gguf/` | GGUF metadata, mapped slices, packed decoder adapter and CUDA host registration |
| `src/moe/adapter.rs` | Model-family adapter resolution and tensor selection |
| `src/moe/routing.rs` | Gate binding, resampling, normalization and synthetic replay |
| `src/moe/safetensors/` | Safetensors façade: inspection/manifest (`discovery`/`json`/`paths`/`manifest`/`validate`) + HF config + mmap load (`config`/`map`) |
| `src/projector.rs` | `ProjectionMode` spike-to-embedding projection |
| `src/funnel.rs` | Telemetry funnel, signed split banks, GIF hidden layer |
| `src/telemetry.rs` | `TelemetryEncoder` and `TelemetrySnapshot` bridge |
| `src/latent.rs` | SAAQ 1.0 / 1.5 calibration and CSV export |
| `src/gpu/` | CUDA wrappers, buffers, kernel launchers |
| `examples/support/config.rs` | Example-only environment/config resolution |
| `examples/support/spikenaut/` | Spikenaut JSONL → canonical replay CSV + CPU dual-SAAQ smoke |

## Model loading and routing bridge

The router resolves a family, token embeddings and a gate from GGUF metadata
or a Safetensors directory. Shared crates implement three operations.

- **`engram-parser`** provides GGML identifiers, half conversion and packed
  Q8_0, Q5_K, Q6_K and internal IQ3_M_BLOCK decoding. GGUF metadata parsing
  stays local to tolerate unused tensor types. CUDA host registration needs
  the local copy-on-write map. See #232 for the full parser migration.
- **`cortex-hybrid`** runs the gate as a linear `Readout` stage.
  The first dense or spiking forward binds an owned f32 matrix in
  `[hidden, active experts]` order (512 KiB at 2048 × 64). GGUF permits a
  prefix of the experts. Safetensors requires the exact count. Stub routing
  skips binding.
- **`hybrid-fusion`** scores synthetic inputs and selects top-k experts
  after normalization. Corinth retains the replay chunk boundaries, f32
  softmax, uniform fallback on non-finite results and spiking state.

The GPU synapse source follows the selected tensor's type. For example, a
checkpoint named `...IQ4_NL.gguf` may use `dequantized-q8_0` when
`blk.0.attn_q.weight` is Q8_0. [src/lib.rs](../src/lib.rs) documents the
source labels and priority used by diagnostics and run manifests.

`moe::safetensors` (directory split for #116 extract boundary):

- **Inspection half** (`manifest`/`validate`/`json`/`paths`/`discovery`): reads
  only Safetensors headers, not tensor payload bytes; accepts a file, HF index,
  or directory of shards; labels MoE router/expert candidates; emits deterministic
  JSON manifests
- **Load half** (`config`/`map`): HF `config.json` parse + mmap'd
  `MappedSafetensorsCheckpoint` for router bridge tensor extraction

When the selected tensor is dequantized and not already square, the GPU
temporal path resamples it to the neuron grid instead of rejecting the
checkpoint outright.

Supported families in code today:

- `Olmoe`
- `Qwen3Moe`
- `Gemma4`
- `DeepSeek2`
- `LlamaMoe`
- `Zaya`
- `Glm4`

### CPU ANN boundary (#273)

| Surface | Decision | Reason |
| --- | --- | --- |
| Gate tensor and multiplication | Adopt `ReferenceExecutor` via `AnnExecutor::execute` | The published 0.2 readout implements the same bias-free matrix product as the former direct `try_matmul` call. |
| Checkpoint layout and input preparation | Retain in Corinth | Gate orientation, active columns, resampling and voltage normalization follow the checkpoint and replay contracts. L2 remains default; the `saaq-divisive-normalization` feature selects local Gaussian DN. |
| MoE policy | Retain the existing split | Cortex's reference backend lacks a `MoeRouter` stage implementation. Corinth owns the state and normalization around hybrid-fusion's top-k selection. |
| Attention and transformer blocks | Defer | The router consumes an embedding. It executes no decoder block. |
| Multi-stage execution | Defer to #280 | Capability negotiation and the ANN → SNN → ANN plan belong in hybrid-fusion. |

`Router::compute_gate_scores` hands the executor a CPU f32 row `[1, hidden]`
and lends it the checkpoint's cached f32 gate `[hidden, active_experts]`.
The `[1, active_experts]` logits go directly to dense routing or to the
expert membrane update. The executor is stateless. `Router::reset_state`
clears expert and hidden membranes while retaining the gate.

The generated GGUF fixture in `test_dense_sim_uses_real_gate_weights` bypasses
spiking with `DenseSim`. A unit input selects the first gate row exactly.
The routed hidden value must match the analytic two-expert probability mass
within `1e-6` absolute error for f32 softmax rounding. Dense repeats and
first-step replay after a `SpikingSim` reset use exact equality. This checks
Corinth's router state. Neuromod integration remains a separate experiment.

### Cloud model metadata

`CloudModelSpec` (in `src/types.rs`) carries metadata stubs for cloud-hosted
models that cannot be executed locally. Cloud execution is delegated to
Dioscuri-Cloud. corinth-canal is responsible for candidate selection,
manifest stamping, and fail-fast validation when required cloud provider env
vars are unset — not for infrastructure provisioning.

The cloud lineup lives in `configs/saaq_cloud_lineup.toml`. Each entry
records: `cloud_model_id`, `source_url`, architecture class, parameter counts
and provider format. No secrets or absolute paths are stored.

It is an **unguarded** inventory stub: `required_env_vars` is
`#[serde(default)]` and no shipped entry declares it, so
`cloud_execution_guard` has nothing to check and returns success for every
model. The fail-fast path itself *is* covered by tests —
`cloud_execution_guard_fails_when_provider_unavailable` and
`cloud_execution_guard_passes_when_provider_available` in
`tests/examples_support_lineup.rs` exercise both directions against
hand-built specs. What is unexercised is the path from the *shipped inventory*
through the runner: no entry in `configs/saaq_cloud_lineup.toml` declares
`required_env_vars`, and no CPU-runnable example reads `CLOUD_LINEUP_CONFIG`
— see `docs/CLOUD_MODELS.md`.

## Routing / projection modes

### Projection modes

- `RateSum`
- `TemporalHistogram`
- `MembraneSnapshot`
- `SpikingTernary` (default when `PROJECTION_MODE` is unset)

Operators select a mode via `PROJECTION_MODE` (same env surface as
`ROUTING_MODE`). The calibration runner stamps the resolved label onto
`run_manifest.json` / `summary.json` as `projection_mode`
(`rate_sum`, `temporal_histogram`, `membrane_snapshot`,
`spiking_ternary`). An unrecognised value fails fast.

### Routing modes

- `StubUniform`
- `DenseSim`
- `SpikingSim`

## Validation entrypoint and artifacts

The primary research/validation loop is `examples/saaq_latent_calibration.rs`.
For each run it writes artifacts including:

- `tick_telemetry.txt`
- `latent_telemetry.csv`
- `run_manifest.json`
- `summary.json`

`snn_gpu_routing_telemetry.csv` is conditional: it is produced only by GPU
routing paths that append telemetry rows. The normal
`examples/saaq_latent_calibration.rs` loop uses `Model::tick_gpu_temporal`, so
this CSV is not created in standard validation runs.

When emitted, the GPU routing telemetry CSV schema is:

```text
token_idx,best_score,best_walker,spike_count,mean_adaptation,active_fraction
```

The latent telemetry CSV includes both SAAQ trajectories via
`SnnDualLatentCalibrator`; one rule is selected as the primary/legacy
compatibility projection while the legacy and v1.5 columns are both emitted.

## Hidden control flow

A few control paths are easy to miss from a top-level read.

### Routing telemetry CSV path behavior

`Model::forward_gpu_temporal` and `Model::compute_routing_telemetry` resolve the
routing telemetry sink through `ModelConfig::gpu_routing_telemetry_path`.
When this field is `None`, the runtime falls back to the legacy
CWD-relative filename `snn_gpu_routing_telemetry.csv`.

Implications:

- `examples/saaq_latent_calibration.rs` sets the path explicitly into the run
  directory, so any routing telemetry emitted by a writing path stays per-run.
- The same runner currently advances the GPU loop through
  `Model::tick_gpu_temporal`, which does not append routing CSV rows on its own.
- Other call sites may still rely on the legacy fallback when they do not set
  the path explicitly.

### Env-resolved paths

Machine-specific path discovery belongs in `examples/support/config.rs`.
The library code under `src/` does not perform environment-variable path
resolution for checkpoints, telemetry CSVs, or artifact roots.

### Telemetry source stamping

The validation runner stamps a source label into `run_manifest.json` using one
of:

- `synthetic`
- `synthetic_fallback`
- `csv_<stem>`

This makes fallback behavior explicit in artifacts instead of hiding it behind a
successful run.

When the run came from `LINEUP_CONFIG`, the same manifest also stamps
`lineup_declared_count` and `lineup_resolved_count`. Skip-and-continue on a
missing checkpoint is still the default for interactive sweeps;
`LINEUP_STRICT=1` (set by `just saaq-campaign`) turns that drop into a
hard error so a pinned lineup cannot silently shrink.

The same runner stamps `routing_mode` and `projection_mode` so a later
reproduce does not have to guess which projector or router path produced
the latent series.

## Observability

The example binaries share observability helpers under
`examples/support/observability.rs`.

- `command_start` and `command_finish` tracing events are emitted for every
  example command.
- Sentry is opt-in only. If `SENTRY_DSN` is unset or blank, the examples remain
  local/offline.
- The wrappers attach only safe diagnostic fields such as `repo`, `command`,
  `git_sha`, `model_slug`, `telemetry_source`, `validation_status`, and
  `error_category`.
- Absolute checkpoint paths and artifact paths are not attached as Sentry tags
  by the wrappers.
