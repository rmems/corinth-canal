# Run Profiles

Every validated tuple of `(example, telemetry source, SAAQ rule)`
is catalogued here with the exact command. Anything not in this table has
not been blessed and should be considered experimental.

## Prerequisites

- Fill in `.env.local` from `.env.example`.
- `just setup` — sanity check that the scaffolding is in place.

## SAAQ latent calibration (primary research loop)

| Profile | Telemetry | SAAQ rule | Command |
|---------|-----------|-----------|---------|
| Smoke, synthetic | synthetic | 1.5 | `just saaq` |
| SR.jl corpus, full loop | csv (RE4) | 1.5 + 1.0 dual | `TICKS=0 just saaq-csv` |
| Wraparound sanity | csv (RE4) | 1.5 | `TICKS=2000 just saaq-csv` |
| Legacy rule parity | synthetic | 1.0 | `SAAQ_RULE=legacy just saaq` |

Dual-SAAQ columns are emitted regardless of `SAAQ_RULE`; the env var only
selects which rule fills the legacy compatibility columns.

### Validation outputs

`examples/saaq_latent_calibration.rs` writes a per-run directory under the
configured output root. Each run directory contains:

- `tick_telemetry.txt`
- `latent_telemetry.csv`
- `run_manifest.json`
- `summary.json`

`snn_gpu_routing_telemetry.csv` is conditional: it is produced only by GPU
routing paths that append telemetry rows (for example
`Model::forward_gpu_temporal`). The normal `saaq_latent_calibration` loop uses
`Model::tick_gpu_temporal`, so this CSV is not created in standard validation
runs.

When emitted, the GPU routing telemetry CSV schema is:

```text
token_idx,best_score,best_walker,spike_count,mean_adaptation,active_fraction
```

The latent telemetry CSV includes both SAAQ trajectories via
`SnnDualLatentCalibrator`:

- legacy / primary compatibility columns
- explicit legacy trajectory columns
- explicit v1.5 trajectory columns

### Legacy firing-rate scale

In both the GPU calibration runner and Spikenaut CPU smoke,
`latent_telemetry.csv` uses the one-based tick index as `timestamp_ms` to join
with `tick_telemetry.txt`. The calibrator assigns one nominal millisecond per
tick, including the first. Source sample intervals and host elapsed times
are independent of this clock.

The legacy `avg_pop_firing_rate_hz` column is
`1000 × hidden spikes summed across steps / 2048`. At equal activity per step,
the value scales linearly with the number of steps per tick. The GPU runner
contributes one step and CPU smoke contributes eight. These values are on a
nominal tick scale. Divide the column by `1000 × snn_steps_per_tick` to get the
mean fraction of neurons active per step. Converting that fraction to physical
Hz requires an independently established duration per SNN step.

Both writers record the following in the optional `latent_firing_rate` object
in `run_manifest.json`:

| Field | Value |
|---|---|
| `time_basis` | `synthetic_tick_index` |
| `nominal_tick_ms` | `1` |
| `snn_steps_per_tick` | `1` for GPU calibration, `8` for Spikenaut CPU smoke |
| `aggregation` | `sum_hidden_spikes_over_steps` |

When this object is absent in older manifests, the basis and step count were
unrecorded.

### Operational notes

- `TICKS=0` with `TELEMETRY_SOURCE=csv` uses the full CSV row count so corpus
  runs cover exactly one telemetry loop.
- When `TICKS > csv_row_count`, the runner warns about wraparound contamination;
  with `STRICT_WRAPAROUND=true` (set by `just saaq-campaign`) it aborts instead.
  `run_manifest.json` stamps `wraparound_enabled` (any looped tick, including a
  partial second pass) and `wraparound_loops` (complete extra passes only:
  `ticks == rows` is 0, `ticks == 2*rows` is 1).
- CSV rows that are malformed or non-finite are dropped, not filled, and later
  rows shift up one tick. `run_manifest.json` stamps the count as
  `telemetry_rows_skipped`, separate from `telemetry_row_count`; the field is
  absent when no CSV was parsed.
- `INPUT_DRIVE_GAIN` scales the prompt embedding fed to the GPU loop and changes
  the latent telemetry. `run_manifest.json` stamps the applied value as
  `input_drive_gain`, so compare it before comparing two runs.
- `STRICT_REPEAT_CHECK=true` enables repeat-to-repeat comparison in the
  validation workflow.
- `run_manifest.json` stamps the actual telemetry source label, including
  `synthetic_fallback` when CSV replay degrades. When the run came from
  `LINEUP_CONFIG`, it also stamps `lineup_declared_count` /
  `lineup_resolved_count` so a skipped checkpoint is visible in the artifact.
- `LINEUP_STRICT=1` aborts when any declared GGUF lineup entry fails to
  resolve, naming each missing slug and path. Unset / false keeps
  skip-and-continue. `just saaq-campaign` sets it so the two campaign
  phases cannot silently run different model sets.
- `PROJECTION_MODE` selects the projector the same way `ROUTING_MODE`
  selects the router. Unset / blank keeps `SpikingTernary`. Accepted
  values: `RateSum`, `TemporalHistogram`, `MembraneSnapshot`,
  `SpikingTernary` (also snake_case and kebab-case forms such as
  `rate_sum` / `rate-sum`, `temporal_histogram` / `temporal-histogram`,
  `membrane_snapshot` / `membrane-snapshot`,
  `spiking_ternary` / `spiking-ternary`). An unrecognised value — or one
  that is not valid Unicode — fails fast. `run_manifest.json` and
  `summary.json` stamp `projection_mode` so a run is reproducible from
  the manifest.
- `PROJECTION_MODE=TemporalHistogram` is **rejected** by
  `saaq_latent_calibration`. That loop feeds the projector a single-tick
  spike train, so the four histogram bins collapse onto bin 0 and the mode
  degenerates into a rescaled `RateSum` carrying no temporal information.
  Rather than stamp `temporal_histogram` on a run that did not perform it,
  the runner exits 1. Supporting it needs a real multi-tick window in the
  tick loop, which changes what the calibrator observes per row and is
  tracked as follow-up to GH#162. `telemetry_bridge` is unaffected.

## GPU smoke test

| Profile | Command |
|---------|---------|
| 10k GPU ticks, real checkpoint | `CHECKPOINT_PATH=... just smoke` |
| Short deterministic GPU smoke | `GPU_SMOKE_TICKS=1 CHECKPOINT_PATH=... cargo run --release --example gpu_smoke_test` |

This example is the direct GPU-temporal smoke path. It is the correct entrypoint
for validating resident synapse upload, GIF weighted temporal stepping, and the
on-device best-walker reduction.

The full Tier 0-5 CUDA validation ladder, including Compute Sanitizer, Nsight
Systems, Nsight Compute, and DCGM commands, lives in `docs/CUDA_VALIDATION.md`.

## Synapse diagnostic

| Profile | Command |
|---------|---------|
| Probe preferred synapse tensor selection only | `just synapse-diag` |
| Same probe, fail the process on any row error | `just synapse-diag-strict` |

`examples/synapse_diagnostic.rs` is the cheapest way to explain why a checkpoint
selected any of the eight sources — `real`, `dequantized-q8_0`,
`dequantized-q5_k`, `dequantized-q6_k`, `dequantized-iq3_m`,
`dequantized-int4`, `routing-f32` or `synthetic-fallback`. It does not run SAAQ ticks or bring up the GPU temporal
loop; it only loads checkpoint metadata and the preferred synapse tensor facts
that drive the adapter. It goes through `Router::load_with_family_and_mode`,
which dispatches on the path, so it covers safetensors directories as well as
GGUF files — including the `dequantized-int4` source, which is safetensors-only.

The console line reports both:

- the file-level family / architecture / quantization context
- the selected tensor's actual `ggml_type`, dimensions, and derived synapse
  source

This matters for mixed-quant checkpoints. If the example prints a file whose
name contains `IQ4_NL` but the `type=` field shows `Q8_0` and the `source=`
field shows `dequantized-q8_0`, that is expected: the adapter branches on the
actual `ggml_type` of `blk.0.attn_q.weight`, not on the filename suffix.

The example also writes `<output_root>/synapse_diagnostic.json` for a structured
record of the same fields. Probe failures land on the row as `error` rather
than aborting the loop. `just synapse-diag` keeps that non-fatal so
exploratory probing can inspect a mixed lineup; `just synapse-diag-strict`
(`SYNAPSE_DIAG_STRICT=1`) exits non-zero when any row has `error: Some(_)`.
An empty resolved-model list always exits non-zero, even without the flag.

## Cloud model lineup

Cloud model execution is delegated to Dioscuri-Cloud. corinth-canal is
responsible for model selection, experiment metadata stamping, and fail-fast
validation — not for infrastructure provisioning.

### Cloud lineup config

| Profile | Command |
|---------|---------|
| Validate cloud lineup metadata file | `cargo test --no-default-features cloud_lineup -- --nocapture` |

Each cloud entry carries:

- `cloud_model_id` — provider-qualified identifier passed to Dioscuri-Cloud
- `source_url` — canonical model card
- `target` — always `"cloud"`
- `architecture` — `"moe"` or `"dense"`
- `active_params` / `total_params` — informational parameter counts
- `provider_format` — expected runtime format. Either an API protocol the
  provider speaks (`nvcf-nim`, `openai-compat`, `vertex-ai`, `watsonx-saas`) or
  a weights format downloaded and run on our own GPU (`safetensors`,
  `fp8-safetensors`); every shipped entry is the latter. No code validates it;
  `cloud_lineup_shipped_inventory_parses` asserts the set
- `required_env_vars` — env var names that must be set for execution

`CLOUD_LINEUP_CONFIG` parsing and cloud execution guards currently live in
`examples/support/mod.rs`. The main `just saaq` runner path is not yet wired to
consume cloud lineup config directly.

## Safetensors manifest

| Profile | Command |
|---------|---------|
| Inspect a single Safetensors checkpoint | `cargo run --example safetensors_manifest --no-default-features -- <checkpoint-or-dir> artifacts/safetensors_manifest.json` |

The safetensors lineup template (`configs/local_safetensors_lineup.template.toml`) can be copied to `configs/safetensors_lineup.toml`; helper utilities in `examples/support/mod.rs` parse the local copy. The `safetensors_manifest` example
currently uses positional CLI arguments for single-checkpoint inspection.

Local entries onboarded:

| Slug | Model | Shards |
|------|-------|--------|
| `nemotron_3_nano_4b` | nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16 | 1 |
| `granite_3_1_3b_a800m` | ibm-granite/granite-3.1-3b-a800m-base | 2 |
| `trinity_nano_base` | arcee-ai/Trinity-Nano-Base | 7 |
| `phi_tiny_moe_instruct` | microsoft/Phi-tiny-MoE-instruct | 2 |
| `moonlight_16b_a3b_bnb_4bit` | slowfastai/Moonlight-16B-A3B-bnb-4bit | 2 |

Use Safetensors manifests when the goal is checkpoint anatomy: tensor names,
dtypes, shapes, byte sizes, source shards, and recognizable MoE router/expert
candidates. The manifest generator reads only Safetensors headers plus optional
Hugging Face `.safetensors.index.json` metadata; it does not create a project,
run activation tracing, or load tensor payload bytes.

Use GGUF when the goal is current `corinth-canal` runtime routing. The
`Router` path remains GGUF-backed for token embedding extraction, routing
tensor access, and GPU synapse-source selection. Safetensors support is a setup
and inspection adapter for experiment preparation, not a replacement for the
runtime GGUF bridge.

## CSV replay

| Profile | Command |
|---------|---------|
| Ingest canonical telemetry CSV | `just replay /path/to/telemetry.csv` |
| Spikenaut JSONL → canonical CSV | `just spikenaut-ingest /path/in.jsonl [/path/out.csv]` |
| Spikenaut dual-SAAQ CPU smoke | `just spikenaut-smoke /path/in.jsonl` |

Canonical CSV schema consumed by replay and validation:

```text
timestamp_ms,gpu_temp_c,gpu_power_w,cpu_tctl_c,cpu_package_power_w
```

Spikenaut Vault / Hub JSONL (`neuromorphic_data`, `node_sync_harvest`,
`ghost_market_log`, `qubic_ticks_snn`, v3 `state_telemetry`) is mapped onto
that schema by `examples/spikenaut_ingest.rs`. Field mapping, ordinal-vs-wall-clock
timestamp rules, and axon-style HFT/Qubic affines are in
`docs/SPIKENAUT_TELEMETRY.md`. The smoke profile stamps `telemetry_source`
`csv_spikenaut_<domain>` and emits both SAAQ 1.0 and 1.5 latent columns
(`saaq_dual_emit: true`) without CUDA. GPU campaign replay of the converted
CSV uses `TELEMETRY_SOURCE=csv TELEMETRY_CSV_PATH=… just saaq-csv`.

## Telemetry bridge demo

| Profile | Command |
|---------|---------|
| Spiking routing | `just bridge` |
| Dense routing | `ROUTING_MODE=dense just bridge` |
| Stub routing | `ROUTING_MODE=stub just bridge` |
| Rate-sum projection | `PROJECTION_MODE=RateSum just bridge` |
| Temporal-histogram projection | `PROJECTION_MODE=TemporalHistogram just bridge` |
| Membrane-snapshot projection | `PROJECTION_MODE=MembraneSnapshot just bridge` |

## Model discovery

If `CHECKPOINT_PATH` is unset, `saaq_latent_calibration` auto-discovers
checkpoints under `$HOME/Downloads/SNN_Quantization/`. The candidate list is
hardcoded in `examples/support/mod.rs::discover_validation_models` — **consult
that array rather than this list**, which is a snapshot and has drifted before.
As of this writing it holds eleven entries, by slug:

`olmoe_baseline`, `qwen3_moe_i1_iq3_m`, `gemma4_26b_a4b_iq4_nl`,
`deepseek_coder_v2_lite_q6_k_l`, `llama_3_2_dark_champion_q5_k_m`,
`zaya1_8b_q8_0`, `glm46v_flash_q8_0`, `kimi_vl_a3b_q6_k`,
`marco_nano_base_q8_0`, `moonlight_16b_a3b_q4_k_m`,
`granite_3_1_3b_a800m_q4_k_m`.

Not all of them are MoE. `glm46v_flash_q8_0` is a **dense** checkpoint with no
`expert_count`, so `resolve_gguf_topology` rejects it (`src/moe/adapter.rs:201`)
and any sweep that reaches it aborts. That is why `just saaq-campaign` requires
an explicit `LINEUP_CONFIG` rather than falling through to this scan, and why
the recipe also sets `LINEUP_STRICT=1`: skip-and-continue on missing
checkpoints would let the two phases run different model sets and still
report success.

This discovery root is a machine-local convention on the author's Fedora
box. CI and contributor machines should set `CHECKPOINT_PATH`
explicitly.

Do not assume the filename suffix tells you which GPU synapse path will be
used. Synapse selection is per-tensor: the adapter inspects the actual
`ggml_type` of `blk.0.attn_q.weight`. A checkpoint labeled `IQ4_NL` at the file
level may still route through `dequantized-q8_0` if that tensor is stored as
`Q8_0` in the GGUF payload.

## Supported routing/model surfaces reflected in code

Routing modes:

- `StubUniform`
- `DenseSim`
- `SpikingSim`

Projection modes (selected via `PROJECTION_MODE`, default `SpikingTernary`):

- `RateSum`
- `TemporalHistogram`
- `MembraneSnapshot`
- `SpikingTernary`

Model families supported by the GGUF adapter layer:

- `Olmoe`
- `Qwen3Moe`
- `Gemma4`
- `DeepSeek2`
- `LlamaMoe`
- `Zaya`
- `Glm4`
