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

The routing writer currently writes `0.0000` in the reserved `mean_adaptation` column.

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

The CUDA example probes each checkpoint without running SAAQ ticks. For either
GGUF mode, clear `SAFETENSORS_LINEUP_CONFIG` and `CLOUD_LINEUP_CONFIG` in the
shell and `.env.local` to skip their startup checks. For one checkpoint, also
clear `LINEUP_CONFIG` and set `CHECKPOINT_PATH`. For a lineup, set
`LINEUP_CONFIG` and `LINEUP_STRICT=1` to require every declared path.
It reports the file's family, architecture, and quantization alongside the
selected tensor's type, dimensions, and [synapse source](ARCHITECTURE.md#model-loading-and-routing-bridge).
A mixed-quant GGUF can select a different type than its filename suggests.

The example also writes `<output_root>/synapse_diagnostic.json` with a row for
each resolved checkpoint. Successful rows omit `error`. Failed rows include
the error message. `just synapse-diag` reports probe failures and continues.
`just synapse-diag-strict` exits non-zero if any row has an `error` field.
An empty resolved-model list always exits non-zero, even without the flag.

## Cloud model lineup

See the [cloud model lineup guide](CLOUD_MODELS.md) for the inventory,
startup validation, and the CPU parser check.

## Safetensors manifest

| Profile | Command |
|---------|---------|
| Inspect a single Safetensors checkpoint | `cargo run --example safetensors_manifest --no-default-features -- <checkpoint-or-dir> artifacts/safetensors_manifest.json` |

The example accepts a weights file, a shard index, or a checkpoint directory.
Its manifest lists tensor names, dtypes, shapes, byte sizes, source shards,
and candidate MoE tensors. For runtime loading, copy the
[lineup template](../configs/local_safetensors_lineup.template.toml) to
`configs/safetensors_lineup.toml`, point each entry at the **directory**
containing `config.json` and its weights, and set `SAFETENSORS_LINEUP_CONFIG`.
See [inspection and loading](ARCHITECTURE.md#model-loading-and-routing-bridge).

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

With no configured local lineup or `CHECKPOINT_PATH`, `saaq_latent_calibration`
scans `$HOME/Downloads/SNN_Quantization/` using the candidate list in
[`discover_validation_models`](../examples/support/mod.rs).
The scan includes the dense `glm46v_flash_q8_0` checkpoint, which lacks the
`expert_count` required for GGUF routing. `just saaq-campaign` requires
`LINEUP_CONFIG` with `LINEUP_STRICT=1` so both phases use the same declared
models and missing files stop the campaign.

For reproducible runs, set a lineup or `CHECKPOINT_PATH` explicitly.
[RunConfig](../examples/support/config.rs) selects the GGUF lineup first,
then the Safetensors lineup, then a single checkpoint, then discovery.

## Supported routing/model surfaces reflected in code

See [routing and projection modes](ARCHITECTURE.md#routing--projection-modes)
and [`ModelFamily::from_alias`](../src/types.rs) for the accepted family names.
