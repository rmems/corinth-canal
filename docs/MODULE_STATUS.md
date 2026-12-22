# Module Status

Live snapshot of every `src/` module's position on the promotion ladder.
Machine-readable mirror: `manifests/proven_components.toml`.

Status legend: `reference` · `stabilizing` · `proven` · `frozen`
(see `docs/PROMOTION_RULES.md`).

| Module | Status | Target `rmems` crate | Notes |
|--------|--------|----------------------|-------|
| `src/model/core.rs` | reference | `rmems-model` | Orchestration layer still couples runtime behavior, artifact wiring, and GGUF-backed routing. Not yet ready to promote as an isolated surface. |
| `src/model/temporal.rs` | stabilizing | `rmems-model` | GPU temporal loop is tight and proven. Legacy fallback to a CWD-relative routing CSV still exists when `ModelConfig::gpu_routing_telemetry_path` is unset, so callers must keep the sink explicit. |
| `src/model/telemetry_io.rs` | stabilizing | `rmems-model` | Pure helper. Public behavior is stable; promotion depends mainly on the surrounding runtime/API cleanup. |
| `src/moe/mod.rs` | stabilizing | `rmems-moe` | Host entry for `Router`; surface is clean. Pending full model-family validation matrix. |
| `src/moe/gguf/` | reference | `rmems-moe` | Engram supplies packed decoding and half conversion. Keep metadata, copy-on-write mapping and CUDA registration local pending #232. |
| `src/moe/adapter.rs` | stabilizing | `rmems-moe` | Adapter resolution covers all `ModelFamily` variants (21 at time of writing — consult the enum, not this note); needs broader validation coverage per family. |
| `src/moe/routing.rs` | stabilizing | `rmems-moe` | Cortex handles gate multiplication. Hybrid Fusion supplies synthetic scoring and top-k. Replay chunking and f32 normalization remain local. |
| `src/moe/safetensors/` | reference | `rmems/engram-parser` (feature `safetensors`; inspect half) | Reference inspector (#116). Corinth keeps HF config and mapped loading. The inspector is independent of the upstream copy. |
| `src/projector.rs` | stabilizing | `rmems-projector` | `ProjectionMode` surface is stable; `SpikingTernary` remains the live research path. |
| `src/funnel.rs` | reference | `Limen-Neural/neuromod` (`SparseGifHiddenLayer` only) | CPU GIF hidden layer is still shared with the broader runtime and validation path. #157 upstream-first (per #143): the SoA layer + batched `run()` shipped in neuromod 0.7.0 as `neuromod::gif_layer::SparseGifHiddenLayer` (Limen-Neural/neuromod#101), with bit-exact Corinth parity vectors pinned to this file (Limen-Neural/neuromod#144). neuromod reconstructs Corinth's fan-in topology through `from_topology` rather than porting the index formula. `src/funnel_neuromod_parity.rs` replays that fixture against the local copy so drift fails `--lib` tests. **The local copy stays**; adoption (pub-use façade, delete local impl) is a separate follow-up issue, gated on CPU-only buildability, the `NeuroModulators` collision from #143, and REPEAT_COUNT=2 determinism. `SignedSplitBankBridge` and `TelemetryFunnel` stay here. |
| `src/telemetry.rs` | stabilizing | `rmems-telemetry` | Telemetry encoding surface is small and stable. `TelemetrySnapshot` carries physical telemetry channels and timestamps. |
| `src/latent.rs` | stabilizing | `rmems-latent` | Dual-SAAQ emission is in place. Determinism and campaign validation remain the main graduation gate. |
| `src/gpu/*` | reference | `rmems-gpu` | Kernel sources and cust wrappers remain coupled to the reference repo build/runtime assumptions. Promotion is still blocked on portability and validation breadth. |
| `src/types.rs` | stabilizing | `rmems-types` | The externally-visible vocabulary: `TelemetrySnapshot`, `ModelFamily` (21 variants), `RoutingMode`, `ProjectionMode`, `CloudModelSpec`, `EMBEDDING_DIM`. Serde aliases are load-bearing for existing matrices, so any rename is a breaking change. |
| `src/error.rs` | stabilizing | `rmems-types` | `HybridError` is the crate-wide error type. Two `ProjectionMode` helpers in `types.rs` still return `Result<_, String>`, and `src/gpu` has an unbridged `GpuError`; unifying those is the graduation gate. |
| `src/experiment/` | reference | `rmems-experiment` | `RunMatrix` / `ExperimentManifest` / `ExperimentSummary` — the TOML matrix and `run_manifest.json` schemas. `RunMatrix` validates the matrix as a plan: `max_runtime_minutes` / `max_disk_gib` are declared budgets, not enforced caps (no runner loads a matrix). `ExperimentBundle` and `ExperimentWarning` are declared but never constructed. |
| `src/metric.rs` | reference | n/a | `pub(crate)` MSE helper. Its only caller is cuda-gated, and `examples/csv_replay.rs` carries a second copy. |
| `examples/support/config.rs` | reference | n/a | Intentionally stays here — it is the env-truth surface for the reference repo only. |

## Known blockers

- **Machine-local discovery root.** `examples/support/mod.rs` walks
  `$HOME/Downloads/SNN_Quantization`. Fine for the reference repo; must
  not be copied into any `rmems` crate.
- **Legacy routing-CSV fallback.** The runtime now supports
  `ModelConfig::gpu_routing_telemetry_path`, but any caller that leaves it
  unset still falls back to the CWD-relative filename
  `snn_gpu_routing_telemetry.csv`.
- **Build modes.** `--no-default-features` is the CPU-only path and omits the
  CUDA backend. `cuda` (the default) compiles the real `sm_120` backend and
  requires `nvcc`. `gpu-stub` implies `cuda` and always produces empty fatbins
  and a failing shim (even when `nvcc` is installed); it exposes the CUDA/cust
  API but cannot execute GPU work (`GpuAccelerator::is_ready()` is false under
  `cfg(gpu_stub)`), so it is neither CUDA parity nor a hardware test. It is not
  a no-CUDA build: enabling `cust` builds `cust_raw`, whose build script calls
  `find_cuda_helper::include_cuda()` and panics with "Could not find a cuda installation" when the host has no CUDA
  library layout. Hosted CPU CI uses the CPU-only mode, not `gpu-stub`. GGUF
  parsing remains unconditional and has no Cargo feature gate.
