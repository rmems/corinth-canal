# Engram topology validation in Corinth Canal (RM-1884)

Static inspection only. These runs read checkpoint inventories and metadata through Corinth. They do not execute inference, and the placement record is not a behavioral fidelity or performance result.

## Dependency

- Corinth branch base: `origin/main` at `54d7a10562976e912304f6713c35af0e76129ac8`.
- Direct dependency: `engram-parser` from `https://github.com/rmems/engram-parser`, revision `5228247eb5edd017349d2461eafd2a0b9ced06d6` (merge of engram-parser PR #170). The crate version string at that revision is still `0.3.0`; this is the v0.4 development revision named by RM-1884, not a published 0.4 crate.
- `cortex-hybrid` 0.2.0 still resolves the crates.io `engram-parser` 0.3.0. The probe uses the direct git dependency.

Command:

```text
cargo build --no-default-features --example topology_probe --offline
cargo run --no-default-features --example topology_probe --offline -- <checkpoint> <output.json>
```

Environment: Windows, DESKTOP-4E1V5HV, cargo 1.99.1, rustc 1.99.1. CPU, `--no-default-features`.

## Fixtures

Pinned files under `C:\models`, SHA-256 checked against the Engram cross-format fixture manifest.

| Input | Path | SHA-256 |
|---|---|---|
| Qwen3-0.6B GGUF Q8_0 | `C:\models\qwen3-0.6b-gguf\Qwen3-0.6B-Q8_0.gguf` | `9465e63a22add5354d9bb4b99e90117043c7124007664907259bd16d043bb031` |
| Qwen3-0.6B Safetensors BF16 | `C:\models\qwen3-0.6b\model.safetensors` | `f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b` |
| OLMoE GGUF Q8_0 | `C:\models\olmoe-0125-instruct-gguf\OLMoE-1B-7B-0125-Instruct-Q8_0.gguf` | `d4e5c4f4925fc3b685b77f6f04a2647d964b768127d329a7cd421ca8e8259f39` |
| OLMoE Safetensors shard 1 | `C:\models\olmoe-0125-instruct\model-00001-of-00003.safetensors` | `61874210ca7c360f43f8c622cecc12441083d40190eae3b56bc9d6e1c0a30c1e` |
| OLMoE Safetensors shard 2 | `C:\models\olmoe-0125-instruct\model-00002-of-00003.safetensors` | `c523a43b8a17269d5fab33395048a83633f4d1d89c1958570cea738e2bbe80c9` |
| OLMoE Safetensors shard 3 | `C:\models\olmoe-0125-instruct\model-00003-of-00003.safetensors` | `97ae01e3519c52e63a018bca96ab17a89c4cd5cab1c6d742efed0fa5c0e2bb17` |
| OLMoE index | `C:\models\olmoe-0125-instruct\model.safetensors.index.json` | `0e2e1e0d8d357ac7af817cff28410c3dbad398f060c517a433e4076b2aae5579` |

Licenses in the manifest are Apache-2.0. Revisions: Qwen3 GGUF `23749fefcc72300e3a2ad315e1317431b06b590a`, Qwen3 Safetensors `c1899de289a04d12100db370d81485cdf75e47ca`, OLMoE GGUF `2ac1d27317927518c9ef7bd99f91f3f1e4ee288d`, OLMoE Safetensors `b89a7c4bc24fb9e55ce2543c9458ce0ca5c4650e`.

## Baseline consumption

| Input | Architecture hint | Discovered layers | Routers | Conditional components | Unassigned | Replay match |
|---|---|---|---|---|---|---|
| Qwen3 GGUF | qwen3 | 28 | 0 | 0 | 0 | yes |
| Qwen3 Safetensors | none recorded | 28 | 0 | 0 | 0 | yes |
| OLMoE GGUF | olmoe | 16 | 16 | 32 | 0 | yes |
| OLMoE Safetensors | none recorded | 16 | 16 | 1040 | 0 | yes |

Qwen3 components are embeddings, final norm, and 28 attention, norm, and MLP blocks. Safetensors also reports an output head, which matches the documented tied-embedding difference.

OLMoE GGUF reports 16 stacked expert components. OLMoE Safetensors reports 1024 routed experts, which is 16 layers times 64 experts. Declared expert count on the GGUF is 64. Top-8 is configuration only; no tokens were routed.

A second process wrote identical output for the Qwen3 GGUF and OLMoE Safetensors probes.

Output SHA-256:

- Qwen3 GGUF: `a7489039caff1514cb0a7e33d0d028eed81462ff6faba83ec165915978428f48`
- Qwen3 Safetensors: `3232de861ffed7deec81bc4d1fe5fd60de566a958da534c9d2b37d4f6ed4a80b`
- OLMoE GGUF: `a0800d93db3c4534f280eed2f7178b0cd67b87ba043b198803189551aca2e841`
- OLMoE Safetensors: `be535bd6563a24f3b9e8e42d979b216c770e771df0afe92816a25c0c3fd1afc0`

## Mapping rule

Dense and always-on components are placed on ANN. Routers and routed or stacked experts stay conditional and are not assigned to ANN or SNN. Unknown and ambiguous tensors stay unassigned. These four baselines had no unclassified tensors.

## Not covered here

The 18-input sweep, FrogNano, Ornith, Qwen3.5, and Qwen2.5 were not run through this probe. Safetensors inputs did not record an architecture hint. This does not close RM-1884 by itself if those remaining acceptance items are still required.
