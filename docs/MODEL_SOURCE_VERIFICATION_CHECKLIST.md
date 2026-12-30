# Model Source Verification Checklist

Pre-onboarding verification gate. Every candidate model must pass this
checklist before its metadata is added to runtime configs, docs, or smoke-test
plans.

---

*Documentation authored by Goose agent (deepseek-v4-pro model) for the
LLM-models-onboarding branch.*

## 1. Identity and provenance

- [ ] Official provider name verified (not a mirror or third-party redistribution).
- [ ] Canonical model ID matches provider documentation.
- [ ] Model card URL points to the official source (Hugging Face, provider docs, etc.).
- [ ] The checkpoint file's embedded metadata (`general.architecture`,
      `general.name`) matches the claimed identity.

**Evidence required:** Link to model card or provider documentation.

## 2. Architecture and packaging

- [ ] Dense or MoE classification confirmed from provider documentation.
- [ ] Active parameter count verified against official specification.
- [ ] Total parameter count verified against official specification.
- [ ] Checkpoint format (GGUF, safetensors, other) confirmed.
- [ ] Quantization format confirmed from file header metadata, not filename suffix.
- [ ] For GGUF: `general.file_type` and tensor `ggml_type` values inspected.
- [ ] For safetensors: header inspected for tensor dtypes and shapes.

**Evidence required:** GGUF probe output or safetensors manifest summary.

## 3. Legal and access constraints

- [ ] License identified and compatible with repository usage terms.
- [ ] Access restrictions documented (gated, open, research-only, etc.).
- [ ] No redistribution restrictions that would conflict with the repository
      license.
- [ ] Attribution requirements noted if applicable.

**Evidence required:** License field from model card or provider documentation.

## 4. Runtime fit

- [ ] If local GGUF: model family recognized by `infer_family()` in
      `src/moe/adapter.rs`, or a new family variant has been added.
- [ ] If local GGUF: routing tensor exists and is accessible via the checkpoint
      reader.
- [ ] If local safetensors: manifest inspection succeeds without errors.
- [ ] For cloud entries, check the [provider format](CLOUD_MODELS.md#required-env-vars-by-provider)
      and document any required variable names. Update the inventory test
      and provider table together when adding a format.
- [ ] VRAM / storage assumptions documented if known.

**Evidence required:** `cargo check` clean, manifest or probe output.

## 5. Documentation

- [ ] Model added to the appropriate lineup config:
  - Local GGUF → `configs/local_gguf_lineup.template.toml` copied locally to `configs/local_gguf_lineup.toml` (gitignored; never commit absolute paths)
  - Local safetensors → `configs/local_safetensors_lineup.template.toml` copied locally to `configs/safetensors_lineup.toml`
  - Cloud → `configs/saaq_cloud_lineup.toml`
- [ ] Slug follows directory-safe naming convention.
- [ ] Family slug matches the GGUF architecture or the closest known family.
- [ ] Onboarding issue records its [rollout batch and SAAQ scope](model_lineup.md#required-metadata-per-onboarding-issue).
- [ ] `docs/RUN_PROFILES.md` updated if a new run profile is added.

## 6. Lightweight validation

- [ ] `cargo check --no-default-features` passes.
- [ ] `cargo test --no-default-features` passes.
- [ ] For GGUF validation, clear `SAFETENSORS_LINEUP_CONFIG` and
      `CLOUD_LINEUP_CONFIG` in the shell and `.env.local`. For one checkpoint,
      also clear `LINEUP_CONFIG` and set `CHECKPOINT_PATH`. For a lineup, set
      `LINEUP_CONFIG` and `LINEUP_STRICT=1`. Run the CUDA
      [`just synapse-diag-strict` recipe](RUN_PROFILES.md#synapse-diagnostic).
      Require exit 0 and verify that `<output_root>/synapse_diagnostic.json`
      has a row for each intended checkpoint and every row omits `error`.
- [ ] For local safetensors, generate the [header manifest](RUN_PROFILES.md#safetensors-manifest)
      and verify the tensor names, dtypes, and shapes.
- [ ] For cloud entries, run the [CPU lineup checks](CLOUD_MODELS.md#configuration).
      To verify startup failure, use a lineup with a declared variable left unset.
