# Cloud Model Lineup

Corinth validates model metadata at startup. Dioscuri-Cloud handles execution,
credentials, and infrastructure.

*Original onboarding guide by Goose agent (deepseek-v4-pro model).*

## Configuration

The shipped inventory lives in [configs/saaq_cloud_lineup.toml](../configs/saaq_cloud_lineup.toml).
[Rollout batches](model_lineup.md#batch-c--cloud-model-metadata-stubs) record the
original onboarding plan. The shipped entries specify weight formats and omit
`required_env_vars`, so none of them exercise the provider-availability guard.

`CLOUD_LINEUP_CONFIG` validates cloud metadata before local calibration. The
CUDA example below also needs a supported local checkpoint. Set `CHECKPOINT_PATH`
to an existing GGUF file or use a configured local lineup or autodiscovery.

```bash
# CPU checks for the shipped inventory and the guard's success and failure cases
cargo test --no-default-features --test examples_support_lineup cloud_

# CUDA runner with one local checkpoint and cloud metadata validation
LINEUP_CONFIG= SAFETENSORS_LINEUP_CONFIG= CHECKPOINT_PATH=/path/to/model.gguf \
CLOUD_LINEUP_CONFIG=configs/saaq_cloud_lineup.toml \
  cargo run --release --example saaq_latent_calibration
```

`cloud_lineup_shipped_inventory_parses` checks the actual inventory, including
unique slugs, HTTPS sources, recognized provider formats, and resolvable family
aliases. Verify the family against the checkpoint separately. The guard tests
use fixtures with declared variables.

## Fail-fast behaviour

[The parser](../examples/support/lineup.rs) warns about missing or empty
variables and keeps the entry. [RunConfig](../examples/support/config.rs)
then calls `cloud_execution_guard` for each entry and exits with status 1
if any requirement is unmet. The diagnostic names the slug and missing
variables. Keep credential values out of configs and artifacts.

## Required env vars by provider

The [inventory test](../tests/examples_support_lineup.rs) checks these formats
in the shipped inventory. Startup accepts custom `provider_format` strings
without checking this list. Compare custom entries with the table and declare
the variables to check in `required_env_vars`.

| Provider format | Required env vars (example names) |
|-----------------|-----------------------------------|
| `nvcf-nim` | `<PREFIX>_NIM_ENDPOINT`, `<PREFIX>_NIM_API_KEY` |
| `openai-compat` | `<PREFIX>_ENDPOINT`, `<PREFIX>_API_KEY` |
| `vertex-ai` | `VERTEX_AI_PROJECT_ID`, `VERTEX_AI_LOCATION`, `VERTEX_AI_ENDPOINT_ID` |
| `watsonx-saas` | `WATSONX_ENDPOINT`, `WATSONX_API_KEY`, `WATSONX_PROJECT_ID` |
| `fp8-safetensors` | `<PREFIX>_FP8_ENDPOINT`, `<PREFIX>_FP8_API_KEY` |
| `safetensors` | None in the shipped inventory |
