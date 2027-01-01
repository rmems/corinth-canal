# Model lineup rollout batches

The MET issues below track the original onboarding batches. The linked TOML files list the models configured for each path today.

| Batch | Current inventory | Original issue scope |
|-------|-------------------|----------------------|
| A · Local GGUF routing | [GGUF lineup template](../configs/local_gguf_lineup.template.toml) | MET-50 Zaya, MET-51 GLM-4.6V-Flash, MET-53 Kimi-VL-A3B, MET-54 Marco-Nano |
| B · Local safetensors inspection | [Safetensors lineup template](../configs/local_safetensors_lineup.template.toml) | MET-55 Nemotron 3 Nano 4B, MET-56 Granite 3.1 A800M, MET-58 Trinity Nano |
| <a name="batch-c--cloud-model-metadata-stubs"></a>C · Cloud metadata | [Cloud inventory](../configs/saaq_cloud_lineup.toml) and [startup checks](CLOUD_MODELS.md) | MET-55 Nemotron 4B, MET-56 Granite, MET-57 Skywork, MET-58 Trinity, MET-59 Nemotron 8B, MET-60 GLM, MET-61 Kimi, MET-62 Gemma, MET-63 Zaya, MET-64 Marco |

Batch A routes MoE checkpoints. The GGUF template comments out the dense GLM-4.6V-Flash because it has no expert count. Kimi-VL-A3B uses the Moonlight-16B-A3B decoder even when the GGUF packaging tag is `deepseek2`. Batch B reads safetensors headers and emits manifests. Dioscuri-Cloud owns cloud execution.

## Required metadata per onboarding issue

Use the [model source verification checklist](MODEL_SOURCE_VERIFICATION_CHECKLIST.md) for identity, provenance, license, architecture, parameter counts, checkpoint and quantization formats, and runtime evidence. Record the rollout batch, the SAAQ version and telemetry source on the issue. For a cloud target, include the provider format and any required environment variable names.
