from __future__ import annotations

import ast
import math
import os
import sys
import tempfile
import tomllib
import types
import unittest
from contextlib import nullcontext
from pathlib import Path
from typing import Any, ClassVar
from unittest import mock

from benchmarks import load_manifest as exported_load_manifest
from benchmarks.models import (
    _BACKEND_HINT_FIELDS,
    _EXPLICIT_RUNTIMES,
    _FORMAT_NAMES_IN_RUNTIME_TABLE,
    _KNOWN_UNSUPPORTED_RUNTIMES,
    _RUNTIME_OVERRIDE_FIELD,
    BackendUnavailableError,
    HuggingFaceAdapter,
    LlamaCppAdapter,
    MockModelAdapter,
    VllmAdapter,
    _backend_from_artifact,
    _backend_from_runtime,
    _hf_trust_remote_code,
    _validate_generation,
    adapter_for_manifest,
    detect_backend,
    load_manifest,
)


def _normalized_value(value: Any) -> str:
    return str(value).strip().lower().replace("-", "_")


def _explicit_runtime_backend(entry: dict[str, Any]) -> str | None:
    """Backend named by an explicit runtime field, or None when there is none.

    Mirrors detect_backend's classification: `custom_artifact` is deferred,
    known-unsupported runtimes raise, and `gguf` is an artifact format despite
    sitting in the runtime table. Returns None when explicit runtimes disagree
    (detect_backend raises for those entries).
    """
    backends = set()
    for field in _BACKEND_HINT_FIELDS:
        raw = entry.get(field)
        if raw is None:
            continue
        value = _normalized_value(raw)
        if value == "custom_artifact" or value in _KNOWN_UNSUPPORTED_RUNTIMES:
            continue
        if value in _FORMAT_NAMES_IN_RUNTIME_TABLE:
            continue
        backend = _backend_from_runtime(value)
        if backend is not None:
            backends.add(backend)
    return backends.pop() if len(backends) == 1 else None


def _is_explicit_runtime_value(value: Any) -> bool:
    normalized = _normalized_value(value)
    if normalized == "custom_artifact" or normalized in _KNOWN_UNSUPPORTED_RUNTIMES:
        return False
    if normalized in _FORMAT_NAMES_IN_RUNTIME_TABLE:
        return False
    return _backend_from_runtime(normalized) is not None


def _standalone_field_backend(field: str, value: Any) -> str | None:
    """Backend a lone ``field`` resolves to, or None when it has no default.

    Returns None only for a documented value that cannot resolve alone
    (``custom_artifact``, ``sglang``): their standalone failure is a specific
    error, not a silent override. An unrecognised value raises AssertionError
    instead — its standalone failure is the generic "cannot detect inference
    backend" error, which must not be skipped the way custom_artifact's is,
    or a typo like ``format="safetensor"`` escapes when ``loader_hint``
    resolves the entry.
    """
    alone = {"model_id_or_local_path": "org/model", field: value}
    try:
        return detect_backend(alone)
    except ValueError as error:
        if "cannot detect inference backend" in str(error):
            raise AssertionError(
                f"{field}={value!r} matches no known runtime or artifact format"
            ) from error
        return None


class BackendDetectionTests(unittest.TestCase):
    def test_detects_gguf_and_safetensors(self) -> None:
        self.assertEqual(
            detect_backend({"path": "tiny.gguf", "source_format": "GGUF"}), "llama.cpp"
        )
        self.assertEqual(detect_backend({"path": "org/model", "source_format": "BF16"}), "vllm")

    def test_detects_suffixes_on_path_aliases(self) -> None:
        self.assertEqual(detect_backend({"model_path": "tiny.gguf"}), "llama.cpp")
        self.assertEqual(detect_backend({"artifact_path": "model.safetensors"}), "vllm")
        self.assertEqual(detect_backend({"model_id_or_path": "weights.gguf"}), "llama.cpp")
        self.assertEqual(detect_backend({"model_id_or_local_path": "shard.safetensors"}), "vllm")
        self.assertEqual(detect_backend({"checkpoint_path": "ckpt.safetensors"}), "vllm")

    def test_explicit_runtime_wins(self) -> None:
        manifest = {
            "path": "org/model",
            "source_format": "safetensors",
            "runtime_format": "transformers",
        }
        self.assertIsInstance(adapter_for_manifest(manifest), HuggingFaceAdapter)

    def test_unknown_metadata_has_actionable_error(self) -> None:
        with self.assertRaisesRegex(ValueError, "cannot detect inference backend"):
            detect_backend({"path": "model.bin"})

    def test_pathless_explicit_mock_manifest(self) -> None:
        adapter = adapter_for_manifest({"runtime_format": "mock"})
        self.assertIsInstance(adapter, MockModelAdapter)
        self.assertEqual(adapter.generate("hello"), "hello")


class PathAliasTests(unittest.TestCase):
    def test_adapter_accepts_canonical_path_fields(self) -> None:
        cases = {
            "model_id_or_path": "from-run-entry.gguf",
            "model_id_or_local_path": "from-adapter-config.gguf",
            "checkpoint_path": "from-experiment.gguf",
        }
        for field, value in cases.items():
            with self.subTest(field=field):
                adapter = LlamaCppAdapter({field: value})
                self.assertEqual(adapter.model_path, value)


class GenerationValidationTests(unittest.TestCase):
    def test_rejects_fractional_and_boolean_max_tokens(self) -> None:
        with self.assertRaisesRegex(ValueError, "integer"):
            _validate_generation({"max_tokens": 31.9})
        with self.assertRaisesRegex(ValueError, "integer"):
            _validate_generation({"max_tokens": True})

    def test_accepts_integer_max_tokens(self) -> None:
        max_tokens, _, _ = _validate_generation({"max_tokens": 64})
        self.assertEqual(max_tokens, 64)
        max_tokens, _, _ = _validate_generation({"max_tokens": "16"})
        self.assertEqual(max_tokens, 16)

    def test_rejects_non_finite_temperature(self) -> None:
        with self.assertRaisesRegex(ValueError, "finite"):
            _validate_generation({"temperature": math.nan})
        with self.assertRaisesRegex(ValueError, "finite"):
            _validate_generation({"temperature": math.inf})
        with self.assertRaisesRegex(ValueError, "finite"):
            _validate_generation({"temperature": -math.inf})


class TrustRemoteCodeTests(unittest.TestCase):
    def test_defaults_false_and_accepts_bool(self) -> None:
        self.assertFalse(_hf_trust_remote_code({}))
        self.assertFalse(_hf_trust_remote_code({"trust_remote_code": False}))
        self.assertTrue(_hf_trust_remote_code({"trust_remote_code": True}))

    def test_rejects_non_boolean_values(self) -> None:
        for value in ("false", "true", 1, 0, None):
            with self.subTest(value=value):
                with self.assertRaisesRegex(ValueError, "boolean"):
                    _hf_trust_remote_code({"trust_remote_code": value})


class OptionalBackendTests(unittest.TestCase):
    def test_llama_python_backend_generates_text(self) -> None:
        class FakeLlama:
            def __init__(self, **kwargs):
                self.kwargs = kwargs

            def __call__(self, prompt, **kwargs):
                return {"choices": [{"text": " real answer"}]}

        module = types.SimpleNamespace(Llama=FakeLlama)
        with mock.patch.dict(sys.modules, {"llama_cpp": module}):
            adapter = LlamaCppAdapter({"path": "tiny.gguf"})
            self.assertEqual(adapter.generate("question"), " real answer")

    def test_llama_python_forwards_top_p(self) -> None:
        calls: list[dict] = []

        class FakeLlama:
            def __init__(self, **kwargs):
                pass

            def __call__(self, prompt, **kwargs):
                calls.append(kwargs)
                return {"choices": [{"text": "sampled"}]}

        module = types.SimpleNamespace(Llama=FakeLlama)
        with mock.patch.dict(sys.modules, {"llama_cpp": module}):
            adapter = LlamaCppAdapter({"path": "tiny.gguf"})
            self.assertEqual(adapter.generate("question", top_p=0.7, temperature=0.8), "sampled")
        self.assertEqual(calls[0]["top_p"], 0.7)
        self.assertEqual(calls[0]["temperature"], 0.8)

    def test_llama_cli_forwards_top_p_and_honors_timeout(self) -> None:
        adapter = LlamaCppAdapter({"path": "tiny.gguf"})
        adapter._loaded = True
        adapter._mode = "cli"
        adapter._executable = "/opt/llama-cli"
        completed = mock.Mock(stdout="cli answer\n")
        with mock.patch("benchmarks.models.subprocess.run", return_value=completed) as run:
            text = adapter.generate("prompt", top_p=0.55, timeout=12)
        self.assertEqual(text, "cli answer")
        command = run.call_args.args[0]
        self.assertEqual(command[0], "llama-cli")
        self.assertEqual(run.call_args.kwargs["executable"], "/opt/llama-cli")
        self.assertIn("--top-p", command)
        self.assertEqual(command[command.index("--top-p") + 1], "0.55")
        self.assertIn("-no-cnv", command)
        self.assertEqual(run.call_args.kwargs["timeout"], 12)
        self.assertIsNotNone(run.call_args.kwargs.get("stdin"))
        self.assertFalse(run.call_args.kwargs["shell"])

    def test_llama_cli_empty_stdout_is_not_success(self) -> None:
        adapter = LlamaCppAdapter({"path": "tiny.gguf"})
        adapter._loaded = True
        adapter._mode = "cli"
        adapter._executable = "/opt/llama-cli"
        with mock.patch("benchmarks.models.subprocess.run", return_value=mock.Mock(stdout="  \n")):
            with self.assertRaisesRegex(RuntimeError, "empty output"):
                adapter.generate("prompt")

    def test_llama_cli_permission_error_is_unavailable(self) -> None:
        adapter = LlamaCppAdapter({"path": "tiny.gguf"})
        adapter._loaded = True
        adapter._mode = "cli"
        adapter._executable = "/opt/llama-cli"
        with mock.patch("benchmarks.models.subprocess.run", side_effect=PermissionError("denied")):
            with self.assertRaisesRegex(BackendUnavailableError, "not executable"):
                adapter.generate("prompt")

    def test_explicit_non_executable_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            exe = Path(tmp) / "llama-cli"
            exe.write_text("#!/bin/sh\necho hi\n", encoding="utf-8")
            # Windows chmod only controls the read-only attribute.
            exe.chmod(0o644)
            denied = mock.patch.object(os, "access", return_value=False)
            with (
                denied if os.name == "nt" else nullcontext() as access,
                mock.patch("benchmarks.models.importlib.import_module", side_effect=ImportError),
                self.assertRaisesRegex(BackendUnavailableError, "not executable"),
            ):
                LlamaCppAdapter({"path": "tiny.gguf"}, executable=str(exe)).load()
            if access is not None:
                access.assert_called_once_with(exe, os.X_OK)

    def test_generate_after_failed_load_is_unavailable(self) -> None:
        adapter = LlamaCppAdapter({"path": "tiny.gguf"})
        del adapter._mode
        with mock.patch.object(
            adapter, "load", side_effect=BackendUnavailableError("missing runtime")
        ):
            with self.assertRaises(BackendUnavailableError):
                adapter.generate("prompt")

    def test_generate_without_mode_is_unavailable(self) -> None:
        adapter = LlamaCppAdapter({"path": "tiny.gguf"})
        adapter._loaded = True
        adapter._mode = None
        with self.assertRaisesRegex(BackendUnavailableError, "did not finish loading"):
            adapter.generate("prompt")

    def test_does_not_treat_main_on_path_as_llama_cli(self) -> None:
        def fake_which(name: str) -> str | None:
            if name == "main":
                return "/usr/bin/main"
            return None

        with mock.patch("benchmarks.models.shutil.which", side_effect=fake_which):
            with mock.patch("benchmarks.models.importlib.import_module", side_effect=ImportError):
                with self.assertRaisesRegex(BackendUnavailableError, "llama-cli"):
                    LlamaCppAdapter({"path": "tiny.gguf"}).load()

    def test_vllm_backend_generates_text(self) -> None:
        class FakeLLM:
            def __init__(self, **kwargs):
                pass

            def generate(self, prompts, params, use_tqdm):
                return [types.SimpleNamespace(outputs=[types.SimpleNamespace(text="answer")])]

        module = types.SimpleNamespace(LLM=FakeLLM, SamplingParams=lambda **kwargs: kwargs)
        with mock.patch.dict(sys.modules, {"vllm": module}):
            adapter = VllmAdapter({"path": "tiny-model"})
            self.assertEqual(adapter.predict("question"), "answer")

    def test_missing_dependency_is_wrapped(self) -> None:
        with mock.patch("benchmarks.models.shutil.which", return_value=None):
            with mock.patch("benchmarks.models.importlib.import_module", side_effect=ImportError):
                with self.assertRaisesRegex(BackendUnavailableError, "llama-cpp-python"):
                    LlamaCppAdapter({"path": "tiny.gguf"}).load()


class PackageExportTests(unittest.TestCase):
    def test_load_manifest_is_exported(self) -> None:
        self.assertIs(exported_load_manifest, load_manifest)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "manifest.json"
            path.write_text('{"runtime_format": "mock"}', encoding="utf-8")
            self.assertEqual(load_manifest(path)["runtime_format"], "mock")


class DetectBackendProducerShapesTest(unittest.TestCase):
    """`detect_backend` must accept what the Rust producers actually emit.

    These are literal producer-shaped dicts, not adapter-shaped fixtures. The
    previous implementation keyed off `runtime_format`, which nothing in this
    repository writes, so every one of these raised ValueError.
    """

    def test_run_manifest_checkpoint_format_gguf(self):
        # ExperimentManifest -> run_manifest.json
        manifest = {"checkpoint_format": "gguf", "checkpoint_path": "/models/m.gguf"}
        self.assertEqual(detect_backend(manifest), "llama.cpp")

    def test_run_manifest_checkpoint_format_safetensors(self):
        manifest = {"checkpoint_format": "safetensors", "checkpoint_path": "/models/dir"}
        self.assertEqual(detect_backend(manifest), "vllm")

    def test_run_matrix_source_format(self):
        self.assertEqual(
            detect_backend({"source_format": "gguf", "path": "/models/m.gguf"}),
            "llama.cpp",
        )

    def test_model_adapter_config_format_and_loader_hint(self):
        # ModelAdapterConfig carries `format` and `loader_hint`; every entry on
        # disk sets loader_hint to an artifact format, not a runtime name.
        entry = {
            "model_family": "olmoe",
            "model_id_or_local_path": "/models/olmoe",
            "format": "safetensors",
            "loader_hint": "safetensors",
        }
        self.assertEqual(detect_backend(entry), "vllm")

    def test_runtime_format_still_overrides_artifact_metadata(self):
        manifest = {
            "runtime_format": "vllm",
            "checkpoint_format": "gguf",
            "path": "/models/m.gguf",
        }
        self.assertEqual(detect_backend(manifest), "vllm")

    def test_custom_artifact_still_resolves_from_a_path_suffix(self):
        # Raising as soon as custom_artifact is seen would reject manifests
        # that previously resolved via the path.
        manifest = {"source_format": "custom_artifact", "path": "/models/m.gguf"}
        self.assertEqual(detect_backend(manifest), "llama.cpp")

    def test_sglang_is_named_as_unsupported(self):
        # Documented in the loader_hint domain of model_adapter_configs.toml
        # but has no adapter here.
        with self.assertRaises(ValueError) as ctx:
            detect_backend({"loader_hint": "sglang", "path": "/models/x"})
        self.assertIn("sglang", str(ctx.exception))
        self.assertIn("no adapter", str(ctx.exception))

    def test_unsupported_runtime_is_not_replaced_by_another_field(self):
        # loader_hint asks for sglang; format alone would pick vLLM. Running
        # vLLM silently would ignore the explicit request.
        entry = {"loader_hint": "sglang", "format": "safetensors", "path": "/models/x"}
        with self.assertRaises(ValueError) as ctx:
            detect_backend(entry)
        self.assertTrue(str(ctx.exception).startswith("loader_hint 'sglang' has no adapter"))
        self.assertEqual(detect_backend({**entry, "runtime_format": "vllm"}), "vllm")

    def test_conflicting_artifact_formats_without_a_runtime_raise(self):
        entry = {"loader_hint": "gguf", "format": "safetensors", "path": "/models/x"}
        with self.assertRaises(ValueError) as ctx:
            detect_backend(entry)
        message = str(ctx.exception)
        self.assertIn("conflicting artifact format metadata", message)
        self.assertIn("loader_hint='gguf' -> llama.cpp", message)
        self.assertIn("format='safetensors' -> vllm", message)
        self.assertIn("runtime_format", message)
        self.assertEqual(detect_backend({**entry, "runtime_format": "llama.cpp"}), "llama.cpp")

    def test_conflicting_explicit_runtimes_raise(self):
        entry = {"loader_hint": "vllm", "source_format": "transformers", "path": "/models/x"}
        with self.assertRaises(ValueError) as ctx:
            detect_backend(entry)
        message = str(ctx.exception)
        self.assertIn("conflicting runtime metadata", message)
        self.assertIn("loader_hint='vllm' -> vllm", message)
        self.assertIn("source_format='transformers' -> huggingface", message)

    def test_explicit_runtime_beats_an_artifact_format_default(self):
        # safetensors -> vllm is only a default; a named runtime that loads the
        # same artifact is not a conflict (Blocks/Devin review on #246).
        cases = [
            ({"loader_hint": "transformers", "format": "safetensors"}, "huggingface"),
            ({"loader_hint": "hf", "source_format": "safetensors"}, "huggingface"),
            ({"loader_hint": "transformers", "checkpoint_format": "safetensors"}, "huggingface"),
            ({"source_format": "hf", "checkpoint_format": "safetensors"}, "huggingface"),
            ({"loader_hint": "vllm", "format": "gguf"}, "vllm"),
        ]
        for fields, backend in cases:
            with self.subTest(**fields):
                self.assertEqual(detect_backend({**fields, "path": "/models/x"}), backend)

    def test_agreeing_fields_still_resolve(self):
        entry = {"loader_hint": "vllm", "format": "safetensors", "path": "/models/x"}
        self.assertEqual(detect_backend(entry), "vllm")
        entry = {"checkpoint_format": "gguf", "source_format": "q8_0", "path": "/models/x"}
        self.assertEqual(detect_backend(entry), "llama.cpp")

    def test_unrecognised_values_are_echoed_in_the_error(self):
        with self.assertRaises(ValueError) as ctx:
            detect_backend({"source_format": "mystery", "path": "model.bin"})
        message = str(ctx.exception)
        self.assertIn("mystery", message)
        self.assertIn("source_format", message)

    def test_custom_artifact_gets_an_explanatory_error(self):
        with self.assertRaises(ValueError) as ctx:
            detect_backend({"source_format": "custom_artifact", "path": "/models/x"})
        message = str(ctx.exception)
        self.assertIn("custom_artifact", message)
        self.assertIn("runtime_format", message)
        # Actionable: names the values runtime_format accepts.
        for runtime in ("llama.cpp", "vllm", "huggingface"):
            self.assertIn(runtime, message)

    def test_custom_artifact_runtime_override_is_the_documented_fix(self):
        manifest = {"source_format": "custom_artifact", "path": "/models/x"}
        with self.assertRaises(ValueError):
            detect_backend(manifest)
        self.assertEqual(detect_backend({**manifest, "runtime_format": "vllm"}), "vllm")

    def test_unknown_metadata_names_the_fields_it_looked_at(self):
        with self.assertRaises(ValueError) as ctx:
            detect_backend({"path": "/models/mystery.bin.xz"})
        message = str(ctx.exception)
        self.assertIn("checkpoint_format", message)
        self.assertIn("runtime_format", message)


class HuggingFaceAdapterBehaviourTest(unittest.TestCase):
    """`HuggingFaceAdapter.load`/`generate` were only assertIsInstance-checked.

    Both `trust_remote_code` call sites and the prompt-stripping decode had no
    behavioural coverage, unlike the llama.cpp and vLLM adapters.
    """

    def test_trust_remote_code_reaches_both_from_pretrained_calls(self):
        calls = {}

        tokenizer = mock.MagicMock()
        encoded = mock.MagicMock()
        encoded.to.return_value = encoded
        encoded.__getitem__.return_value = [[1, 2, 3]]
        tokenizer.return_value = encoded
        tokenizer.decode.return_value = "the prompt and then the completion"
        tokenizer.eos_token_id = 0

        model = mock.MagicMock()
        model.generate.return_value = [[1, 2, 3, 4]]
        model.device = "cpu"

        def tok_from_pretrained(path, **kwargs):
            calls["tokenizer"] = kwargs
            return tokenizer

        def model_from_pretrained(path, **kwargs):
            calls["model"] = kwargs
            return model

        stub = types.ModuleType("transformers")
        stub.AutoTokenizer = mock.MagicMock()
        stub.AutoTokenizer.from_pretrained = tok_from_pretrained
        stub.AutoModelForCausalLM = mock.MagicMock()
        stub.AutoModelForCausalLM.from_pretrained = model_from_pretrained

        with mock.patch.dict(sys.modules, {"transformers": stub}):
            adapter = HuggingFaceAdapter(
                {"model_id_or_local_path": "/models/x", "format": "safetensors"},
                trust_remote_code=True,
            )
            adapter.load()

        self.assertTrue(calls["tokenizer"].get("trust_remote_code"))
        self.assertTrue(calls["model"].get("trust_remote_code"))

    def test_trust_remote_code_defaults_to_false_at_both_call_sites(self):
        calls = {}

        def tok_from_pretrained(path, **kwargs):
            calls["tokenizer"] = kwargs
            return _FakeHfTokenizer(prompt_ids=[])

        def model_from_pretrained(path, **kwargs):
            calls["model"] = kwargs
            return _FakeHfModel(output=[])

        stub = types.ModuleType("transformers")
        stub.AutoTokenizer = types.SimpleNamespace(from_pretrained=tok_from_pretrained)
        stub.AutoModelForCausalLM = types.SimpleNamespace(from_pretrained=model_from_pretrained)
        with mock.patch.dict(sys.modules, {"transformers": stub}):
            HuggingFaceAdapter({"model_id_or_local_path": "/models/x"}).load()
        self.assertIs(calls["tokenizer"]["trust_remote_code"], False)
        self.assertIs(calls["model"]["trust_remote_code"], False)

    def _loaded_adapter(self, model: _FakeHfModel, tokenizer: _FakeHfTokenizer, **options):
        stub: Any = types.ModuleType("transformers")
        stub.AutoTokenizer = types.SimpleNamespace(from_pretrained=lambda path, **kw: tokenizer)
        stub.AutoModelForCausalLM = types.SimpleNamespace(from_pretrained=lambda path, **kw: model)
        with mock.patch.dict(sys.modules, {"transformers": stub}):
            adapter = HuggingFaceAdapter({"model_id_or_local_path": "/models/x"}, **options)
            adapter.load()
        return adapter

    def test_generate_moves_inputs_to_model_device_and_strips_the_prompt(self):
        tokenizer = _FakeHfTokenizer(prompt_ids=[11, 12, 13])
        model = _FakeHfModel(output=[11, 12, 13, 21, 22], device="cuda:0")
        adapter = self._loaded_adapter(model, tokenizer)

        text = adapter.generate("question", max_tokens=8)

        self.assertEqual(tokenizer.encoded.moved_to, "cuda:0")
        # Only the tokens after the prompt are decoded.
        self.assertEqual(tokenizer.decoded, [([21, 22], True)])
        self.assertEqual(text, "decoded:21,22")
        kwargs = model.generate_kwargs
        self.assertEqual(kwargs["max_new_tokens"], 8)
        self.assertEqual(kwargs["input_ids"].ids, [11, 12, 13])

    def test_generate_is_greedy_at_zero_temperature(self):
        tokenizer = _FakeHfTokenizer(prompt_ids=[1])
        model = _FakeHfModel(output=[1, 2])
        adapter = self._loaded_adapter(model, tokenizer)

        adapter.generate("q")

        kwargs = model.generate_kwargs
        self.assertFalse(kwargs["do_sample"])
        # transformers warns when temperature != 1.0 with do_sample=False.
        self.assertEqual(kwargs["temperature"], 1.0)

    def test_generate_samples_and_forwards_top_p_above_zero_temperature(self):
        tokenizer = _FakeHfTokenizer(prompt_ids=[1])
        model = _FakeHfModel(output=[1, 2])
        adapter = self._loaded_adapter(model, tokenizer)

        adapter.generate("q", temperature=0.7, top_p=0.9)

        kwargs = model.generate_kwargs
        self.assertTrue(kwargs["do_sample"])
        self.assertEqual(kwargs["temperature"], 0.7)
        self.assertEqual(kwargs["top_p"], 0.9)

    def test_generate_skips_device_move_for_a_parameterless_model(self):
        tokenizer = _FakeHfTokenizer(prompt_ids=[1])
        model = _FakeHfModel(output=[1, 2], device=None)
        adapter = self._loaded_adapter(model, tokenizer)

        adapter.generate("q")

        self.assertIsNone(tokenizer.encoded.moved_to)

    def test_unsupported_from_pretrained_options_are_dropped_with_a_warning(self):
        captured = {}
        stub = types.ModuleType("transformers")
        stub.AutoTokenizer = types.SimpleNamespace(from_pretrained=lambda path, **kw: None)

        def model_from_pretrained(path, **kw):
            captured.update(kw)
            return _FakeHfModel([])

        stub.AutoModelForCausalLM = types.SimpleNamespace(from_pretrained=model_from_pretrained)
        with mock.patch.dict(sys.modules, {"transformers": stub}):
            adapter = HuggingFaceAdapter(
                {"model_id_or_local_path": "/models/x"},
                torch_dtype="bfloat16",
                not_a_real_option=1,
            )
            with self.assertWarnsRegex(UserWarning, "not_a_real_option"):
                adapter.load()
        self.assertEqual(captured, {"trust_remote_code": False, "torch_dtype": "bfloat16"})

    def test_missing_transformers_is_unavailable(self):
        with mock.patch("benchmarks.models.importlib.import_module", side_effect=ImportError):
            with self.assertRaisesRegex(BackendUnavailableError, "transformers"):
                HuggingFaceAdapter({"model_id_or_local_path": "/models/x"}).load()


class _FakeIds:
    def __init__(self, ids: list[int]) -> None:
        self.ids = ids
        self.shape = (1, len(ids))


class _FakeEncoding(dict):
    """Mimics transformers.BatchEncoding: a mapping with a ``.to(device)``."""

    def __init__(self, ids: list[int]) -> None:
        super().__init__(input_ids=_FakeIds(ids))
        self.moved_to = None

    def to(self, device):
        self.moved_to = device
        return self


class _FakeHfTokenizer:
    def __init__(self, prompt_ids: list[int]) -> None:
        self.prompt_ids = prompt_ids
        self.encoded: _FakeEncoding | None = None
        self.decoded: list[tuple[list[int], bool]] = []

    def __call__(self, prompt, return_tensors):
        self.encoded = _FakeEncoding(self.prompt_ids)
        return self.encoded

    def decode(self, ids, skip_special_tokens):
        self.decoded.append((list(ids), skip_special_tokens))
        return "decoded:" + ",".join(str(i) for i in ids)


class _FakeHfModel:
    def __init__(self, output: list[int], device: str | None = "cpu") -> None:
        self.output = output
        self.device = device
        self.generate_kwargs: dict | None = None

    def parameters(self):
        if self.device is None:
            return iter(())
        return iter([types.SimpleNamespace(device=self.device)])

    def generate(self, **kwargs):
        self.generate_kwargs = kwargs
        return [self.output]


_REPO_ROOT = Path(__file__).resolve().parents[2]
_ADAPTER_CONFIGS = _REPO_ROOT / "configs" / "model_adapter_configs.toml"
_KNOWN_BACKENDS = {"llama.cpp", "vllm", "huggingface", "mock"}

# Value domains documented in the header of configs/model_adapter_configs.toml:
#   format       "gguf" | "safetensors" | "custom_artifact"
#   loader_hint  "gguf" | "safetensors" | "vllm" | "sglang"
# Hint fields without a documented per-field domain accept any value the
# detection tables in benchmarks.models recognise.
_DOCUMENTED_FIELD_VALUES: dict[str, frozenset[str]] = {
    "format": frozenset({"gguf", "safetensors", "custom_artifact"}),
    "loader_hint": frozenset({"gguf", "safetensors", "vllm", "sglang"}),
}


def _recognized_hint_value(value: Any) -> bool:
    """True when detect_backend's own rules recognise ``value`` as a hint.

    Mirrors the per-field classification in detect_backend: deferred
    ``custom_artifact``, known-unsupported runtimes, explicit runtime names,
    and artifact formats via _backend_from_artifact, which accepts the exact
    table values plus the ``safetensors`` prefix rule, so variants like
    ``safetensors-fp16`` count. The ``.gguf``/``.safetensors`` suffix checks
    in _backend_from_artifact apply only to the model path, which is passed
    as "" here, so a hint value such as ``weights.gguf`` is not recognised.
    """
    normalized = _normalized_value(value)
    if normalized == "custom_artifact" or normalized in _KNOWN_UNSUPPORTED_RUNTIMES:
        return True
    if normalized not in _FORMAT_NAMES_IN_RUNTIME_TABLE and _backend_from_runtime(normalized):
        return True
    return _backend_from_artifact(normalized, "") is not None


class ModelAdapterConfigDetectionTest(unittest.TestCase):
    """Every `[[adapter]]` entry on disk must resolve or fail specifically.

    `configs/model_adapter_configs.toml` is the real producer of `format` and
    `loader_hint`. Before GH#182 all 20 entries raised the generic
    "cannot detect inference backend"; this drives the actual file, so a new
    entry with an unsupported value fails here with a message naming it.
    """

    entries: ClassVar[list[dict[str, Any]]]

    @classmethod
    def setUpClass(cls) -> None:
        with _ADAPTER_CONFIGS.open("rb") as handle:
            cls.entries = tomllib.load(handle).get("adapter", [])

    def test_file_has_adapter_entries(self):
        self.assertGreater(len(self.entries), 0, f"no [[adapter]] entries in {_ADAPTER_CONFIGS}")

    def test_every_entry_resolves_or_names_its_unsupported_value(self):
        for entry in self.entries:
            family = entry.get("model_family", "<unnamed>")
            with self.subTest(model_family=family):
                try:
                    backend = detect_backend(entry)
                except ValueError as error:
                    message = str(error)
                    self.assertNotIn("cannot detect inference backend", message)
                    offending = {entry.get("format"), entry.get("loader_hint")} - {None}
                    # With neither field set there is no value to name; the
                    # not-generic and runtime_format checks still apply.
                    if offending:
                        self.assertTrue(
                            any(value in message for value in offending),
                            f"{family}: error does not name {offending}: {message}",
                        )
                    self.assertIn("runtime_format", message)
                else:
                    self.assertIn(backend, _KNOWN_BACKENDS)

    def test_entries_resolve_to_the_runtime_their_format_implies(self):
        # Artifact formats only supply a default backend; an explicit runtime
        # (e.g. loader_hint="vllm" with format="gguf") decides instead, so the
        # expected backend is computed with detect_backend's precedence.
        artifact_defaults = {"gguf": "llama.cpp", "safetensors": "vllm"}
        for entry in self.entries:
            explicit = _explicit_runtime_backend(entry)
            if explicit is not None:
                expected_backend = explicit
            else:
                if entry.get("format") not in artifact_defaults:
                    continue
                expected_backend = artifact_defaults[entry["format"]]
            with self.subTest(model_family=entry.get("model_family")):
                # No skip for loader_hint != format: a conflicting hint now
                # raises, so it fails here instead of changing the runtime.
                self.assertEqual(detect_backend(entry), expected_backend)

    def test_no_field_of_an_entry_is_silently_overridden(self):
        for entry in self.entries:
            try:
                backend = detect_backend(entry)
            except ValueError:
                continue  # the specific-message test above covers raising entries
            explicit = _explicit_runtime_backend(entry)
            for field in ("format", "loader_hint"):
                if field not in entry:
                    continue
                # An artifact format is only a default: when an explicit
                # runtime elsewhere in the entry decides the backend, the
                # format alone legitimately resolves differently.
                if explicit is not None and not _is_explicit_runtime_value(entry[field]):
                    continue
                with self.subTest(model_family=entry.get("model_family"), field=field):
                    alone_backend = _standalone_field_backend(field, entry[field])
                    if alone_backend is None:
                        # A documented value with no standalone default
                        # (custom_artifact, sglang) cannot resolve alone;
                        # that is not a silent override. An unrecognised
                        # value raises AssertionError inside the helper.
                        continue
                    self.assertEqual(alone_backend, backend)

    def test_entry_assertions_follow_explicit_runtime_precedence(self):
        # loader_hint="vllm" + format="gguf": the explicit runtime decides, so
        # the entry assertions must expect vllm, not the gguf default
        # (CodeRabbit review on #246).
        entry = {"model_family": "hypothetical", "format": "gguf", "loader_hint": "vllm"}
        self.assertEqual(_explicit_runtime_backend(entry), "vllm")
        self.assertTrue(_is_explicit_runtime_value(entry["loader_hint"]))
        self.assertFalse(_is_explicit_runtime_value(entry["format"]))
        self.assertEqual(detect_backend(entry), "vllm")

    def test_entry_field_values_stay_within_the_documented_domains(self):
        # Every artifact/runtime field set on a real entry must hold a value
        # detect_backend can recognise. format and loader_hint additionally
        # stay inside the domains documented in the TOML header; the other
        # hint fields accept any value the detection tables know. This is
        # what flags a typo like format="safetensor" even when loader_hint
        # resolves the entry (review on #246).
        for entry in self.entries:
            family = entry.get("model_family", "<unnamed>")
            for field in _BACKEND_HINT_FIELDS:
                if field not in entry:
                    continue
                value = _normalized_value(entry[field])
                allowed = _DOCUMENTED_FIELD_VALUES.get(field)
                with self.subTest(model_family=family, field=field, value=value):
                    if allowed is not None:
                        self.assertIn(value, allowed)
                    else:
                        self.assertTrue(
                            _recognized_hint_value(entry[field]),
                            f"{field}={value!r} matches no runtime or artifact format "
                            "detect_backend recognises",
                        )
            if _RUNTIME_OVERRIDE_FIELD in entry:
                value = _normalized_value(entry[_RUNTIME_OVERRIDE_FIELD])
                with self.subTest(model_family=family, field=_RUNTIME_OVERRIDE_FIELD, value=value):
                    self.assertIn(value, set(_EXPLICIT_RUNTIMES))

    def test_unknown_format_is_flagged_when_loader_hint_resolves(self):
        # Regression for the #246 review: format="safetensor" is a typo, but
        # loader_hint="safetensors" resolves the entry, and the agreement
        # test used to skip the standalone ValueError just like it skips
        # custom_artifact, which has no default.
        entry = {
            "model_family": "hypothetical",
            "format": "safetensor",
            "loader_hint": "safetensors",
        }
        self.assertEqual(detect_backend(entry), "vllm")
        self.assertIsNone(_explicit_runtime_backend(entry))
        with self.assertRaises(AssertionError):
            _standalone_field_backend("format", entry["format"])

    def test_safetensors_prefixed_hint_values_match_the_detector(self):
        # Review on #246: _backend_from_artifact accepts any "safetensors*"
        # value via its prefix rule, so the domain check must accept
        # checkpoint_format="safetensors-fp16" too — while a value the
        # detector does not recognise ("safetensorz") stays rejected.
        entry = {
            "model_family": "hypothetical",
            "checkpoint_format": "safetensors-fp16",
            "loader_hint": "vllm",
        }
        self.assertTrue(_recognized_hint_value(entry["checkpoint_format"]))
        self.assertEqual(detect_backend(entry), "vllm")
        # loader_hint="vllm" alone would give vllm, so also pin the
        # standalone recognition of the prefixed format (review on #246).
        self.assertEqual(
            detect_backend(
                {"model_id_or_local_path": "org/model", "checkpoint_format": "safetensors-fp16"}
            ),
            "vllm",
        )
        self.assertEqual(_standalone_field_backend("checkpoint_format", "safetensors-fp16"), "vllm")

        self.assertFalse(_recognized_hint_value("safetensorz"))
        with self.assertRaises(AssertionError):
            _standalone_field_backend("checkpoint_format", "safetensorz")

    def test_documented_value_domain_resolves_or_fails_specifically(self):
        # The header of model_adapter_configs.toml documents these domains:
        #   format       "gguf" | "safetensors" | "custom_artifact"
        #   loader_hint  "gguf" | "safetensors" | "vllm" | "sglang"
        resolves = {
            ("format", "gguf"): "llama.cpp",
            ("format", "safetensors"): "vllm",
            ("loader_hint", "gguf"): "llama.cpp",
            ("loader_hint", "safetensors"): "vllm",
            ("loader_hint", "vllm"): "vllm",
        }
        for (field, value), backend in resolves.items():
            with self.subTest(field=field, value=value):
                entry = {"model_id_or_local_path": "org/model", field: value}
                self.assertEqual(detect_backend(entry), backend)
        for field, value in (("format", "custom_artifact"), ("loader_hint", "sglang")):
            with self.subTest(field=field, value=value):
                entry = {"model_id_or_local_path": "org/model", field: value}
                with self.assertRaises(ValueError) as ctx:
                    detect_backend(entry)
                message = str(ctx.exception)
                # A prefix, not a substring: "format " also occurs inside the
                # "runtime_format " remedy text every one of these errors has.
                self.assertTrue(
                    message.startswith(f"{field} {value!r}"),
                    f"error does not attribute {value!r} to {field}: {message}",
                )
                self.assertIn("runtime_format", message)


class LlamaCppLoadedStateChecksTest(unittest.TestCase):
    """The two former `assert`s in `LlamaCppAdapter.generate` are real checks.

    `python -O` strips asserts, which would have turned the documented
    BackendUnavailableError into an AttributeError/TypeError on the next line.
    """

    def test_python_mode_without_a_model_is_unavailable(self):
        adapter = LlamaCppAdapter({"path": "tiny.gguf"})
        adapter._loaded = True
        adapter._mode = "python"
        adapter._model = None
        with self.assertRaisesRegex(BackendUnavailableError, "holds no model"):
            adapter.generate("prompt")

    def test_cli_mode_without_an_executable_is_unavailable(self):
        adapter = LlamaCppAdapter({"path": "tiny.gguf"})
        adapter._loaded = True
        adapter._mode = "cli"
        adapter._executable = None
        with mock.patch("benchmarks.models.subprocess.run") as run:
            with self.assertRaisesRegex(BackendUnavailableError, "holds no executable"):
                adapter.generate("prompt")
        run.assert_not_called()

    def test_models_has_nothing_python_optimize_would_strip(self):
        # `python -O` removes `assert` statements and `if __debug__:` blocks
        # and changes nothing else. With neither present in models.py, the two
        # tests above hold unchanged under -O.
        source_path = _REPO_ROOT / "benchmarks" / "models.py"
        tree = ast.parse(source_path.read_text(encoding="utf-8"), filename=str(source_path))
        stripped = [
            f"line {node.lineno}"
            for node in ast.walk(tree)
            if isinstance(node, ast.Assert)
            or (isinstance(node, ast.Name) and node.id == "__debug__")
        ]
        self.assertEqual(stripped, [], "models.py has code that python -O strips")


if __name__ == "__main__":
    unittest.main()
