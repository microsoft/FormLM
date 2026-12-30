# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""Unit tests for safe model, config, tokenizer, and checkpoint loading."""

import ast
import json
import os
import pickle
import tempfile
import unittest
import zipfile
from unittest import mock

from utils.safe_loading import (
    UnsafeDeserializationError,
    find_last_checkpoint_safely,
    load_config_safely,
    load_model_safely,
    load_tokenizer_safely,
    resolve_safe_resume_checkpoint,
    validate_checkpoint_dir,
    validate_pickle_bytes,
    validate_pickle_file,
    validate_pretrained_source,
    validate_revision,
)

try:
    import numpy as np
    import torch
    from safetensors.torch import save_file as save_safetensors
    from transformers import BartConfig, BartForConditionalGeneration

    _HAS_ML_STACK = True
except ImportError:
    _HAS_ML_STACK = False


class _ExploitPayload:
    """Test helper that serializes a disallowed os.system call via pickle."""

    def __reduce__(self):
        return (os.system, ("echo blocked",))


class _NestedLoadPayload:
    """Test helper that serializes a disallowed torch.storage._load_from_bytes call."""

    def __reduce__(self):
        import torch.storage

        return (torch.storage._load_from_bytes, (b"payload",))


def _write_zip_pickle(path: str, payload_bytes: bytes, member_name: str = "archive/data.pkl") -> None:
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr(member_name, payload_bytes)


class FakeModernConfig:
    @classmethod
    def from_dict(cls, config_dict, **kwargs):
        merged = dict(config_dict)
        merged.update(kwargs)
        return merged

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path, cache_dir=None, token=None, revision="main", **kwargs):
        obj = mock.MagicMock()
        obj.source = pretrained_model_name_or_path
        obj.revision = revision
        obj.kwargs = kwargs
        obj.auto_map = None
        obj.custom_pipelines = None
        return obj


class FakeTokenizer:
    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path, cache_dir=None, revision="main", trust_remote_code=False, **kwargs):
        return {
            "source": pretrained_model_name_or_path,
            "cache_dir": cache_dir,
            "revision": revision,
            "trust_remote_code": trust_remote_code,
            "kwargs": kwargs,
        }


class FakeModernModel:
    @classmethod
    def from_pretrained(
        cls,
        pretrained_model_name_or_path,
        config=None,
        cache_dir=None,
        revision="main",
        use_safetensors=None,
        weights_only=True,
        **kwargs,
    ):
        return {
            "source": pretrained_model_name_or_path,
            "config": config,
            "cache_dir": cache_dir,
            "revision": revision,
            "use_safetensors": use_safetensors,
            "weights_only": weights_only,
            "kwargs": kwargs,
        }


class FakeLegacyModel:
    """Mimics transformers 4.17 PreTrainedModel.from_pretrained without use_safetensors."""

    config_class = FakeModernConfig

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path, config=None, state_dict=None, cache_dir=None, **kwargs):
        return {
            "source": pretrained_model_name_or_path,
            "config": config,
            "state_dict": state_dict,
            "cache_dir": cache_dir,
            "kwargs": kwargs,
        }


class TestSourceAndRevisionValidation(unittest.TestCase):
    def test_valid_hub_ids_accepted(self):
        for repo_id in ("facebook/bart-large", "bart-base", "org-1/Model_v2.0"):
            source, is_local = validate_pretrained_source(repo_id)
            self.assertEqual(source, repo_id)
            self.assertFalse(is_local)

    def test_remote_urls_and_malformed_ids_rejected(self):
        invalid_sources = [
            "",
            "   ",
            "http://example.com/model",
            "https://example.com/config.json",
            "file:///tmp/model",
            "facebook/bart-large\x00evil",
            "../nonexistent/model",
            "org/../evil",
            "a/b/c",
            "model;rm -rf /",
            "untrusted_weights.bin",
        ]
        for bad in invalid_sources:
            with self.subTest(source=bad):
                with self.assertRaises(UnsafeDeserializationError):
                    validate_pretrained_source(bad)

        with self.assertRaises(FileNotFoundError):
            validate_pretrained_source("./definitely_nonexistent_model_dir")

    def test_revision_validation(self):
        self.assertEqual(validate_revision("main"), "main")
        self.assertEqual(validate_revision("refs/pr/42"), "refs/pr/42")
        self.assertEqual(
            validate_revision("c81820dd71d59910268f35ca4861ebd49eb2929e"),
            "c81820dd71d59910268f35ca4861ebd49eb2929e",
        )
        for bad_rev in ("", " ", "../main", "/main", "main/", "main;id", "main\x00x"):
            with self.subTest(revision=bad_rev):
                with self.assertRaises(UnsafeDeserializationError):
                    validate_revision(bad_rev)


class TestPickleStaticValidation(unittest.TestCase):
    def test_rejects_malicious_global_and_stack_global_pickles(self):
        for protocol in (0, 2, 4):
            payload = pickle.dumps(_ExploitPayload(), protocol=protocol)
            with self.subTest(protocol=protocol):
                with self.assertRaises(UnsafeDeserializationError):
                    validate_pickle_bytes(payload)

    def test_rejects_memoized_stack_global_bypass(self):
        # Protocol 4 pickle storing "os" and "system" in memo before STACK_GLOBAL.
        crafted = (
            b"\x80\x04"  # PROTO 4
            b"\x8c\x02os\x94"  # SHORT_BINUNICODE 'os', MEMOIZE (0)
            b"\x8c\x06system\x94"  # SHORT_BINUNICODE 'system', MEMOIZE (1)
            b"00"  # POP, POP
            b"h\x00h\x01"  # BINGET 0, BINGET 1
            b"\x93"  # STACK_GLOBAL -> os.system
            b"\x8c\x02id\x85R."  # SHORT_BINUNICODE 'id', TUPLE1, REDUCE, STOP
        )
        with self.assertRaises(UnsafeDeserializationError):
            validate_pickle_bytes(crafted)

    def test_rejects_disallowed_opcodes_and_trailing_bytes(self):
        inst_payload = b"(S'id'\nios\nsystem\n."
        with self.assertRaises(UnsafeDeserializationError):
            validate_pickle_bytes(inst_payload)

        ext_payload = b"\x80\x02\x82\x01."  # PROTO 2, EXT1 1, STOP
        with self.assertRaises(UnsafeDeserializationError):
            validate_pickle_bytes(ext_payload)

        trailing_payload = pickle.dumps({"ok": 1}, protocol=4) + b"extra"
        with self.assertRaises(UnsafeDeserializationError):
            validate_pickle_bytes(trailing_payload)

    def test_rejects_zip_slip_and_malicious_zip_pickle(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            zip_slip_path = os.path.join(tmpdir, "slip.bin")
            _write_zip_pickle(zip_slip_path, pickle.dumps({"a": 1}), member_name="../evil/data.pkl")
            with self.assertRaises(UnsafeDeserializationError):
                validate_pickle_file(zip_slip_path)

            evil_zip_path = os.path.join(tmpdir, "evil.bin")
            _write_zip_pickle(evil_zip_path, pickle.dumps(_ExploitPayload(), protocol=4))
            with self.assertRaises(UnsafeDeserializationError):
                validate_pickle_file(evil_zip_path)

    @unittest.skipUnless(_HAS_ML_STACK, "torch/numpy not installed")
    def test_accepts_legitimate_pytorch_and_rng_files_and_rejects_nested_load_gadget(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            model_bin = os.path.join(tmpdir, "pytorch_model.bin")
            torch.save({"weight": torch.zeros(2, 2)}, model_bin)
            validate_pickle_file(model_bin)

            legacy_bin = os.path.join(tmpdir, "legacy_model.bin")
            torch.save({"weight": torch.zeros(2, 2)}, legacy_bin, _use_new_zipfile_serialization=False)
            validate_pickle_file(legacy_bin)

            rng_path = os.path.join(tmpdir, "rng_state.pth")
            torch.save(
                {"numpy": np.random.get_state(), "cpu": torch.random.get_rng_state()},
                rng_path,
            )
            validate_pickle_file(rng_path)

            nested_gadget = os.path.join(tmpdir, "gadget.bin")
            _write_zip_pickle(nested_gadget, pickle.dumps(_NestedLoadPayload(), protocol=4))
            with self.assertRaises(UnsafeDeserializationError):
                validate_pickle_file(nested_gadget)


class TestSafeConfigTokenizerAndModelLoading(unittest.TestCase):
    def test_load_config_safely_local_json_and_blocks_auto_map(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            cfg_path = os.path.join(tmpdir, "config.json")
            with open(cfg_path, "w", encoding="utf-8") as handle:
                json.dump({"model_type": "bart", "vocab_size": 128}, handle)

            loaded = load_config_safely(FakeModernConfig, tmpdir, add_structural_bias=True, cache_dir=tmpdir)
            self.assertEqual(loaded["model_type"], "bart")
            self.assertTrue(loaded["add_structural_bias"])
            self.assertNotIn("cache_dir", loaded)

            # Reject non-JSON local file
            bad_file = os.path.join(tmpdir, "pytorch_model.bin")
            with open(bad_file, "wb") as handle:
                handle.write(b"not json")
            with self.assertRaises(UnsafeDeserializationError):
                load_config_safely(FakeModernConfig, bad_file)

            # Reject auto_map in config.json
            with open(cfg_path, "w", encoding="utf-8") as handle:
                json.dump({"model_type": "bart", "auto_map": {"AutoConfig": "evil.EvilConfig"}}, handle)
            with self.assertRaises(UnsafeDeserializationError):
                load_config_safely(FakeModernConfig, tmpdir)

    def test_load_config_and_tokenizer_enforce_trust_remote_code_false(self):
        cfg = load_config_safely(FakeModernConfig, "facebook/bart-large", revision="main")
        self.assertFalse(cfg.kwargs["trust_remote_code"])
        self.assertEqual(cfg.revision, "main")

        tok = load_tokenizer_safely(FakeTokenizer, "facebook/bart-large", revision="main")
        self.assertFalse(tok["trust_remote_code"])
        self.assertEqual(tok["source"], "facebook/bart-large")

        with self.assertRaises(UnsafeDeserializationError):
            load_config_safely(FakeModernConfig, "facebook/bart-large", trust_remote_code=True)
        with self.assertRaises(UnsafeDeserializationError):
            load_tokenizer_safely(FakeTokenizer, "facebook/bart-large", trust_remote_code=True)

    def test_load_model_safely_blocks_pickle_by_default_and_enforces_safetensors(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            with open(os.path.join(tmpdir, "config.json"), "w", encoding="utf-8") as handle:
                json.dump({"model_type": "bart"}, handle)

            # Pickle-only local directory is blocked by default
            pkl_path = os.path.join(tmpdir, "pytorch_model.bin")
            _write_zip_pickle(pkl_path, pickle.dumps({"w": 1}, protocol=4))
            with self.assertRaises(UnsafeDeserializationError):
                load_model_safely(FakeModernModel, tmpdir)

            # Malicious pickle is STILL blocked even when allow_unsafe_pickle=True
            _write_zip_pickle(pkl_path, pickle.dumps(_ExploitPayload(), protocol=4))
            with self.assertRaises(UnsafeDeserializationError):
                load_model_safely(FakeModernModel, tmpdir, allow_unsafe_pickle=True)

            # Clean pickle succeeds only with explicit opt-in
            _write_zip_pickle(pkl_path, pickle.dumps({"w": 1}, protocol=4))
            res = load_model_safely(FakeModernModel, tmpdir, allow_unsafe_pickle=True)
            self.assertFalse(res["use_safetensors"])
            self.assertTrue(res["weights_only"])
            self.assertFalse(res["kwargs"]["trust_remote_code"])

    def test_load_model_safely_hub_enforces_safetensors_and_blocks_legacy_without_opt_in(self):
        with mock.patch("utils.safe_loading._is_safetensors_available", return_value=True):
            res = load_model_safely(FakeModernModel, "facebook/bart-large", revision="main")
            self.assertTrue(res["use_safetensors"])
            self.assertTrue(res["weights_only"])
            self.assertFalse(res["kwargs"]["trust_remote_code"])

            # Legacy transformers without use_safetensors refuses Hub load by default
            with self.assertRaises(UnsafeDeserializationError):
                load_model_safely(FakeLegacyModel, "facebook/bart-large")

    def test_load_model_safely_rejects_traversal_in_safetensors_index(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            with open(os.path.join(tmpdir, "config.json"), "w", encoding="utf-8") as handle:
                json.dump({"model_type": "bart"}, handle)
            with open(os.path.join(tmpdir, "model.safetensors.index.json"), "w", encoding="utf-8") as handle:
                json.dump({"weight_map": {"w": "../../outside.safetensors"}}, handle)
            with self.assertRaises(UnsafeDeserializationError):
                load_model_safely(FakeModernModel, tmpdir)

    @unittest.skipUnless(_HAS_ML_STACK, "torch/transformers/safetensors not installed")
    def test_real_safetensors_loading_modern_and_legacy_fallback(self):
        cfg = BartConfig(
            vocab_size=64,
            d_model=16,
            encoder_layers=1,
            decoder_layers=1,
            encoder_attention_heads=2,
            decoder_attention_heads=2,
            encoder_ffn_dim=32,
            decoder_ffn_dim=32,
        )
        model = BartForConditionalGeneration(cfg)
        with tempfile.TemporaryDirectory() as tmpdir:
            cfg.save_pretrained(tmpdir)
            sd = {k: v.clone() for k, v in model.state_dict().items()}
            save_safetensors(sd, os.path.join(tmpdir, "model.safetensors"))

            loaded_cfg = load_config_safely(BartConfig, tmpdir)
            loaded_model = load_model_safely(BartForConditionalGeneration, tmpdir, config=loaded_cfg)
            self.assertIsInstance(loaded_model, BartForConditionalGeneration)

            # Verify legacy transformers (no use_safetensors kwarg) loads safetensors via state_dict
            legacy_result = load_model_safely(FakeLegacyModel, tmpdir, config=loaded_cfg)
            self.assertIsNone(legacy_result["source"])
            self.assertIn("model.shared.weight", legacy_result["state_dict"])


class TestSafeCheckpointDiscoveryAndResume(unittest.TestCase):
    def test_find_last_checkpoint_safely_selects_latest_safe_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt1 = os.path.join(tmpdir, "checkpoint-50")
            ckpt2 = os.path.join(tmpdir, "checkpoint-200")
            os.makedirs(ckpt1)
            os.makedirs(ckpt2)
            for ckpt in (ckpt1, ckpt2):
                with open(os.path.join(ckpt, "config.json"), "w", encoding="utf-8") as handle:
                    json.dump({"model_type": "bart"}, handle)
                with open(os.path.join(ckpt, "model.safetensors"), "wb") as handle:
                    handle.write(b"safe")

            found = find_last_checkpoint_safely(tmpdir)
            self.assertEqual(found, os.path.realpath(ckpt2))

    def test_checkpoint_with_pickle_files_blocked_by_default_and_scanned_on_opt_in(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt = os.path.join(tmpdir, "checkpoint-100")
            os.makedirs(ckpt)
            rng_file = os.path.join(ckpt, "rng_state.pth")
            _write_zip_pickle(rng_file, pickle.dumps({"step": 100}, protocol=4))

            # Blocked by default
            with self.assertRaises(UnsafeDeserializationError):
                find_last_checkpoint_safely(tmpdir)

            # Also blocked via resume_from_checkpoint=True / "True"
            with self.assertRaises(UnsafeDeserializationError):
                resolve_safe_resume_checkpoint(tmpdir, True, None)
            with self.assertRaises(UnsafeDeserializationError):
                resolve_safe_resume_checkpoint(tmpdir, "True", None)

            # Allowed with opt-in when pickle is safe
            resolved = resolve_safe_resume_checkpoint(tmpdir, "True", None, allow_unsafe_pickle=True)
            self.assertEqual(resolved, os.path.realpath(ckpt))

            # Malicious pickle in checkpoint is STILL blocked even with opt-in
            _write_zip_pickle(rng_file, pickle.dumps(_ExploitPayload(), protocol=4))
            with self.assertRaises(UnsafeDeserializationError):
                find_last_checkpoint_safely(tmpdir, allow_unsafe_pickle=True)

    def test_checkpoint_symlink_and_parent_escape_rejected(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            outside = os.path.join(tmpdir, "outside")
            output_dir = os.path.join(tmpdir, "output")
            os.makedirs(outside)
            os.makedirs(output_dir)

            with self.assertRaises(UnsafeDeserializationError):
                validate_checkpoint_dir(outside, expected_parent_dir=output_dir)

            ckpt = os.path.join(output_dir, "checkpoint-10")
            os.makedirs(ckpt)
            with mock.patch("utils.safe_loading.os.path.islink", side_effect=lambda p: p == ckpt):
                with self.assertRaises(UnsafeDeserializationError):
                    find_last_checkpoint_safely(output_dir)


class TestRunnerScriptsUseSafeLoading(unittest.TestCase):
    RUNNER_FILES = [
        os.path.join("FormCreationIdeas", "options_recommend_runner.py"),
        os.path.join("FormCreationIdeas", "question_recommend_runner.py"),
        os.path.join("FormCreationIdeas", "block_type_suggestion_runner.py"),
        os.path.join("LanguageModeling", "pretraining_runner.py"),
    ]

    def test_all_runners_parse_and_route_loading_through_safe_helpers(self):
        repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        required_calls = {
            "find_last_checkpoint_safely",
            "load_config_safely",
            "load_tokenizer_safely",
            "load_model_safely",
            "resolve_safe_resume_checkpoint",
        }
        for rel_path in self.RUNNER_FILES:
            full_path = os.path.join(repo_root, rel_path)
            with self.subTest(runner=rel_path):
                with open(full_path, "r", encoding="utf-8") as handle:
                    tree = ast.parse(handle.read(), filename=full_path)

                called_names = set()
                for node in ast.walk(tree):
                    if isinstance(node, ast.Call):
                        if isinstance(node.func, ast.Name):
                            called_names.add(node.func.id)
                            self.assertNotEqual(
                                node.func.id,
                                "get_last_checkpoint",
                                f"Direct get_last_checkpoint call found in {rel_path}",
                            )
                        elif isinstance(node.func, ast.Attribute):
                            self.assertNotEqual(
                                node.func.attr,
                                "from_pretrained",
                                f"Direct .from_pretrained() call found in {rel_path}",
                            )

                self.assertTrue(
                    required_calls.issubset(called_names),
                    f"{rel_path} missing safe helper calls: {required_calls - called_names}",
                )


if __name__ == "__main__":
    unittest.main()
