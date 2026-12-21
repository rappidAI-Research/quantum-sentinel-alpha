"""Historical E2 decoding and separate evaluation-freeze regression controls."""
import copy
import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from types import SimpleNamespace

from sentinel.alpha_release.evidence import json_bytes, read_json
from sentinel.alpha_release.model import (
    DECODING_POLICY, EOS, HISTORICAL_EOS, PAD, PATCH_TOKENS, generation_backend,
)
from sentinel.alpha_release.qualification import evaluation_receipt
from sentinel.eval.backends import END_OF_TURN, truncate_at_stop


class Tokenizer:
    pad_token_id = PAD
    unk_token_id = None

    def convert_tokens_to_ids(self, token):
        return {END_OF_TURN: HISTORICAL_EOS[0], "<|endoftext|>": PAD}.get(token)


def model_with(eos, pad=PAD):
    return SimpleNamespace(
        config=SimpleNamespace(use_cache=False),
        generation_config=SimpleNamespace(eos_token_id=eos, pad_token_id=pad, use_cache=False),
    )


class HistoricalEOS(unittest.TestCase):
    def assert_reference_policy(self, native, *, foundation, expected_native):
        model = model_with(native)
        original = copy.deepcopy(model.generation_config)
        greedy = generation_backend(model, Tokenizer(), "cpu", foundation=foundation)
        calibrated = generation_backend(model, Tokenizer(), "cpu", foundation=foundation, bias=-0.1249)
        patch = generation_backend(model, Tokenizer(), "cpu", foundation=foundation, tokens=PATCH_TOKENS)
        for backend in (greedy, calibrated, patch):
            self.assertEqual(backend._stop_ids, HISTORICAL_EOS)
            self.assertEqual(backend._generation_config.eos_token_id, HISTORICAL_EOS)
            self.assertEqual(backend._generation_config.pad_token_id, PAD)
            self.assertEqual(backend.release_decoding, {
                "policy": DECODING_POLICY, "native_stop_ids": expected_native,
                "effective_stop_ids": HISTORICAL_EOS, "pad_token_id": PAD,
            })
            # PAD must not truncate an answer or count as a stopped reply, whereas
            # EOT must. Both the actual HF generation config and backend decoder agree.
            self.assertEqual(truncate_at_stop([3, PAD, 4, HISTORICAL_EOS[0], 5], backend._stop_ids), [3, PAD, 4])
            self.assertEqual(truncate_at_stop([3, PAD], backend._stop_ids), [3, PAD])
            self.assertEqual(truncate_at_stop([3, HISTORICAL_EOS[0]], backend._stop_ids), [3])
        self.assertEqual(calibrated.generation.finding_logit_bias, -0.1249)
        self.assertEqual(calibrated._budget_after([3, 4]).eos_token_id, HISTORICAL_EOS)
        self.assertEqual(patch._generation_config.max_new_tokens, PATCH_TOKENS)
        self.assertEqual(model.generation_config, original)

    def test_foundation_and_adapter_native_eot(self):
        for native in (HISTORICAL_EOS[0], list(HISTORICAL_EOS), None):
            with self.subTest(native=native):
                self.assert_reference_policy(native, foundation=True, expected_native=HISTORICAL_EOS)

    def test_merged_native_eot_and_pad(self):
        self.assert_reference_policy(list(EOS), foundation=False, expected_native=EOS)

    def test_unexpected_and_role_mismatched_stops_fail_closed(self):
        for native, foundation in (
            (EOS, True), (HISTORICAL_EOS, False), ([248046, 7], True),
            ([248046, 248044, 7], False), ([248044, 248046], False),
            ([248046, 248046], True),
        ):
            with self.subTest(native=native, foundation=foundation):
                with self.assertRaisesRegex(ValueError, "wrong stop tokens"):
                    generation_backend(model_with(native), Tokenizer(), "cpu", foundation=foundation)

    def test_unexpected_pad_fails_closed(self):
        with self.assertRaisesRegex(ValueError, "wrong pad token"):
            generation_backend(model_with(list(EOS), pad=7), Tokenizer(), "cpu", foundation=False)


def freeze(commit, **changes):
    body = {
        "code_commit": commit,
        "foundation_files_sha256": {"config.json": "a" * 64},
        "e2": {"checkpoint_step": 200, "calibration": {"bias": -0.1249}},
        "development": {"detection": {"count": 239, "cases_sha256": "b" * 64}},
        "quickeval_cases_sha256": "c" * 64,
        **changes,
    }
    return {**body, "freeze_sha256": hashlib.sha256(json_bytes(body)).hexdigest()}


class EvaluationFreeze(unittest.TestCase):
    def setUp(self):
        self.original = freeze("1" * 40)
        self.current = freeze("2" * 40)
        self.manifest = {
            "export_code_commit": self.original["code_commit"],
            "freeze_sha256": self.original["freeze_sha256"],
            "foundation": {"files_sha256": self.original["foundation_files_sha256"]},
            "checkpoint": self.original["e2"],
            "special_tokens": {"eos": EOS, "pad": PAD},
        }

    def receipt(self, manifest_sha256="d" * 64, fingerprint_sha256="e" * 64):
        return evaluation_receipt(self.current, self.original, self.manifest, manifest_sha256, fingerprint_sha256)

    def test_new_evaluator_binds_existing_export_without_rewriting(self):
        original = copy.deepcopy(self.original)
        result = self.receipt()
        self.assertEqual(result["export_code_commit"], original["code_commit"])
        self.assertEqual(result["export_freeze_sha256"], original["freeze_sha256"])
        self.assertEqual(result["evaluation_inputs"]["code_commit"], self.current["code_commit"])
        self.assertEqual(result["decoding_policy"]["effective_stop_ids"], HISTORICAL_EOS)
        self.assertEqual(result["evaluation_freeze_sha256"], hashlib.sha256(json_bytes({
            k: v for k, v in result.items() if k != "evaluation_freeze_sha256"
        })).hexdigest())
        self.assertEqual(original, self.original)

    def test_differing_frozen_inputs_fail_even_with_valid_new_hash(self):
        for field, altered in (
            ("quickeval_cases_sha256", "9" * 64),
            ("development", {"detection": {"count": 238}}),
            ("foundation_files_sha256", {"config.json": "f" * 64}),
            ("e2", {"checkpoint_step": 200, "calibration": {"bias": 0.0}}),
        ):
            with self.subTest(field=field):
                self.current = freeze("2" * 40, **{field: altered})
                with self.assertRaisesRegex(ValueError, "inputs differ"):
                    self.receipt()

    def test_tampered_original_or_current_receipt_fails(self):
        for side in ("original", "current"):
            with self.subTest(side=side):
                self.setUp()
                getattr(self, side)["freeze_sha256"] = "9" * 64
                with self.assertRaisesRegex(ValueError, "freeze digest mismatch"):
                    self.receipt()

    def test_reanchored_or_mismatched_manifest_fails(self):
        for field, value in (
            ("export_code_commit", self.current["code_commit"]),
            ("freeze_sha256", self.current["freeze_sha256"]),
            ("checkpoint", {"checkpoint_step": 201}),
            ("foundation", {"files_sha256": {}}),
        ):
            with self.subTest(field=field):
                self.setUp()
                self.manifest[field] = value
                with self.assertRaisesRegex(ValueError, "not frozen together"):
                    self.receipt()

    def test_manifest_and_fingerprint_digests_and_code_bind_receipt(self):
        original = self.receipt()
        self.assertNotEqual(original, self.receipt(manifest_sha256="7" * 64))
        self.assertNotEqual(original, self.receipt(fingerprint_sha256="8" * 64))
        self.current = freeze("3" * 40)
        self.assertNotEqual(original, self.receipt())

    def test_export_native_stop_contract_cannot_be_replaced(self):
        self.manifest["special_tokens"] = {"eos": HISTORICAL_EOS, "pad": PAD}
        with self.assertRaisesRegex(ValueError, "stop/pad contract changed"):
            self.receipt()


class EvaluationCLI(unittest.TestCase):
    def test_separate_preflight_and_frozen_resume_block_changed_inputs(self):
        from sentinel.alpha_release import __main__ as cli

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            model = root / "model"
            model.mkdir()
            original = freeze("1" * 40)
            current = freeze("2" * 40)
            manifest = {
                "export_code_commit": original["code_commit"],
                "freeze_sha256": original["freeze_sha256"],
                "foundation": {"files_sha256": original["foundation_files_sha256"]},
                "checkpoint": original["e2"], "special_tokens": {"eos": EOS, "pad": PAD},
            }
            original_path = root / "export-freeze.json"
            original_bytes = json_bytes(original)
            original_path.write_bytes(original_bytes)
            (model / "release-manifest.json").write_bytes(json_bytes(manifest))
            fingerprint = root / "fingerprints.json"
            fingerprint.write_bytes(json_bytes({
                "version": 1, "authorized_scope": "owned-or-explicitly-authorized",
                "window_words": 12, "sha256": ["e" * 64],
            }))
            receipt = root / "evaluation-freeze.json"
            report = root / "report.json"
            common = [
                "--research-root", str(root), "--foundation", str(root),
                "--model", str(model), "--export-freeze", str(original_path),
                "--freeze", str(receipt), "--privacy-fingerprints", str(fingerprint),
            ]

            # Real CLI, JSON receipt and privacy parser; the costly input and model
            # checks are substituted only for this synthetic, no-weight fixture.
            with patch.object(cli, "freeze", return_value=current), \
                    patch.object(cli, "verify_release", return_value=manifest), \
                    patch.object(cli.subprocess, "run", return_value=SimpleNamespace(returncode=0)), \
                    patch.object(cli, "qualification", return_value={"fixture": True}) as qualify:
                with patch("sys.argv", ["sentinel.alpha_release", "evaluation-preflight", *common]):
                    self.assertEqual(cli.main(), 0)
                qualify.assert_not_called()
                self.assertEqual(original_path.read_bytes(), original_bytes)
                self.assertEqual(read_json(receipt)["export_freeze_sha256"], original["freeze_sha256"])
                evaluate = ["sentinel.alpha_release", "evaluate", *common, "--report", str(report), "--device", "cuda:0"]
                with patch("sys.argv", evaluate):
                    self.assertEqual(cli.main(), 0)
                qualify.assert_called_once()
                self.assertTrue(report.is_file())
                qualify.reset_mock()
                report.unlink()
                fingerprint.write_bytes(json_bytes({
                    "version": 1, "authorized_scope": "owned-or-explicitly-authorized",
                    "window_words": 12, "sha256": ["f" * 64],
                }))
                with patch("sys.argv", evaluate):
                    self.assertEqual(cli.main(), 2)
                qualify.assert_not_called()
                self.assertFalse(report.exists())

    def test_evaluation_freeze_requires_export_ancestor(self):
        from sentinel.alpha_release import __main__ as cli

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            original = freeze("1" * 40)
            current = freeze("2" * 40)
            manifest = {
                "export_code_commit": original["code_commit"],
                "freeze_sha256": original["freeze_sha256"],
                "foundation": {"files_sha256": original["foundation_files_sha256"]},
                "checkpoint": original["e2"], "special_tokens": {"eos": EOS, "pad": PAD},
            }
            (root / "release-manifest.json").write_bytes(json_bytes(manifest))
            (root / "old.json").write_bytes(json_bytes(original))
            (root / "fingerprints.json").write_bytes(json_bytes({
                "version": 1, "authorized_scope": "owned-or-explicitly-authorized", "window_words": 12,
                "sha256": ["e" * 64],
            }))
            args = ["sentinel.alpha_release", "evaluation-preflight",
                    "--research-root", str(root), "--foundation", str(root), "--model", str(root),
                    "--export-freeze", str(root / "old.json"), "--freeze", str(root / "new.json"),
                    "--privacy-fingerprints", str(root / "fingerprints.json")]
            with patch.object(cli, "freeze", return_value=current), \
                    patch.object(cli, "verify_release", return_value=manifest), \
                    patch.object(cli.subprocess, "run", return_value=SimpleNamespace(returncode=1)), \
                    patch("sys.argv", args):
                self.assertEqual(cli.main(), 2)
            self.assertFalse((root / "new.json").exists())


if __name__ == "__main__":
    unittest.main()
