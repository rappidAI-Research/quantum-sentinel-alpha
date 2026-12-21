"""Offline publication migration tests; all approvals and Hub identities are fixtures."""
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from sentinel.alpha_release import publication as pub


class PublicDocumentationMigrationTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.directory = Path(temp.name)
        for name in sorted(pub.DOCS | pub.SUPPORT | {pub.MANIFEST, pub.SUMS, "model-test.safetensors"}):
            (self.directory / name).write_text("synthetic package " + name)
        self.files = {p.name: pub.sha256(p) for p in self.directory.iterdir()}
        self.receipt_path = self.directory.parent / (self.directory.name + "-receipt.json")
        self.addCleanup(self.receipt_path.unlink, missing_ok=True)
        self.receipt = {
            "version": pub.VERSION, "hf_repo": pub.PUBLIC_REPO, "visibility": "public",
            "model_manifest_sha256": self.files[pub.MANIFEST],
            "package_checksums_sha256": self.files[pub.SUMS],
            "expected_public_head": pub.PUBLIC_DOCS_HEAD,
            "decisions": {
                gate: {"decision": "approved", "reviewer": "Test Reviewer",
                       "date": "2026-01-01", "evidence_sha256": "a" * 64}
                for gate in pub.GATES | {"independent_exact_package_load", "public_visibility"}
            },
        }
        for gate in ("owner_artifact_approval", "public_visibility"):
            self.receipt["decisions"][gate]["reviewer"] = "Test Owner"
        self.baseline = SimpleNamespace(
            private=False, sha=pub.PUBLIC_DOCS_HEAD,
            siblings=[SimpleNamespace(rfilename=name, size=size, blob_id=blob, lfs=None)
                      for name, (size, blob) in pub.PUBLIC_DOCS_BASELINE.items()],
        )
        self.final = SimpleNamespace(
            private=False, sha="f" * 40,
            siblings=[SimpleNamespace(rfilename=name, size=(self.directory / name).stat().st_size,
                                     blob_id=pub.git_blob_id(self.directory / name), lfs=None)
                      for name in self.files],
        )
        self.api = Mock()
        self.api.model_info.side_effect = [self.baseline, self.final, self.final]
        self.api.list_repo_refs.return_value = SimpleNamespace(tags=[])
        self.hf = SimpleNamespace(
            HfApi=Mock(return_value=self.api),
            CommitOperationAdd=lambda **kwargs: SimpleNamespace(kind="add", **kwargs),
            CommitOperationDelete=lambda **kwargs: SimpleNamespace(kind="delete", **kwargs),
        )

    def run_upload(self, repo=pub.PUBLIC_REPO, public=True):
        self.receipt_path.write_bytes(pub.json_bytes(self.receipt))
        with patch.object(pub, "verify_package", return_value=self.files), patch.dict(
            sys.modules, {"huggingface_hub": self.hf}
        ):
            return pub.upload(self.directory, repo, self.receipt_path, public=public)

    def assert_no_mutation(self):
        self.api.create_commit.assert_not_called()
        self.api.upload_folder.assert_not_called()
        self.api.create_tag.assert_not_called()

    def test_exact_baseline_transitions_in_one_leased_commit(self):
        self.assertEqual(self.run_upload(), self.final.sha)
        self.api.upload_folder.assert_not_called()
        self.api.create_commit.assert_called_once()
        kwargs = self.api.create_commit.call_args.kwargs
        self.assertEqual(kwargs["parent_commit"], pub.PUBLIC_DOCS_HEAD)
        self.assertEqual(kwargs["revision"], "main")
        adds = {op.path_in_repo: op.path_or_fileobj for op in kwargs["operations"] if op.kind == "add"}
        self.assertEqual(adds, {name: self.directory / name for name in self.files})
        deletes = [op.path_in_repo for op in kwargs["operations"] if op.kind == "delete"]
        self.assertEqual(deletes, ["NOTICE.md"])
        self.assertNotIn("NOTICE.md", pub.DOCS | pub.SUPPORT)
        self.api.create_tag.assert_called_once_with(pub.PUBLIC_REPO, tag=pub.VERSION,
                                                    revision=self.final.sha, exist_ok=False)

    def test_invalid_rights_gate_blocks_before_hub_access(self):
        self.receipt["decisions"]["rights"]["decision"] = "pending"
        with self.assertRaisesRegex(ValueError, "missing signed-off release evidence"):
            self.run_upload()
        self.hf.HfApi.assert_not_called()
        self.assert_no_mutation()

    def test_missing_independent_load_gate_blocks_before_hub_access(self):
        del self.receipt["decisions"]["independent_exact_package_load"]
        with self.assertRaisesRegex(ValueError, "not bound"):
            self.run_upload()
        self.hf.HfApi.assert_not_called()
        self.assert_no_mutation()

    def test_different_approved_head_is_rejected(self):
        self.receipt["expected_public_head"] = "b" * 40
        with self.assertRaisesRegex(ValueError, "exact owner-approved public baseline"):
            self.run_upload()
        self.assert_no_mutation()

    def test_changed_remote_head_is_rejected(self):
        self.baseline.sha = "b" * 40
        with self.assertRaisesRegex(ValueError, "allowlist|differs|unexpected size"):
            self.run_upload()
        self.assert_no_mutation()

    def test_wrong_blob_is_rejected(self):
        self.baseline.siblings[1].blob_id = "b" * 40
        with self.assertRaisesRegex(ValueError, "baseline file differs"):
            self.run_upload()
        self.assert_no_mutation()

    def test_unknown_file_is_rejected(self):
        self.baseline.siblings.append(SimpleNamespace(rfilename="weights.safetensors", size=1, blob_id="a"*40, lfs=None))
        with self.assertRaisesRegex(ValueError, "unexpected files"):
            self.run_upload()
        self.assert_no_mutation()

    def test_missing_file_is_rejected(self):
        self.baseline.siblings.pop()
        with self.assertRaisesRegex(ValueError, "unexpected files"):
            self.run_upload()
        self.assert_no_mutation()

    def test_wrong_visibility_is_rejected(self):
        self.baseline.private = True
        with self.assertRaisesRegex(ValueError, "exact owner-approved public baseline"):
            self.run_upload()
        self.assert_no_mutation()

    def test_private_stage_never_migrates(self):
        self.receipt["visibility"] = "private"
        self.receipt["decisions"] = {name: self.receipt["decisions"][name] for name in pub.GATES}
        self.baseline.private = True
        with self.assertRaisesRegex(ValueError, "allowlist|differs|unexpected size"):
            self.run_upload(public=False)
        self.assert_no_mutation()

    def test_conflicting_tag_blocks_migration(self):
        self.api.list_repo_refs.return_value.tags = [SimpleNamespace(name=pub.VERSION, target_commit="e" * 40)]
        with self.assertRaisesRegex(ValueError, "release tag already"):
            self.run_upload()
        self.assert_no_mutation()

    def test_failed_lease_does_not_tag(self):
        self.api.create_commit.side_effect = RuntimeError("parent commit changed")
        with self.assertRaisesRegex(RuntimeError, "parent commit changed"):
            self.run_upload()
        self.api.create_tag.assert_not_called()

    def test_final_verification_rejects_remaining_legacy_notice(self):
        self.final.siblings.append(self.baseline.siblings[2])
        with self.assertRaisesRegex(ValueError, "allowlist"):
            self.run_upload()
        self.api.create_tag.assert_not_called()

    def test_complete_revision_can_be_reverified_without_mutation(self):
        self.api.model_info.side_effect = [self.final, self.final, self.final]
        self.api.list_repo_refs.return_value.tags = [SimpleNamespace(name=pub.VERSION, target_commit=self.final.sha)]
        self.assertEqual(self.run_upload(), self.final.sha)
        self.assert_no_mutation()


if __name__ == "__main__":
    unittest.main()
