"""The committed attribution list and license files must stay complete."""

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_attribution_matches_manifest():
    spec = importlib.util.spec_from_file_location("build_attribution", ROOT / "scripts/build_attribution.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert (ROOT / "legal/ATTRIBUTION.md").read_text(encoding="utf-8") == module.render()


def test_license_files_present():
    for name in ("LICENSE", "NOTICE", "THIRD_PARTY_NOTICES.md", "LICENSES/Ornith-MIT.txt", "LICENSES/Qwen3.5-9B-Apache-2.0.txt"):
        assert (ROOT / name).stat().st_size > 0, name
