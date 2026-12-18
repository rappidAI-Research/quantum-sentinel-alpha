# Beta-2 Git acquisition reliability

## Reproduction on Git 2.43.0

The affected pin is `d50c83e8fe7ebf9a62d9de99517e21a17f627b52` in `free5gc/openapi`. Its actual first parent is `7015ae6ea4066f4ff2129f18ea573fb34ef16593`. The second parent is `0b412d82dc55fe411457d1ce745a90063cbaba3c`. The old implementation contacted GitHub three times from a fresh cache. Two transfers came from asking for parents of already acquired parents. That clean run succeeded on the test host.

The reported fatal error was reproduced with the following command and the real upstream. The experiment wrote the shallow file after protocol v2 sent the requested pin. This triggered Git's shallow-file validity check and exit 128. The writer responsible for the original AWS event remains unknown.

```bash
git -C "$repro_gitdir" -c fetch.fsckObjects=true fetch -q \
  --refetch --depth=2 --no-tags origin d50c83e8fe7ebf9a62d9de99517e21a17f627b52
```

The updated cold path obtained the merge and both parents with one transfer. Four pinned families produced 32 record hashes equal to the frozen manifest with the pinned tokenizer. A second pass validated all 32 hashes with zero transfers. In a separate fresh run, the same controlled shallow-file change triggered the production fallback on the real pin. The non-shallow fetch then recovered all eight expected merge-family record hashes. See [the reproduction and hash evidence](reports/beta2_git_acquisition_243.json).

## Acquisition behavior

- Fetch the requested SHAs into an isolated bare repository at depth two with strict incoming Git object checks and automatic maintenance disabled. Import packs after checking the exact requested objects and complete trees. The persistent cache is never a fetch target, so fetches do not write its shallow metadata.
- Resolve direct parents from the hash-verified commit. Acquire only missing direct parents of the main pin. A caller may also explicitly name an older comparison revision. Parent and fixed tree reads are protected by the same repository lease as writes and cleanup.
- Retry a recognized transient transfer error once. On a shallow-state failure, discard the uncommitted stage and fetch the same pinned SHAs without a depth limit in a new stage. The fallback runs at most once per failed transfer, for up to 180 seconds and 512 MB. It uses no remote branches or alternate pins. The primary error remains in a sidecar named `<repo>.fetch-failure.txt` under `runs/garden_v8/git/`. The frozen replay report records failed operations and stderr under `runs/garden_v81/intake/replays/`.
- Network transfer staging is serialized and subject to disk quotas. The primary transfer has a ten-minute timeout, a 1.5 GB repository cache cap, a 12 GB total Git cache cap and a 6 GB free-space reserve. Archive extraction streams files and has separate disk limits. A restarted transfer discards only its abandoned stage. Existing Git packs, source trees and confirmed family exports can be reused.

## AWS recovery

Use the existing host with the verified v8 baseline, original v8 family artifacts, historical development inputs and pinned tokenizer. The local verification host had no copy of `runs/garden_v8/export/train.jsonl`. The full AWS replay requires those artifacts and remains unverified. Run these commands on AWS from the project checkout. Set `HOTFIX_SHA` to the verified commit from the report.

```bash
set -euo pipefail
umask 077
: "${HOTFIX_SHA:?Set the exact acquisition hotfix commit}"
: "${ESS_TOKENIZER_JSON:?Set the pinned tokenizer.json path}"
export ESS_TOKENIZER_JSON
export GARDEN_V8_PYTHON="${GARDEN_V8_PYTHON:-$PWD/.venv/bin/python}"
test -x "$GARDEN_V8_PYTHON"
command -v prlimit timeout >/dev/null
git --version
git diff --cached --quiet
recovery_dir="$PWD/runs/garden_v81/recovery/$(date -u +%Y%m%dT%H%M%SZ)-$$"
mkdir -p "$recovery_dir"
git status --porcelain=v1 > "$recovery_dir/status-before.txt"
git diff --binary > "$recovery_dir/tracked-before.patch"
tar -czf "$recovery_dir/intake-before.tar.gz" data/garden/v81/intake
git fetch origin research/dso1-g1-preflight
test "$(git rev-parse FETCH_HEAD)" = "$HOTFIX_SHA"
git restore --source "$HOTFIX_SHA" --worktree -- data/garden/v81/intake
git checkout --detach "$HOTFIX_SHA"
printf '%s  %s\n' d6ac478a53ad28b5ecda5319f2e60673f09c8b18d33073ac0d49963e6ec03ec0 data/garden/v81/export_manifest.json | sha256sum --check
printf '%s  %s\n' 5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42 "$ESS_TOKENIZER_JSON" | sha256sum --check
"$GARDEN_V8_PYTHON" -B -c 'from pathlib import Path; from sentinel.train.garden_v8 import load_export; load_export(Path("runs/garden_v8/export"))'
bash scripts/garden_v8_aws.sh v81-build 2>&1 | tee "$recovery_dir/rebuild.log"
bash scripts/garden_v8_aws.sh v81-verify 2>&1 | tee "$recovery_dir/verify.log"
"$GARDEN_V8_PYTHON" -B - <<'PY'
from pathlib import Path
from sentinel.train.garden_v8 import load_export
data = load_export(Path("runs/garden_v81/export"), Path("data/garden/v81/export_manifest.json"))
train = data["splits"]["train"]
families = {r["family_id"] for r in train}
assert len(families) == 887, len(families)
print(data["manifest_sha256"], len(families), {k: len(v) for k,v in data["splits"].items()})
PY
git diff --exit-code -- data/garden/v81
```

The integrity check must pass for every frozen record before the dataset is ready. If a limit or missing input stops the run, retain the replay report and the recovery logs. Nothing in this sequence launches training.
