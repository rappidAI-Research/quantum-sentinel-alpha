# Beta-2 reproducibility hotfix

For AWS recovery after the Git 2.43.0 shallow-file error, use the [Git acquisition hotfix instructions](GARDEN_V81_GIT_ACQUISITION_HOTFIX.md#aws-recovery).

12 December 2026. Starting commit `b7fc71fd0cbf9c2856182d319eaa2fa1c7e83a33`. PR #27 stays open.

## Cause and evidence

A commit already present as a shallow boundary passes the old object-existence check. Git's history walker then suppresses its parents. The verified raw commit object still contains its real parents. The former intake treated that boundary as a root, cached the rejection indefinitely, and requalified the entire discovery pool during replay. It then replaced the committed acceptance metadata. Correcting acquisition alone can therefore admit formerly rejected candidates and change the export.

This failure is reproduced in real temporary Git repositories, including depth-two acquisition of a descendant followed by acquisition of its cached ancestor. The tests exercise roots, missing parents, merges, different orders, cold and warm caches, interrupted extraction, stale rejections, tampered caches and transport failures.

The three originally accepted reported upstream cases were fetched at their pinned fixes and rebuilt with the actual factory and the SHA-verified foundation tokenizer. Their 24 final record hashes all match Beta-2. The fourth reported case now localizes, but its original frozen rejection stays unchanged. Its export eligibility has not been evaluated. The evidence file is [beta2_hotfix_upstream.json](reports/beta2_hotfix_upstream.json). No new family enters training.

**The complete real dataset has not been reproduced in this workspace.** The first concrete blocker is the absent `runs/garden_v8/export/train.jsonl`. Its verified validation file, original baseline family artifacts and historical development input artifacts are also needed. Passing synthetic integration tests and 24 upstream record hashes do not establish full AWS reproducibility.

## Changed behavior

- Commit SHA identities are checked against raw object bytes. Parent discovery no longer uses history traversal. Required commit trees and their direct parent objects are fetched and checked even when a child object is already cached.
- Git acquisition is serialized per repository across processes. Only recognized transient transport failures receive one immediate retry. Authentication failures, unavailable revisions and size violations stop acquisition. Shared caches are preserved.
- A localized intake cache is bound to the exact candidate, date window, prefix and acquisition version. Its localization, pair identity, changed-file metadata and extracted file hashes are checked again. Legacy, corrupt and rejected entries are preserved with an `.invalid-` suffix before that candidate is retried.
- Frozen replay resolves each of the 166 accepted family IDs to its unique original fix SHA. It rebuilds fresh family records, rechecks present rights on both revisions, leakage, deterministic repository caps and deduplication, and compares every record and file against the original export manifest.
- Family publication happens only after the complete manifest matches. Interrupted staging and old family files remain under `runs/garden_v81/intake/replays/`. A failed attempt writes its phase, blocker and any checksum differences there.
- New discovery writes a fresh directory under `runs/garden_v81/intake/discoveries/`. It cannot replace frozen acceptance files. Limited or first-wave replay is refused. No rejected discovery candidate is silently reconsidered during Beta-2 reconstruction.

The historical counts remain 166 accepted additions, 80 Tier B, 86 Tier C and 273 localized discovery candidates. Replay reconstructs the accepted set only. It does not claim to remeasure all 273 historical localizations. The frozen Beta-2 SHA-256 remains `d6ac478a53ad28b5ecda5319f2e60673f09c8b18d33073ac0d49963e6ec03ec0`.

## Local verification

The final Linux/Python 3.12 suite passed 2,319 tests with 93 skipped and one existing pytest-plugin warning. The focused suite passed 87 tests. This includes 29 new Git and replay tests. Skips include unavailable PyTorch, Docker and private datasets. Ruff reports no new violations and its F/E9 checks pass. The metadata foundation check and AWS shell syntax check pass. Warm-cache upstream reconstruction also reproduces the same 24 hashes. Linux CI must be checked on the pushed hotfix commit.

## AWS recovery

Set `HOTFIX_SHA` to the verified commit in the final report. Run from the existing repository. The archive and patch preserve any dirty metadata produced by the failed old replay. Only the intake metadata is restored to the known frozen revision. The manifest is verified without replacing it. Existing private exports, trees, rejection caches and reports are retained.

```bash
set -euo pipefail
umask 077
: "${HOTFIX_SHA:?Set the exact verified hotfix commit}"
: "${ESS_TOKENIZER_JSON:?Set the pinned tokenizer.json path}"
export ESS_TOKENIZER_JSON
export GARDEN_V8_PYTHON="${GARDEN_V8_PYTHON:-$PWD/.venv/bin/python}"
test -x "$GARDEN_V8_PYTHON"
test -f "$ESS_TOKENIZER_JSON"
git diff --cached --quiet
recovery_dir="$PWD/runs/garden_v81/recovery/$(date -u +%Y%m%dT%H%M%SZ)-$$"
mkdir -p "$recovery_dir"
git status --porcelain=v1 > "$recovery_dir/status-before.txt"
git diff --binary > "$recovery_dir/tracked-before.patch"
tar -czf "$recovery_dir/intake-before.tar.gz" data/garden/v81/intake
git restore --source b7fc71fd0cbf9c2856182d319eaa2fa1c7e83a33 --worktree -- data/garden/v81/intake
git fetch origin research/dso1-g1-preflight
test "$(git rev-parse FETCH_HEAD)" = "$HOTFIX_SHA"
git checkout --detach "$HOTFIX_SHA"
printf '%s  %s\n' d6ac478a53ad28b5ecda5319f2e60673f09c8b18d33073ac0d49963e6ec03ec0 data/garden/v81/export_manifest.json | sha256sum --check
"$GARDEN_V8_PYTHON" -B -c 'from pathlib import Path; from sentinel.train.garden_v8 import load_export; print(load_export(Path("runs/garden_v8/export"))["manifest_sha256"])'
bash scripts/garden_v8_aws.sh v81-build 2>&1 | tee "$recovery_dir/rebuild.log"
bash scripts/garden_v8_aws.sh v81-verify 2>&1 | tee "$recovery_dir/verify.log"
"$GARDEN_V8_PYTHON" -B - <<'PY'
from pathlib import Path
from sentinel.train.garden_v8 import load_export
data = load_export(Path("runs/garden_v81/export"), Path("data/garden/v81/export_manifest.json"))
print(data["manifest_sha256"])
print({split: len(rows) for split, rows in data["splits"].items()})
PY
git diff --exit-code -- data/garden/v81
```

`v81-build` performs the frozen replay and materializes only an identical export. On any failure, stop and retain the new replay report and the recovery directory. A missing baseline, revoked rights, unavailable pin or checksum mismatch is a blocker. Nothing in this recovery command authorizes training or starts a GPU job. CI verifies transport and reconstruction on generated fixtures. The real AWS export is qualified only after the commands above succeed on all frozen records.
