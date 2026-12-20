"""Sentinel Garden v8.2: integrity, provenance and annotation-assurance revision of the frozen v8.1 Beta-2 export.

v8.2 creates no new training rows and changes no v8.1 file. It derives, read-only and deterministically,
from the manifest-verified Beta-2 export and the committed registers:

    ledger.jsonl     one line per exported record: identity, label origin, evidence by kind, review status, issues
    audit.json       every integrity check (mechanical, automated, execution, human) with counts and examples
    accounting.json  physical records versus underlying cases, families, repositories and evidence levels
    exclusions.json  quarantines (re-verified), what never entered the export, and v8.2's own PROPOSED exclusions
    comparison.json  Garden v6 (E2's data) versus v8.1 Beta-2 versus v8.2, from committed metadata
    manifest.json    the digests of every input and output

Modules: `inputs` reads and normalizes the inputs strictly; `integrity` holds the pure analysis; `__main__` is the
CLI (`build`, `verify`). Review statuses never come from automated judgments: only a committed attestation of an
independent human reviewer, bound to the record's SHA-256, can make a record `independently_reviewed`.
"""

VERSION = "sentinel-garden-v82-integrity-1"
