"""Conventional supervised fine-tuning (SFT) pipeline for Quantum Sentinel Alpha.

One plain workflow with separate components and one direction of data flow:

    config.py      SFTConfig: one YAML file, validated strictly (unknown keys, types, ranges)
    dataset.py     manifest-verified JSONL splits, exclusions bound to file hashes, integrity checks
                   (duplicates, contradictory labels, cross-split leakage), the detection and semantic task
                   contracts with their twin rule, and the data binding hash
    model.py       pinned foundation + LoRA/QLoRA (reuses sentinel.train.trainer helpers)
    checkpoint.py  atomic, checksummed checkpoints bound to config and data; verified resume
    budget.py      persistent wall-clock / cost ledger shared by every attempt of a run
    train.py       the training loop: gradient accumulation, cosine schedule, loss log, periodic
                   evaluation and checkpoints, resume, budget stop, fail-closed on non-finite loss
    evaluate.py    decision scoring and the canonical QuickEval metrics (sentinel.eval.metrics)
    report.py      run report (JSON + Markdown) with the limits of what it measures
    gates.py       approvals: real-foundation training and governed datasets need explicit owner gates
    checks.py      operator checks: preflight before a run, verify after it

CLI: ``python -m sentinel.sft {check-config,check-data,plan,preflight,train,evaluate,report,verify,
budget-recover,budget-extend}`` (see __main__.py).

What this package does not do: no new dataset version, no cohort or confirmation logic, no GPU job
without approval. Historical experiments (E2, Q1, Garden v8/v8.1) keep their own code paths, so their
artifacts stay reproducible; this package is for new candidates.
"""
