"""Experiment reporting: a Markdown summary next to run.json, rendered only from what the run recorded."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

LIMITS = ("Decision-position scores on this run's own validation split, without a tuned threshold. "
          "Strict recall, CWE and localization are not measured here. No number in this report is a "
          "comparison with E2 Step 200; that needs the governed cohorts in one runtime "
          "(`python -m sentinel.eval.q eval --stage sft-ornith`).")


def _rate(metric: dict[str, Any] | None) -> str:
    if not metric or metric.get("value") is None:
        return "–"
    k, n = metric["count"]
    low, high = metric["wilson95"]
    return f"{metric['value']:.3f} ({k}/{n}; {low:.3f}–{high:.3f})"


def render(run: dict[str, Any]) -> str:
    data = run.get("data", {})
    history = run.get("history") or []
    lines = [f"# SFT run `{run.get('run_name')}`", "",
             f"- **Status:** {run.get('status')}" + (f" ({run['error']})" if run.get("error") else ""),
             f"- **Configuration:** `{run['binding']['config_sha256']}`",
             f"- **Data binding:** `{run['binding']['data_binding_sha256']}`",
             f"- **Model:** {run['binding']['model_id']} @ `{run['binding']['revision']}`",
             f"- **Data:** manifest `{data.get('manifest_sha256')}`, exclusion file `{data.get('exclusions_sha256')}`",
             f"- **Examples:** train {data.get('examples', {}).get('train')}, validation "
             f"{data.get('examples', {}).get('validation')}; excluded train lines {len(data.get('excluded_lines', []))}",
             "- **Tasks:** " + (", ".join(f"{t} (train {c['train']}, validation {c['validation']})"
                                         for t, c in (run.get("composition") or {}).items()) or "detection"),
             f"- **Schedule:** {run.get('schedule')}",
             f"- **Budget:** {run.get('budget')}"]
    if history:
        losses = [h["loss"] for h in history]
        lines.append(f"- **Training loss:** first {losses[0]}, last {losses[-1]}, minimum {min(losses)} "
                     f"over {len(losses)} logged steps")
    lines += ["", "| Step | Validation loss | Accuracy | Precision | Recall | FPR | ROC-AUC | Cross-pair AUC |",
              "| ---: | ---: | --- | --- | --- | --- | ---: | ---: |"]
    by_task = [e for e in run.get("evaluations") or [] if e.get("validation_loss_by_task")]
    for e in run.get("evaluations") or []:
        if e.get("skipped"):
            lines.append(f"| {e['step']} | skipped ({e['skipped']}) | | | | | | |")
            continue
        lines.append(f"| {e['step']} | {e.get('validation_loss')} | {_rate(e.get('accuracy'))} | {_rate(e.get('precision'))} "
                     f"| {_rate(e.get('recall'))} | {_rate(e.get('false_positive_rate'))} | {e.get('roc_auc')} "
                     f"| {e.get('cross_pair_auc')} |")
    if by_task:
        tasks = sorted(by_task[0]["validation_loss_by_task"])
        lines += ["", "| Step | " + " | ".join(f"Validation loss ({t})" for t in tasks) + " |",
                  "| ---: |" + " ---: |" * len(tasks)]
        lines += [f"| {e['step']} | " + " | ".join(str(e["validation_loss_by_task"][t]) for t in tasks) + " |" for e in by_task]
    lines += ["", f"**Limits.** {LIMITS}", ""]
    return "\n".join(lines)


def write(output_dir: Path) -> Path:
    run = json.loads((output_dir / "run.json").read_text(encoding="utf-8"))
    path = output_dir / "report.md"
    path.write_text(render(run), encoding="utf-8")
    return path
