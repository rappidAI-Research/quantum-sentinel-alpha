"""Generate the staged Hub card and figures from the public evidence dataset."""

import argparse
import html
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
STAGE = HERE / "huggingface"
EN_GENERATION = {
    "accuracy": "Decision accuracy", "precision": "Precision", "recall": "Recall", "f1": "F1",
    "strictRecall": "Strict recall", "falsePositiveRate": "False-positive rate",
    "abstentionRecall": "Abstention recall", "invalidRate": "Invalid responses",
}
EN_SCORES = {
    "developmentGlobal": "Development · global", "developmentMatched": "Development · matched pairs",
    "validationGlobal": "Validation · global", "validationMatched": "Validation · matched pairs",
}


def table(header, rows):
    return "\n".join("| " + " | ".join(map(str, row)) + " |" for row in (header, ["---"] * len(header), *rows))


def svg_bars(title, rows, formatter):
    width, track, x = 840, 445, 295
    height = 88 + 57 * len(rows)
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" role="img" aria-labelledby="title">',
        f'<title id="title">{html.escape(title)}</title><rect width="100%" height="100%" rx="12" fill="#f3f6fb"/>',
        f'<g font-family="system-ui,sans-serif" fill="#182e50" font-size="15"><text x="24" y="31" font-size="21" font-weight="600">{html.escape(title)}</text>',
        '<rect x="295" y="45" width="17" height="6" fill="#627c9e"/><text x="320" y="53">Ornith-1.5-9B</text>',
        '<rect x="476" y="43" width="17" height="10" fill="#1c59ab"/><text x="503" y="53">Quantum Sentinel Alpha</text>',
    ]
    for tick in range(5):
        xp = x + track * tick / 4
        parts.append(f'<path d="M{xp:g} 79V{height - 12}" stroke="#c3d0e0"/><text x="{xp:g}" y="73" text-anchor="middle" font-size="12">{formatter(tick / 4)}</text>')
    for i, (label, foundation, e2) in enumerate(rows):
        y = 90 + 57 * i
        parts.append(f'<text x="24" y="{y + 22}">{html.escape(label)}</text>')
        for v, offset, bar_height, fill in ((foundation, 4, 7, "#627c9e"), (e2, 20, 12, "#1c59ab")):
            parts.append(f'<rect x="{x}" y="{y + offset}" width="{v * track:.3f}" height="{bar_height}" fill="{fill}"/>'
                         f'<text x="{x + track + 86}" y="{y + offset + 10}" text-anchor="end">{formatter(v)}</text>')
    return "\n".join(parts + ["</g></svg>", ""])


def architecture_svg():
    width, y = 940, 126
    labels = [("Ornith-1.5-9B", "Pinned text model"), ("QLoRA", "NF4 base · BF16 compute"),
              ("E2 training", "Decision-token weight ×10"), ("Checkpoint 200", "Full-cohort selection"),
              ("Structured output", "Decision · CWE · span")]
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="940" height="232" viewBox="0 0 940 232" role="img" aria-labelledby="title">',
        '<title id="title">Foundation, E2 training and structured inference</title>',
        f'<rect width="{width}" height="232" rx="12" fill="#f3f6fb"/>',
        '<defs><marker id="arrow" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0 0 8 4 0 8" fill="#537196"/></marker></defs>',
        '<g font-family="system-ui,sans-serif" fill="#182e50" text-anchor="middle">',
        '<rect x="360" y="16" width="220" height="65" rx="8" fill="#e1edfc" stroke="#7191b9"/>',
        '<text x="470" y="43" font-size="17" font-weight="600">Sentinel Garden v6</text><text x="470" y="64" font-size="13">Detection and patch supervision</text>',
        '<path d="M470 84v34" stroke="#537196" marker-end="url(#arrow)"/>',
    ]
    for i, (title, desc) in enumerate(labels):
        x = 18 + i * 185
        parts.append(f'<rect x="{x}" y="{y}" width="164" height="75" rx="8" fill="white" stroke="#9eb2cb"/>'
                     f'<text x="{x + 82}" y="{y + 30}" font-size="16" font-weight="600">{title}</text>'
                     f'<text x="{x + 82}" y="{y + 53}" font-size="12">{desc}</text>')
        if i < len(labels) - 1:
            parts.append(f'<path d="M{x + 167} {y + 37}h16" stroke="#537196" marker-end="url(#arrow)"/>')
    return "\n".join(parts + ["</g></svg>", ""])


def generated():
    evidence = json.loads((HERE / "evidence.v1.json").read_text())
    gen, scores = evidence["generation"]["metrics"], evidence["decisionScores"]["metrics"]
    dev, val, arch, train = (evidence["splits"]["development"], evidence["splits"]["validation"],
                            evidence["architecture"], evidence["training"])
    pct = lambda value: f"{value:.1%}"
    score = lambda value: f"{value:.4f}"
    n = lambda value: f"{value:,}"
    generation = table(
        ("Metric", "Ornith Foundation", "Quantum Sentinel Alpha", "Denominator, Ornith / Alpha"),
        [(label, pct(gen[k]["foundation"]), pct(gen[k]["e2"]), f'{gen[k]["foundationN"]} / {gen[k]["e2N"]}' if gen[k]["foundationN"] is not None else "Harmonic mean")
         for k, label in EN_GENERATION.items()],
    )
    auc = table(("AUC measure", "Ornith Foundation", "Quantum Sentinel Alpha"),
                [(label, score(scores[k]["foundation"]), score(scores[k]["e2"])) for k, label in EN_SCORES.items()])
    corpus = table(("Approved split", "Detection", "Patch", "Total"),
                   [(k.capitalize(), n(train[k]["detection"]), n(train[k]["patch"]), n(train[k]["detection"] + train[k]["patch"]))
                    for k in ("train", "validation")])
    corpus += f'\n\nThe approved detection cohort contains {n(train["records"])} records across {n(train["repositories"])} repositories.'
    corpus += "\n\n" + table(("Detection records", "Training by language", "Validation by language"),
                               [(language, n(train["train"]["languages"][language.lower()]),
                                 n(train["validation"]["languages"][language.lower()]))
                                for language in ("Python", "JavaScript", "TypeScript", "Go")])
    config = table(("Setting", "Value"), [
        ("LoRA", f'Rank {arch["rank"]}, alpha {arch["alpha"]}, dropout {arch["dropout"]}'),
        ("Target modules", n(arch["targetModules"])), ("Trainable parameters", n(arch["trainableParameters"])),
        ("Training representation", f'{arch["trainingQuantization"]}, {arch["computeDtype"]} compute'),
        ("Decision-token weight", f'{arch["decisionWeight"]}×'),
        ("Seed and sequence limit", f'{arch["seed"]}, {n(arch["sequenceTokens"])} tokens'),
        ("Training hardware", arch["hardware"]), ("Completed optimizer steps", n(arch["optimizerSteps"])),
    ])
    sources = evidence["sources"]
    rev = evidence["reference"]["revision"]
    data = {
        "DEVELOPMENT": dev["cases"], "DEVELOPMENT_CLASSES": f'{dev["findings"]} findings, {dev["negatives"]} negatives and {dev["abstentions"]} abstentions',
        "GENERATION_TABLE": generation, "AUC_TABLE": auc, "DEV_PAIRS": dev["matchedPairs"], "VAL_PAIRS": val["matchedPairs"],
        "FOUNDATION_URL": f'https://huggingface.co/{evidence["reference"]["foundation"]}/tree/{rev}',
        "FOUNDATION_REV": rev, "LAYERS": arch["textLayers"], "PARAMETERS": n(arch["textParameters"]),
        "ARCHITECTURE_TABLE": config, "DATA_TABLE": corpus, "TRAIN_CONFIG": sources["trainingConfig"]["url"],
        "GARDEN": sources["gardenV6"]["url"], "EVALUATION": sources["resultsReport"]["publicMethod"], "DSO1": sources["dso1"]["url"],
        "DSO2": sources["dso2"]["url"],
    }
    text = (STAGE / "CARD.template.md").read_text()
    for key, value in data.items():
        text = text.replace("{{" + key + "}}", str(value))
    assert "{{" not in text
    return {
        "README.md": text,
        "performance.svg": svg_bars("Garden v6 development · generated decisions", [(label, gen[k]["foundation"], gen[k]["e2"]) for k, label in EN_GENERATION.items() if k != "invalidRate"], pct),
        "decision-scores.svg": svg_bars("BF16 decision-score discrimination", [(label, scores[k]["foundation"], scores[k]["e2"]) for k, label in EN_SCORES.items()], score),
        "architecture.svg": architecture_svg(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    for name, value in generated().items():
        target = STAGE / name
        if args.check:
            if target.read_text() != value:
                raise SystemExit(f"stale release documentation: {name}")
        else:
            target.write_text(value)


if __name__ == "__main__":
    main()
