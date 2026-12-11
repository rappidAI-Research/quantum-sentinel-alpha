# Quantum Sentinel Alpha — Handoff v2.9

Stand: 2026-12-11. Nachfolger von Handoff-Prompt v2.8 (lag nicht vor; wird nicht überschrieben).

## Repository-Stand

| | |
| --- | --- |
| Repository / Branch | `rappidAI-Research/quantum-sentinel-alpha`, `research/dso1-g1-preflight` |
| PR | #27, offen und ungemergt (so belassen) |
| Eingefrorener v8-Trainingscommit | `4c7bc163e9e5eef02d1e013d4d6ce9955228893b` |
| Evaluations-Hotfix | `70fde213944964b391d30fb60fe8780b33abaf89` (mit diesem Commit lief die Q-Stufe `v8-step200`) |
| Diese Runde (v8.1, nur CPU) | siehe den letzten Commit des Branches |

## Was diese Runde erstellt hat

- **Analysen:**
  - `sentinel/eval/v81_audit.py`: Zahlenverifikation, Power, Mehrfachvergleiche, Replikation.
  - `sentinel/garden/v81/forensics.py` und `surface.py`: Datenforensik und Baselines.
- **Werkzeuge für AWS:**
  - `sentinel/eval/v81_cases.py`: codefreier Case-Export und Fehlertaxonomie.
  - `--cases ess_cd` in `sentinel/eval/garden_v8_eval.py`: C/D-Diagnose, nutzt A/B wieder.
  - Neue Wrapper-Stufen `v81-cases`, `v81-report-cd` und `v81-build`.
- **Daten:**
  - `sentinel/garden/v81/negatives.py`: strukturell verifizierte, eigenschaftsbezogene Hard Negatives.
  - `sentinel/garden/v81/build.py`: v8.1-α-Export mit Gates und Manifest.
  - `sentinel/garden/v81/cohorts.py`: Power-Sizing, OSV-Pools und versiegelte Kohorten C1/C2.
- **Entwürfe:** `configs/train/v81_drafts/`, die D1/D2-Konfigurationen. Der Trainer kann sie noch nicht laden.
- **Dokumente:**
  - Root-Cause-Analyse: `docs/GARDEN_V81_RCA.md`
  - Datensatzbericht: `docs/GARDEN_V81_DATASET.md`
  - Preregistrierung: `docs/GARDEN_V81_PREREGISTRATION.md`
  - Gesamtmasterplan: `docs/MASTERPLAN_V2_9.md`
  - Ergebnisbericht: `docs/ERGEBNISBERICHT_V1_6.md`

## Offene Blocker

1. Die Einzelfall-Artefakte liegen nur auf AWS. Sie werden mit `bash scripts/garden_v8_aws.sh v81-cases` exportiert.
2. Die C/D-Diagnose braucht GPU-Freigabe G1.
3. Der Bau der Kohorten C1/C2 und die Datenerweiterung brauchen CPU-Zeit, Netzwerk und Platz (~20–40 GB). Die neuen Repositories brauchen zusätzlich Rechteentscheidungen des Owners (758 Advisories in nicht genehmigten Repositories).
4. Die Trainer-Integration für v8.1-Arme ist bewusst noch nicht gebaut. Sie hängt an G2 und am v8.1-β-Export.
5. Folgende Dokumente fehlen und sollten nachgereicht werden: `Garden-V8-Final-Results.json`, Masterplan v2.8, Ergebnisbericht v1.5, Handoff v2.8.

## Nächster Schritt für die nächste Sitzung

Owner-Entscheidung zu G0, G1 und zu den Rechten. Danach in dieser Reihenfolge:
1. Kohorten C1/C2 bauen (gleicher label-blinder Build wie v8).
2. Datenerweiterung aus den genehmigten Repositories.
3. Trainer-Integration der Entwürfe.
4. G2 mit der eingefrorenen Preregistrierung.

**Nicht ändern:** historische Ergebnisse, die v8-Kriterien und die versiegelte Bestätigungskohorte.

## AWS-Befehle

Zuerst den aktuellen Branch-Stand holen und ohne lokale Änderungen auschecken:

```bash
git fetch origin research/dso1-g1-preflight && git checkout --detach FETCH_HEAD
```

**G0, ohne GPU.** Case-Export und Fehlertaxonomie, danach den v8.1-α-Build:

```bash
bash scripts/garden_v8_aws.sh v81-cases
```

```bash
ESS_TOKENIZER_JSON=/path/to/tokenizer.json bash scripts/garden_v8_aws.sh v81-build
```

**G1, erst nach Freigabe.** Den Befehl für jeden der sieben Arme ausführen:

```bash
GARDEN_V8_EVAL_APPROVED=1 ESS1_GPU_APPROVED=1 bash scripts/garden_v8_aws.sh eval-cases --arm ornith_e2_step200 --cases ess_cd
```

Danach der Bericht:

```bash
bash scripts/garden_v8_aws.sh v81-report-cd
```
