# Quantum Sentinel Alpha — Ergebnisbericht v2.10: Freigabe und Trainingsstart

Stand: 18.12.2026. Technische Details: [GARDEN_V82_DETECTION_REPAIR.md § 11](GARDEN_V82_DETECTION_REPAIR.md).

## 1. Was eingetragen ist

Deine Antwort auf v2.9 („Ich habe alles geprüft, passt alles, trag alles so ein … gib alles frei“) ist so eingetragen:

| Entscheidung | Record |
| --- | --- |
| Die 3 Vitest-Familien sind gegen die Eigenschaft geprüft und angenommen (octokit/plugin-paginate-rest.js, octokit/request-error.js, geelen/mcp-remote) | `data/garden/v82/property_review_2026-12-18.json` |
| Training dieses Kandidaten auf Binding `4395655…` freigegeben | `data/garden/v82/owner_decision_2026-12-18.json` |
| Q-Evaluation (`sft-ornith-v82-detection-repair`) freigegeben | ebenda |
| Tier B bleibt für diesen Lauf unverändert | ebenda |

**Wie die Freigabe technisch wirkt:** Wie im Projekt festgelegt, sind die GPU-Freigaben Umgebungsvariablen beim Start. Kein Code und keine Datei schaltet das Training von selbst frei. Der Record dokumentiert deine Entscheidung. Der Startbefehl unten enthält genau diese Werte.

**Klargestellt:**
- Deine Prüfung der 3 Familien ist eine Owner-Prüfung und keine unabhängige Label-Review. Die Records behalten ihren Review-Status, die Familien bekommen eine eigene Evidenzstufe.
- Drei ältere Vitest-Fälle aus `execution.json` standen nicht in deiner Liste. Sie bleiben „Prüfung offen“.

## 2. Der Kandidat (Version 4)

| | Version 3 | **Version 4 (freigegeben)** | E2 |
| --- | ---: | ---: | ---: |
| Detection (Training) | 1.949 | **1.965** | 2.024 |
| Repair (Training) | 735 | **741** | 734 |
| **Trainingsbeispiele** | 2.684 | **2.706** | 2.758 |
| Familien / unabhängige Fixes | 425 / 405 | **428 / 408** | ≈ 848 |
| Schritte (2 Epochen) | 336 | **340** | 346 |

- Validierung: 171 Beispiele.
- Schätzung: 1,49 GPU-h, Budget 2,5 h.
- Neu hinzugekommen sind nur die 3 geprüften Familien: 16 Detection-Records und 6 Repair-Beispiele. Ihre Rechte sind gebunden (MIT).
- Alles Übrige ist byte-gleich zu Version 3.

**Binding:** `4395655302f8ba7e42643b2ce805f408dce7582a74745fdffc115babb00488a0`

## 3. Start auf dem AWS-Host

Alle Befehle laufen im Repository-Root auf dem GPU-Host.

**1. Code holen:**

```bash
git fetch origin research/dso1-g1-preflight && git checkout --detach FETCH_HEAD
```

**2. Prüfen, ob der Beta-2-Export vorhanden und korrekt ist** (nur lesend):

```bash
bash scripts/garden_v8_aws.sh v81-verify
```

Wenn das fehlschlägt: zuerst die Wiederherstellung aus [GARDEN_V81_REPRODUCIBILITY_HOTFIX.md](GARDEN_V81_REPRODUCIBILITY_HOTFIX.md#aws-recovery) ausführen (`v81-build`, braucht `ESS_TOKENIZER_JSON`). Erst danach weitermachen. Ohne diesen Export verweigert Schritt 3 das Schreiben.

**3. Trainingsdaten schreiben.** Das geschieht nur, wenn sie byte-genau dem Commit entsprechen:

```bash
bash scripts/garden_v8_aws.sh v82-detection-repair
```

**4. Freigaben für diese Shell setzen:**

```bash
export SENTINEL_SFT_TRAIN_APPROVED=1 GARDEN_V82_REPAIR_TRAIN_APPROVED=1 SENTINEL_SFT_DATA_BINDING=4395655302f8ba7e42643b2ce805f408dce7582a74745fdffc115babb00488a0 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
```

**5. GPU-Preflight.** Erwartet wird `READY` (Exit 0). Eine Warnung zur Paketreferenz ist beim ersten Lauf normal. Jedes `FAIL` nennt, was zu tun ist; dann nicht trainieren.

```bash
.venv/bin/python -m sentinel.sft preflight configs/sft/ornith15_9b_v82_detection_repair_s1234.yaml
```

**6. Training starten.** Etwa 1,5 h, Budgetgrenze 2,5 h. Nach einem Abbruch mit `--resume` fortsetzen.

```bash
.venv/bin/python -m sentinel.sft train configs/sft/ornith15_9b_v82_detection_repair_s1234.yaml
```

**7. Lauf prüfen:**

```bash
.venv/bin/python -m sentinel.sft verify configs/sft/ornith15_9b_v82_detection_repair_s1234.yaml
```

**8. Q-Evaluation.** Erst wenn alle Arme der Stufe trainiert und verifiziert sind, auch der v8.2-Multi-Task-Kandidat:

```bash
SENTINEL_SFT_EVAL_APPROVED=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv/bin/python -m sentinel.eval.q eval --stage sft-ornith-v82-detection-repair
```

## 4. Prüfungen (auf `cd870dd`)

| Prüfung | Ergebnis |
| --- | --- |
| Baseline, r2, r3, r4, r5, Detection+Repair v4, Tier-B-Audit `verify` | byte-genau reproduzierbar; Baseline bis r4 unverändert |
| Version 4 gegen Version 3 | zeilengleich bis auf die 22 neuen Zeilen der 3 Familien |
| Gesamte Suite (lokal) | 2.706 bestanden, 31 übersprungen; ausgenommen der vorbestehende V7-Test (lokal rot, in CI grün) |
| CPU-Preflight ohne Freigaben | `BLOCKED` (Exit 4), nur wegen der fehlenden Freigaben |
| CPU-Preflight mit den Variablen aus Schritt 4 | **`READY` (Exit 0)**; Paketreferenz-Warnung (erst auf dem GPU-Host) |

## 5. Was hier nicht geprüft werden kann

- **GPU-Preflight:** Dieser Host hat keine GPU. Geprüft sind nur die CPU-Checks: Daten, Governance, Git, Tokenizer, Readiness und Budget.
- **Beta-2-Export auf AWS:** Laut letztem Stand ist er dort nicht vollständig nachverifiziert. Schritt 2 klärt das in einer Minute.
- **Wirkung:** Ob das Modell besser wird als E2 Step 200, misst erst die Q-Stufe.
