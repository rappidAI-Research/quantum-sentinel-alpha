# Quantum Sentinel Alpha — Handoff v2.11

Stand: 2026-12-12. Nachfolger von Handoff v2.10, der unverändert bleibt.

## Repository-Stand

| | |
| --- | --- |
| Repository / Branch | `rappidAI-Research/quantum-sentinel-alpha`, `research/dso1-g1-preflight` |
| PR | #27, offen und ungemergt (so belassen) |
| Start dieser Runde | `0dc0fcc` (Beta-2) |
| Diese Runde | der Abschluss-Commit mit diesem Dokument |
| Aktueller Export | Beta-2, Manifest `d6ac478a…` (Beta-1 archiviert in `data/garden/v81/beta1/`) |
| Kohorten-Build | `data/garden/v81/cohorts/build.json` (62 Bestätigungs-, 22 Kalibrierungsfamilien) |
| Studienplan | **nicht eingefroren**, Vorbedingung von 300 Familien unerfüllt |

## Neu in dieser Runde

- **Kohorten-Builder** (`sentinel/garden/v81/cohort_build.py`):
  - Rechte-Gate vor jedem Abruf;
  - A2-Obergrenze;
  - Deduplizierung gegen Training, Entwicklung und untereinander;
  - Kalibrierung materialisiert, Bestätigung nur gezählt und per SHA-256 festgeschrieben;
  - `materialize-confirmation` über `cohorts.unseal`.
- **Power** (`cohorts power-d1`): Design-Effekt aus echten Clustergrößen, dazu Hochrechnungen für die Rechte-Szenarien.
- **Kohorten-Rechte** (`rights cohort-package` / `approve-cohorts`): Freigabe nur zur Evaluation (`approved_for_evaluation`), nie zum Training.
- **Smoke-Modus** (`sentinel/train/v81_smoke.py`):
  - 2 Schritte pro Foundation, SIGKILL und Wiederaufnahme, Dtype-Protokoll;
  - `eval-repro`.
- **Evaluation** (`sentinel/eval/garden_v8_eval.py`):
  - `--cases c_calibration | c_confirmation`;
  - `report --cases d1` (A2-Schätzer).
- **Studienplan** (`cohorts freeze-plan`): verweigert, solange eine Vorbedingung fehlt. D1-Arme trainieren nur unter dem eingefrorenen Plan.
- **Tier A** (`sentinel/garden/v81/tier_a.py`): 16 von 166 neuen Familien verifiziert.
- **AWS-Stufen:** `v81-cohorts`, `v81-unseal`, `v81-smoke`, `v81-report-d1`, `v81-tier-a`.

## Offene Owner-Entscheidungen

1. **Wie geht es mit D1 weiter?** Mit den versiegelten Pools sind höchstens etwa 170 Bestätigungsfamilien erreichbar (MDE etwa 0,05). Für +0,03 wären 550–600 nötig. Optionen:
   - **(a) Empfohlen:** keinen GPU-Lauf für D1 jetzt. Stattdessen vor jedem D1-Training eine neue, versionierte Bestätigungskohorte aus einem späteren OSV-Snapshot versiegeln; die Post-Cutoff-Pools wachsen mit der Zeit. Dazu die Kohorten-Rechte freigeben.
   - **(b)** D1 trotz Underpowering laufen lassen, mit MDE etwa 0,05–0,09. Ein Ergebnis wäre nur bei sehr großem Effekt aussagekräftig und verbraucht die Kohorte.
   - **(c)** D1 nur explorativ auf Kalibrierung und Entwicklung auswerten; die Bestätigungskohorte bleibt für eine stärkere Intervention.

   Jede Option außer „warten“ braucht einen neuen Eintrag in der Preregistrierung vor dem Training.
2. **Kohorten-Rechte** (`data/garden/v81/rights/COHORT_REVIEW_PACKAGE.md`, Evaluationsnutzung): 186 saubere Repositories, 28 mit Copyleft, 15 mit wechselnder Lizenzdatei, 12 mit nicht erkannter Lizenz, 10 ohne Lizenzdatei.
3. **GPU-Smoke-Test** (ca. 1,5 GPU-h, ca. 3 USD): Qwen, Ornith und die Reproduktion der Evaluation.
4. **`Garden-V8-Final-Results.json`** nachreichen.

## AWS-Befehle (in dieser Reihenfolge)

Branch-Stand holen:

```bash
git fetch origin research/dso1-g1-preflight && git checkout --detach FETCH_HEAD
```

**CPU:** Beta-2 auf dem Host. Er wird nur bei Byte-Gleichheit mit `d6ac478a…` geschrieben:

```bash
ESS_TOKENIZER_JSON=/path/to/tokenizer.json bash scripts/garden_v8_aws.sh v81-build
```

**CPU:** Kohorten-Build aus dem committeten Pool. Er muss `data/garden/v81/cohorts/build.json` exakt reproduzieren; `git diff --stat data/garden/v81/cohorts` muss danach leer sein:

```bash
ESS_TOKENIZER_JSON=/path/to/tokenizer.json bash scripts/garden_v8_aws.sh v81-cohorts
```

**CPU:** Fallanalyse der vorhandenen Evaluationsartefakte, einschließlich Q-Stufen und Patches:

```bash
bash scripts/garden_v8_aws.sh v81-cases
```

**G1, freigegeben:** ESS-C/D-Diagnose für jeden der sieben Arme:
- `ornith_e2_step200`
- `qwen_q1_step200`
- `qwen_q1_step346`
- `qwen_v8_primary`
- `qwen_v8_control`
- `qwen_v8_primary_step200`
- `qwen_v8_control_step200`

```bash
GARDEN_V8_EVAL_APPROVED=1 ESS1_GPU_APPROVED=1 bash scripts/garden_v8_aws.sh eval-cases --arm qwen_v8_control --cases ess_cd
```

Danach der Bericht:

```bash
bash scripts/garden_v8_aws.sh v81-report-cd
```

**Preflight auf dem GPU-Host.** Beim ersten Lauf die Referenz einfrieren:

```bash
bash scripts/garden_v8_aws.sh v81-preflight --arm d1_qwen_v81_control_s1234 --gpu --freeze-reference
```

**Erst nach Freigabe des Smoke-Tests** (Entscheidung 3):

```bash
GARDEN_V81_SMOKE_APPROVED=1 bash scripts/garden_v8_aws.sh v81-smoke --foundation qwen
```

```bash
GARDEN_V81_SMOKE_APPROVED=1 bash scripts/garden_v8_aws.sh v81-smoke --foundation ornith
```

```bash
GARDEN_V81_SMOKE_APPROVED=1 .venv/bin/python -m sentinel.train.v81_smoke eval-repro
```

Die Ergebnisse stehen in `runs/garden_v81/smoke/<arm>/smoke_report.json` und `runs/garden_v81/smoke/eval_repro/report.json`. Zurückkopieren und committen.

**Erst nach Entscheidung 2:** Kohorten-Rechte eintragen, mit dem Wortlaut des Owners:

```bash
.venv/bin/python -m sentinel.garden.v81.rights approve-cohorts --statement "WORTLAUT" --exclude-flags UNRECOGNIZED,DIFFERS
```

Danach den Kohorten-Build neu laufen lassen und die Power neu berechnen:

```bash
ESS_TOKENIZER_JSON=/path/to/tokenizer.json bash scripts/garden_v8_aws.sh v81-cohorts
```

```bash
.venv/bin/python -m sentinel.garden.v81.cohorts power-d1
```

**D1 erst, wenn `cohorts freeze-plan` durchläuft.** Der Befehl verweigert, solange eine Vorbedingung fehlt:

```bash
.venv/bin/python -m sentinel.garden.v81.cohorts freeze-plan
```

Dann die drei D1-Arme trainieren; derselbe Befehl setzt nach einer Unterbrechung fort:

```bash
GARDEN_V81_TRAIN_APPROVED=1 bash scripts/garden_v8_aws.sh v81-train --arm d1_qwen_v8_control_s2
```

```bash
GARDEN_V81_TRAIN_APPROVED=1 bash scripts/garden_v8_aws.sh v81-train --arm d1_qwen_v81_control_s1234
```

```bash
GARDEN_V81_TRAIN_APPROVED=1 bash scripts/garden_v8_aws.sh v81-train --arm d1_qwen_v81_control_s2
```

Danach Kalibrierung evaluieren, für jeden der vier D1-Arme:

```bash
GARDEN_V8_EVAL_APPROVED=1 bash scripts/garden_v8_aws.sh eval-cases --arm qwen_v8_control --cases c_calibration
```

Dann einmal entsiegeln, die Bestätigung evaluieren (vier Arme) und berichten:

```bash
GARDEN_V81_UNSEAL_APPROVED=1 ESS_TOKENIZER_JSON=/path/to/tokenizer.json bash scripts/garden_v8_aws.sh v81-unseal
```

```bash
GARDEN_V8_EVAL_APPROVED=1 bash scripts/garden_v8_aws.sh eval-cases --arm qwen_v8_control --cases c_confirmation
```

```bash
bash scripts/garden_v8_aws.sh v81-report-d1
```

**Nicht ändern:**
- historische Ergebnisse und das Kohortensiegel;
- Beta-2 und `build.json`. Eine neue Version braucht einen neuen Studienplan.
