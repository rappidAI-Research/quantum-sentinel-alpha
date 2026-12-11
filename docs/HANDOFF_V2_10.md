# Quantum Sentinel Alpha — Handoff v2.10

Stand: 2026-12-11. Nachfolger von Handoff v2.9, der unverändert bleibt.

## Repository-Stand

| | |
| --- | --- |
| Repository / Branch | `rappidAI-Research/quantum-sentinel-alpha`, `research/dso1-g1-preflight` |
| PR | #27, offen und ungemergt (so belassen) |
| Letzter unabhängig verifizierter Commit laut Auftrag | `b361607fb6820aaf84af6d418f9a3ffe2cf32b54` |
| Start dieser Runde | `fe37075` (Rechte-Commit) |
| Commits dieser Runde | `fa03a58`, `d6feb75`, `2abae86`, `86a0638`, `6e93827` und der Abschluss-Commit mit diesem Dokument |
| Eingefrorener Beta-Export | Manifest `f8ff688091af19fa3e58027cb1fade529f0a55389deafd0187154d3a77f50d9a` |
| Kohortensiegel | `data/garden/v81/cohorts/seal_lock.json` |

## Was diese Runde gebaut hat

- **Daten:**
  - `sentinel/garden/v81/intake.py`: OSV → Acquire → Lokalisierung → Rechte → v8-Builder → Qualifikation, mit Diversitätsgrenzen, Replay (`--replay`) und Stufenausbeute.
  - `sentinel/garden/v81/build.py`: Beta-Export mit den Modi Build, `--verify` (schreibt nie), `--materialize` (schreibt nur bei Byte-Gleichheit) und dem Schutz eingefrorener Artefakte.
  - `sentinel/garden/v81/verify_negative.py`: AST-Verifikation der Negative.
  - `sentinel/garden/v81/rights.py`: Prüfpaket der zweiten Welle (`data/garden/v81/rights/REVIEW_PACKAGE.md`).
- **Training:**
  - fünf v8.1-Arme in `sentinel/train/config.py` und `sentinel/train/garden_v8.py`, mit eigener Freigabe `GARDEN_V81_TRAIN_APPROVED`;
  - committete CPU-Pläne in `data/garden/v81/plans/`;
  - Preflight `sentinel/train/v81_preflight.py`, der Daten und Tokenisierung mit den Plänen vergleicht;
  - Kompatibilitätsmatrix `sentinel/train/v81_compat.py`.
- **Evaluation:**
  - `sentinel/eval/v81_metrics.py`: Scoring-Vertrag und Repository-Cluster-Bootstrap;
  - gehärtete Versiegelung und Studienplan in `sentinel/garden/v81/cohorts.py`;
  - Q- und Patch-Export in `sentinel/eval/v81_cases.py`.
- **AWS-Stufen** (`scripts/garden_v8_aws.sh`):
  - `v81-build` und `v81-verify`;
  - `v81-preflight`, `v81-plan`, `v81-train`;
  - `v81-cases`, `v81-report-cd`.
- **Dokumente:**
  - `docs/GARDEN_V81_ENGINEERING.md` mit der Statustabelle;
  - `docs/GARDEN_V81_DATASET.md` § 3b;
  - `docs/GARDEN_V81_PREREGISTRATION.md` (Vorschlag A2, gemessene Ausbeute);
  - `docs/MASTERPLAN_V2_10.md`, `docs/ERGEBNISBERICHT_V1_7.md`.

## Offene Owner-Entscheidungen

1. **Zweite Welle.** Bestätigung anhand von `data/garden/v81/rights/REVIEW_PACKAGE.md` (188 Repositories, 758 Advisories). Besonders zu prüfen:

   | Flag | Repositories | Advisories |
   | --- | ---: | ---: |
   | Copyleft | 30 | 65 |
   | Nicht erkannte Lizenz | 7 | 49 |
   | Lizenzdatei ändert sich zwischen Fix-Commits | 10 | 497 |

   Die 497 Advisories stammen überwiegend aus `tensorflow/tensorflow`, dessen Fixes meist C++ betreffen.
2. **Vorschlag A2**, vor dem Kohortenbau: höchstens 12 Familien pro Repository und Kohorte, Repository-Cluster-Bootstrap als primäres Intervall.
3. **Zeitpunkt von D1.** Empfehlung: erst nach zweiter Welle und C1/C2. Mit dem heutigen Beta wäre ein Ergebnis voraussichtlich „inconclusive“, und die einmalige Bestätigungskohorte wäre verbraucht.
4. **GPU-Smoke-Test** (ca. 0,5 GPU-h): separate Freigabe, nachdem der Scratch-Modus im Trainer gebaut ist.
5. **`Garden-V8-Final-Results.json`** nachreichen. Danach `python -m sentinel.eval.v81_audit --final-results PFAD` ausführen.

## Nächste Implementierungsschritte (CPU)

1. **C1/C2-Item-Builder.** Er nutzt den Intake für Validation-Bucket- und Post-Cutoff-Advisories:
   - Er erzeugt nur Kalibrierungs-Items.
   - Bestätigungs-Items entstehen erst durch `unseal`.
   - Optional mit Repository-Grenze (A2).
2. **Scratch-Modus im Trainer** für den Smoke-Test: eigener Ausgabeordner, 2 Schritte, kein Ledger-Eintrag als Training.
3. **Zweite Welle** nach Bestätigung. Sie schreibt nach `data/garden/v81/intake/second_wave/`, und der eingefrorene Beta bleibt reproduzierbar. Ein Export daraus ist eine neue Exportversion mit neuem Studienplan:

```bash
ESS_TOKENIZER_JSON=/path/to/tokenizer.json python -m sentinel.garden.v81.intake run --osv-dir OSV_DIR --second-wave
```

## AWS-Befehle (in dieser Reihenfolge)

Branch-Stand holen und ohne lokale Änderungen auschecken:

```bash
git fetch origin research/dso1-g1-preflight && git checkout --detach FETCH_HEAD
```

**G0, CPU:** Case-Export und Fehlertaxonomie, einschließlich Q-Stufen und Patches:

```bash
bash scripts/garden_v8_aws.sh v81-cases
```

**G0, CPU, Netzwerk für die öffentlichen Fix-Commits:** Beta-Export auf dem Host. Er wird nur bei Byte-Gleichheit geschrieben:

```bash
ESS_TOKENIZER_JSON=/path/to/tokenizer.json bash scripts/garden_v8_aws.sh v81-build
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

**Vor jedem v8.1-Training:** Preflight mit GPU. Beim ersten Lauf zusätzlich `--freeze-reference` angeben:

```bash
bash scripts/garden_v8_aws.sh v81-preflight --arm d1_qwen_v81_control_s1234 --gpu
```

**G2 erst nach erfüllten Vorbedingungen:**
- mindestens 300 Bestätigungsfamilien gebaut;
- Studienplan eingefroren mit `python -m sentinel.garden.v81.cohorts freeze-plan`.

Ein D1-Arm wird so gestartet; der gleiche Befehl setzt nach einer Unterbrechung fort:

```bash
GARDEN_V81_TRAIN_APPROVED=1 bash scripts/garden_v8_aws.sh v81-train --arm d1_qwen_v81_control_s1234
```

**Nicht ändern:**
- historische Ergebnisse und die v8-Kriterien;
- das Kohortensiegel und das Beta-Manifest. Eine neue Version braucht `--replace-frozen` und einen neuen Studienplan.

## Nachtrag 2026-12-11 (später): zweite Welle erledigt

**Owner-Entscheidung 1 ist umgesetzt:**
- Die Rechte sind eingetragen (`rights confirm-second-wave`).
- Die Intake der zweiten Welle ist gelaufen.
- Beta-2 ist der aktuelle Export: 887 Familien, Manifest `d6ac478a…`.
- Beta-1 liegt in `data/garden/v81/beta1/`.

**Weiter offen:**
- Owner-Entscheidungen 2 bis 5: A2, Zeitpunkt von D1, Smoke-Test, Final-Results.
- Der C1/C2-Builder.

Auf AWS baut `v81-build` jetzt Beta-2 aus der aufgezeichneten Kandidatenliste der zweiten Welle:

```bash
ESS_TOKENIZER_JSON=/path/to/tokenizer.json bash scripts/garden_v8_aws.sh v81-build
```

Beta-1 prüfen (nur lesend):

```bash
ESS_TOKENIZER_JSON=/path/to/tokenizer.json python -m sentinel.garden.v81.build --verify --wave 1
```

**Folgepunkt:** 16 Advisories mit abgekürzter Commit-SHA in OSV. Sie ließen sich über die GitHub-API auflösen; das wäre eine neue Intake-Version.
