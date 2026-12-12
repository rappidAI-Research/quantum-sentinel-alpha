# Quantum Sentinel Alpha — Handoff v2.12

> Historischer Stand. Die Projektion und Ausführungsempfehlungen wurden durch [Ergebnisbericht v1.9](ERGEBNISBERICHT_V1_9.md) und [Übergabe v2.13](HANDOFF_V2_13.md) ersetzt.

Stand: 2026-12-12. Nachfolger von Handoff v2.11, der unverändert bleibt.

## Repository-Stand

| | |
| --- | --- |
| Repository / Branch | `rappidAI-Research/quantum-sentinel-alpha`, `research/dso1-g1-preflight` |
| PR | #27, offen und ungemergt |
| Start dieser Runde | `44db666` |
| Aktueller Export | Beta-2, Manifest `d6ac478a…` (unverändert, Referenz) |
| Endergebnisse v8 | `data/garden/v8/results/q_v8.json` (verifiziert) |
| Kohorte v1 | gebaut: 62 Bestätigungs- und 22 Kalibrierungsfamilien; versiegelt, ungenutzt |
| Kohorte v2 | Pool, Messung, Rechte-Paket und Hochrechnung; **noch nicht versiegelt** (Schlüssel und Entscheidungen fehlen) |
| Studienplan | nicht eingefroren (Gates unerfüllt) |
| Trainingsbereitschaft | **Technisch bereit für Smoke und G1.** Für eine Bestätigungsstudie fehlen die Owner-Entscheidungen 2 bis 4. |

## Offene Owner-Entscheidungen

1. **GPU-Smoke-Test freigeben:** `GARDEN_V81_SMOKE_APPROVED=1`, gemeinsames Budget ≤ 2 h, ca. 3,7 USD.
2. **Rechte der Kohorte v2,** nur zur Evaluation (`data/garden/v81/rights/COHORT_REVIEW_PACKAGE_V2.md`, 1.841 Repositories):

   | Gruppe | Repositories |
   | --- | ---: |
   | sauber | 1.359 |
   | Copyleft | 213 |
   | Lizenzdatei ändert sich zwischen Fix-Commits | 89 |
   | nicht erkannte Lizenz | 46 |
   | ohne Lizenzdatei | 148 |

   Empfehlung: die sauberen und die Copyleft-Repositories freigeben. Das ergibt etwa 476 Familien bei einer MDE von 0,028.
3. **Reservierung des v2-Pools:** Die 1.511 c3-Repositories und alle v2-Advisories gehen nie ins Training.
4. **Partitionsschlüssel:** Du erzeugst ihn selbst auf dem Evaluations-Host und behältst ihn.
5. **Amendment A3:** Eine künftige Bestätigungsstudie nutzt v2.
6. **Nach G1:** Welche Screening-Trainings sollen laufen? Standard ist der Reparatur-Erhalt; dessen Patch-Datenpfad für Beta-2 ist noch zu bauen.

## AWS-Befehle (in dieser Reihenfolge)

Branch-Stand holen:

```bash
git fetch origin research/dso1-g1-preflight && git checkout --detach FETCH_HEAD
```

Preflight auf dem GPU-Host; beim ersten Lauf die Referenz einfrieren:

```bash
bash scripts/garden_v8_aws.sh v81-preflight --arm d1_qwen_v81_control_s1234 --gpu --freeze-reference
```

**Erst nach Entscheidung 1:** Smoke-Test. Alle drei Stufen teilen ein Budget von 2 h und brechen beim ersten Fehler ab:

```bash
GARDEN_V81_SMOKE_APPROVED=1 bash scripts/garden_v8_aws.sh v81-smoke --foundation qwen
```

```bash
GARDEN_V81_SMOKE_APPROVED=1 bash scripts/garden_v8_aws.sh v81-smoke --foundation ornith
```

```bash
GARDEN_V81_SMOKE_APPROVED=1 .venv/bin/python -m sentinel.train.v81_smoke eval-repro
```

**G1 (freigegeben),** für jeden der sieben Arme:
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

Fallanalyse der vorhandenen Artefakte, einschließlich Q-Stufen und Patches:

```bash
bash scripts/garden_v8_aws.sh v81-cases
```

**Erst nach den Entscheidungen 2 bis 4:** Rechte und Reservierung eintragen, jeweils mit deinem Wortlaut:

```bash
.venv/bin/python -m sentinel.garden.v81.rights approve-cohorts --scope v2 --statement "WORTLAUT" --exclude-flags UNRECOGNIZED,DIFFERS
```

```bash
.venv/bin/python -m sentinel.garden.v81.cohorts_v2 reserve --statement "WORTLAUT"
```

Den Schlüssel erzeugst du einmal selbst, außerhalb des Repositorys:

```bash
.venv/bin/python -m sentinel.garden.v81.cohorts_v2 keygen --key-file /secure/garden_v81_cohort.key
```

Dann auf dem Evaluations-Host versiegeln, bauen und die Gates prüfen:

```bash
GARDEN_V81_COHORT_KEY_FILE=/secure/garden_v81_cohort.key bash scripts/garden_v8_aws.sh v81-cohorts-v2 seal
```

```bash
GARDEN_V81_COHORT_KEY_FILE=/secure/garden_v81_cohort.key ESS_TOKENIZER_JSON=/path/to/tokenizer.json bash scripts/garden_v8_aws.sh v81-cohorts-v2 build
```

```bash
.venv/bin/python -m sentinel.garden.v81.cohorts gates
```

**Screening** (ohne Bestätigungskohorte; nach einem freigegebenen Screening-Training):

```bash
bash scripts/garden_v8_aws.sh v81-screening --candidate v81_d1_qwen_v81_control_s1234 --reference qwen_v8_control
```

**Bestätigung nur, wenn das Screening „advance“ ergibt.** `freeze-plan --cohort v2` verweigert, solange ein Gate fehlt:

```bash
.venv/bin/python -m sentinel.garden.v81.cohorts freeze-plan --cohort v2
```

Danach Training, dann einmalige Entsiegelung (`GARDEN_V81_UNSEAL_APPROVED=1 … v81-cohorts-v2 unseal`) und der Bericht `v81-report-d1-v2`.

## Bekannte Restpunkte

- **Reparatur-Erhalt:** Der Patch-Datenpfad für Beta-2 fehlt; er braucht die gesteuerte Patch-Supervision der v6-Pipeline.
- **Tier A:** PyPI-Pakete ohne Binary-Wheel und npm-Monorepos ohne erkennbaren Test-Runner. Siehe docs/GARDEN_V81_DATASET.md § 3d.
- **Abgekürzte Commit-SHAs:** 16 Advisories mit abgekürzter Commit-SHA in OSV.
