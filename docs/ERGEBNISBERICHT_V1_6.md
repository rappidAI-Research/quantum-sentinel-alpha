# Quantum Sentinel Alpha — Ergebnisbericht v1.6

Stand: 2026-12-11. Nachfolger von Ergebnisbericht v1.5 (dieser lag nicht vor und wird nicht überschrieben).

Alle Zahlen stammen aus den committeten Ergebnisdateien (`data/garden/v8/results/`) und sind reproduzierbar:
- `python -m sentinel.eval.v81_audit`
- `python -m sentinel.garden.v81.forensics`

Nicht verifizierbar waren die Development-Zahlen der finalen v8-Arme aus der Q-Stufe `v8`, weil `Garden-V8-Final-Results.json` fehlte.

## 1. Garden v8 — Ergebnisse

### Eingefrorene v8-Validierungsfamilien, B_context (primäre Kohorte)

| Arm | Cross-pair AUC | Recall @10 % FPR | Gen. Recall | Gen. FPR | Strict Recall | Abstention Recall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| E2 Step 200 (Ornith) | 0.696 | 0.215 | 0.328 | 0.164 | 0.090 | 0.000 |
| Q1 Step 200 | 0.686 | 0.264 | 0.373 | 0.209 | 0.104 | 0.156 |
| Q1 Step 346 | 0.665 | 0.234 | 0.224 | 0.104 | 0.104 | 0.063 |
| v8 Control | 0.681 | 0.239 | 0.433 | 0.194 | 0.164 | 0.781 |
| v8 Primary | **0.732** | 0.269 | 0.537 | 0.269 | 0.119 | 0.813 |
| v8 Control Step 200 | 0.623 | 0.225 | 0.164 | 0.060 | 0.060 | 0.688 |
| v8 Primary Step 200 | 0.677 | 0.209 | 0.433 | 0.224 | 0.104 | 0.656 |

**Vorregistrierter Primärvergleich** (Primary − Control):
- Cross-pair AUC +0.051 [−0.012; 0.115]
- Recall @10 % FPR +0.030 [−0.121; 0.194]

**Ergebnis:** nicht erreicht. Gefordert waren +0.03 und +0.08 als Punktgewinne, mit einem Intervall, das 0 ausschließt.

### ESS, B_context (40 Familien, separat berichtet)

| Arm | Cross-pair AUC | Recall @10 % FPR |
| --- | ---: | ---: |
| E2 Step 200 | 0.766 | 0.375 |
| Q1 Step 200 | 0.759 | 0.500 |
| Q1 Step 346 | **0.784** | **0.525** |
| v8 Control | 0.743 | 0.400 |
| v8 Primary | 0.719 | 0.350 |

## 2. Methodische Befunde (neu in v1.6)

- **Keine Signifikanz:** Kein vorregistrierter Vergleich übersteht die Holm-Korrektur, weder auf der v8-Validierung noch auf ESS (je 48 Intervalle).
- **Keine Replikation:** Die Rangfolge der Arme repliziert nicht. Spearman v8-Validierung vs. ESS: Cross-pair AUC −0.04, Matched-Pair-AUC −0.86.
- **Zu kleine Kohorten:** Die minimal nachweisbare Differenz liegt bei 0.077 Cross-pair AUC (v8-Validierung) und 0.126 (ESS). Für +0.03 sind etwa 440 Familien nötig, für +0.08 Recall @10 % FPR etwa 510.
- **Matched-Pair-AUC ist längenverzerrt:**
  - „Kürzer = verwundbar“ erreicht 0.75–0.80.
  - Ein Oberflächenmodell erreicht 0.81 auf den v8-Validierungsfamilien.
  - Cross-pair AUC dagegen liegt bei Oberflächen-Baselines nur bei 0.49–0.63. Das Modellsignal (0.62–0.78) ist also echt.
- **Mehr Schritte helfen beiden Armen gleich:** Von Step 200 bis zum finalen Step gewinnen Primary und Control gleich viel (+0.055 bzw. +0.058).
- **Grounding:** Der v8 Primary hat 0 % unbelegte Identifier, gibt aber nur 0.26 geprüfte Identifier pro Item aus (E2: 0.87). Es ist überwiegend Formatlernen.
- **Patch:** Bei Step 200 liegt die Anwendbarkeit bei Primary 35.9 % und Control 46.7 % (verifiziert). Für die finalen Arme gilt laut Auftrag 34.8 % gegenüber E2 58.7 % (nicht verifizierbar).

## 3. Garden v8.1 — CPU-Ergebnisse dieser Runde

Details stehen in `docs/GARDEN_V81_DATASET.md`.

- **Hard Negatives:** Strukturell verifizierte, eigenschaftsbezogene Hard Negatives sind selten. Nach sechs geprüften Regel-Iterationen bleiben 15 von etwa 160.000 gescannten Funktionen. Alle 15 haben einen echten Schutzmechanismus (KI-gestützte Vollprüfung, keine menschliche Prüfung).
- **v8.1-α-Export:** v8 plus 30 Negative-Records (15 Funktionen in den Bedingungen A und B) plus 4 CWE-Verfeinerungen. Er ist deterministisch reproduzierbar (Manifest `690f4562…`) und hat alle Gates bestanden. Als Trainingskandidat ist er zu ähnlich zu v8.
- **CWE-Labels:** 29 % der Trainingsfamilien tragen abstrakte CWE-Labels. Deterministisch verfeinerbar sind nur 4.
- **OSV-Pools** (Snapshot 2026-12-09, Go/npm/PyPI) zeigen, was die öffentlichen Daten hergeben:
  - 1.274 neue Advisories in Train-Bucket-Repositories, davon 516 in bereits genehmigten Repositories;
  - 263 neue Advisories im Validation-Bucket;
  - 743 in der zeitlichen Quarantäne.
- **Versiegelte Kohorten:** Die neuen Bestätigungskohorten sind eingefroren (705 Advisories, SHA-256-Commitments).

## 4. Bewertung

Garden v8 hat keinen nachgewiesenen Fortschritt der Sicherheitserkennung gebracht, aber auch keinen nachgewiesenen Rückschritt. Die Evaluationsbasis war zu klein, um Unterschiede der erreichten Größe zu erkennen.

Belastbar sind nur drei Dinge:
- echtes, über Oberflächenmerkmale hinausgehendes Ranking-Signal aller Arme (Cross-pair AUC 0.62–0.78);
- deutlich verbesserte explizite Abstention der v8-Arme;
- eine Patch-Regression ohne Patch-Training.
