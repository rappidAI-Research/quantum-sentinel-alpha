# Quantum Sentinel Alpha — Ergebnisbericht v2.7: Detection + Repair nach E2

Stand: 17.12.2026. Ausgangsstand `6fe0a88`.

> **Überholt durch [Ergebnisbericht v2.8](ERGEBNISBERICHT_V2_8.md):** Zahlen, Schritte, Binding und Befehle des aktuellen Kandidaten stehen dort. Dieser Bericht beschreibt Version 1 (unverändert als Historie). Technische Details: [GARDEN_V82_DETECTION_REPAIR.md](GARDEN_V82_DETECTION_REPAIR.md).

## 1. Kurzfassung

- Es gibt einen trainierbaren Kandidaten mit genau E2s zwei Aufgaben, Detection und Repair, auf den kuratierten V8.2-Daten, ohne Semantic. Konfiguration: `configs/sft/ornith15_9b_v82_detection_repair_s1234.yaml`.
- Foundation, QLoRA-Verfahren, Prompts, Antwortformate, Verlustfunktion und Reihenfolge entsprechen E2. Das habe ich im Code geprüft, nicht aus der Erinnerung übernommen.
- Detection umfasst alle r2-Detection-Records. Repair umfasst 388 Trainings- und 3 Validierungsbeispiele. Jedes Repair-Beispiel stammt aus dem verifizierten Paar seiner eigenen Familie, ist am Commit lizenzgeprüft und trägt eine eigene Evidenzstufe.
- Der Kandidat ist auf CPU bereit: 2.252 Trainingsbeispiele, 282 Schritte, 0 verworfene, CPU-Preflight ohne Fehler. **Die GPU-Qualifikation ist offen.** Kein Training wurde gestartet.
- Die Q-Stufe gegen E2 Step 200, V8.1 Multitask und V8.2 Multitask ist registriert. **Eine Verbesserung ist nicht gemessen und wird nicht behauptet.**
- V8.2, r2 und alle abgeschlossenen Läufe bleiben unverändert. PR #27 bleibt offen.

## 2. Vergleich

| | E2 (Referenz, Step 200) | V8.2 Semantic (Multitask) | **Neuer Kandidat** |
| --- | --- | --- | --- |
| Daten | Garden v6 | kuratiert V8.2 (Baseline) | kuratiert V8.2 (r2) |
| Aufgaben | Detection + Patch | Detection + Semantic | **Detection + Patch** |
| Trainingsbeispiele | 2.024 + 734 | 1.864 + 1.846 | **1.864 + 388** |
| Detection-Antwort | volle Antwort mit Evidenzsatz | Minimalantwort (`control_target`) | **volle Antwort (wie E2)** |
| Repair | `sentinel-patch-v1`, Upstream-Fix der Funktion | — | **`sentinel-patch-v1`, Fix aus dem eigenen Paar** |
| Gewichte | Entscheidungstoken ×10, Patch ×1 | Entscheidungstoken ×10 | **wie E2** |
| LoRA / Optimierung | r16 α32, lr 1e-4, 2 Epochen, 1×16 | gleich | **gleich** |
| Schritte | 346 (ausgewählt: 200) | 464 | **282 (Endpunkt: letzter Schritt)** |
| Status | trainiert | vorbereitet | vorbereitet, nicht trainiert |

## 3. Exakte Zahlen

| | Training | Validierung |
| --- | ---: | ---: |
| Detection finding / no_finding / abstain | 722 / 726 / 416 | 58 / 58 / 37 |
| Repair | 388 | 3 |
| Familien | 407 | 33 |
| Beispiele gesamt (SFT-Readiness) | 2.252 | 156 |
| Repair nach Sprache (Go / Python / JavaScript / TypeScript) | 135 / 128 / 75 / 50 | 0 / 0 / 3 / 0 |

## 4. Evidenz und Rechte der Repair-Beispiele

| Evidenz für den Patch selbst | Training | Validierung |
| --- | ---: | ---: |
| Der ausgeführte Fix ändert nichts außerhalb dieser Funktion; die verifizierte Änderung ist dieser Patch | 69 | 1 |
| Der ausgeführte Fix ändert auch anderen Code; die Ausführung deckt den Patch allein nicht ab | 48 | 2 |
| Vitest-Treffer, Prüfung offen | 1 | 0 |
| Nur statischer Mechanismus in dieser Funktion (Tier B) | 270 | 0 |

- Familien-Evidenz wird nicht automatisch übertragen. Kein Patch ist als Sicherheitsfix verifiziert; `security_verified` bleibt `false`, wie bei E2.
- **Rechte:** Bei allen 391 Beispielen ist die freigegebene Lizenzdatei an jedem Fix-Commit und an seinem ersten Vorgänger byte-identisch (SHA-256, upstream geprüft). Merge-Fixes werden wie in Garden über den ersten Vorgänger gelesen.
  - Wo eine Familie Datei-Hashes festhält (PatchEval), müssen genau diese Dateien an den beiden Revisionen liegen.
  - Grundlage: 354 Freigaben aus `approvals.yaml`, 37 aus `approvals_v81.yaml`.
  - Lizenzen: MIT 197, Apache-2.0 138, BSD 44, Zlib 5, AGPL-3.0 3, ISC 2, GPL-3.0 1, Unlicense 1. Copyleft nur mit dokumentierter Owner-Freigabe.

## 5. Ausschlüsse

| Grund | Training | Validierung |
| --- | ---: | ---: |
| Familien mit Paar | 405 | 33 |
| Paarpartner fehlt | 8 | 0 |
| Patch berührt die Finding-Zeilen nicht | 6 | 1 |
| Patch erzeugt einen Syntaxfehler | 0 | 1 |
| Teilt Advisory oder Commit mit einem Q-Evaluationsfall | 0 | 28 |
| Lizenz am Commit nicht prüfbar (abgekürzter Hash im Register) | 1 | 0 |
| PatchEval-Dateien stammen nicht vom ersten Vorgänger/Fix (andere Revision) | 2 | 0 |
| Lizenz am Commit weicht von der Freigabe ab | 0 | 0 |
| Doppelter Prompt | 0 | 0 |

**Nicht genutzt:** der v8.1-Repair-Index mit 594 Garden-v6-Paaren. Er lässt sich nur aus dem Garden-v6-Arbeitsverzeichnis materialisieren, und das fehlt auf diesem Host. Er bleibt ein Kandidatenpool und ist nicht freigegeben.

## 6. Unterschiede zum E2-Rezept

- **Daten:** kuratierte V8.2-Familien statt Garden v6.
- **Evidenzsatz:** In der Detection-Antwort steht v8s Evidenzsatz, oft eine Vorlage, statt des Advisory-Satzes aus v6. Dieser Satz ist auch der „Advisory“-Text im Patch-Prompt.
- **Patch-Herkunft:** Der Patch ist die Differenz der beiden Auszüge, die die Detection-Records zeigen. Fix-Kommentare sind ausgeblendet. E2 nutzte den Upstream-Patch der Funktion.
- **Endpunkt:** der letzte Schritt (282). E2 Step 200 wurde aus 346 Schritten ausgewählt.
- **Beobachtung:** alle 25 statt alle 10 Schritte. Das betrifft nur die Beobachtung, nicht das Training.
- **Trainingsschleife:** die modulare SFT-Schleife. Verlust, Maskierung und Reihenfolge sind dieselben Funktionen wie bei E2.

## 7. Tests, Rekonstruktion, Preflight

| Prüfung | Ergebnis |
| --- | --- |
| Export `verify` | byte-genau reproduziert, ohne Netz (Rechte-Record committet) |
| V8.2 Baseline / r2 / Ledger `verify` | unverändert, byte-genau |
| Readiness | `plan --write`: 0 verworfen; Binding `d189a684b5d4f681123fd6c47be0393907a2035f186bd36e358de8110be282de` |
| Neue Tests | `test_sft_patch.py` 13, `test_garden_v82_detection_repair.py` 11 |
| Gesamte Testsuite (lokal) | 2.700 bestanden, 31 übersprungen. 1 fehlgeschlagen: der vorbestehende V7-Test `test_historical_review_package_stays_exactly_reproducible`, wie in v2.5/v2.6; in CI grün |
| CPU-Preflight auf `04cb3e4` | Ergebnis `blocked`, nur wegen fehlender Owner-Freigaben. Konfiguration, Daten, Governance-Audit, Git, Tokenizer, Readiness, Ausgabeordner und Budget ok; Paketreferenz noch nicht eingefroren (Warnung, erst auf dem GPU-Host) |
| GPU-Preflight | **offen**: auf diesem Host gibt es keine GPU |
| Unabhängiger Review | 3 wichtige Befunde, alle behoben, jeweils mit Test: Rechte an allen Fix-Commits, eigene Owner-Freigabe `GARDEN_V82_REPAIR_TRAIN_APPROVED`, Revisionsbestätigung über PatchEval-Datei-Hashes (2 Familien ausgeschlossen). Merge-Fixes folgen wie in Garden dem ersten Vorgänger |
| CI auf `04cb3e4` | `test` (gesamte Suite) und `inference-cpu`: beide grün |

## 8. Offene Blocker und wissenschaftliche Grenzen

- **GPU-Qualifikation und Training:** offen. Nötig sind die Owner-Freigaben `SENTINEL_SFT_TRAIN_APPROVED`, die neue, eigene Freigabe `GARDEN_V82_REPAIR_TRAIN_APPROVED` und die Binding-Freigabe.
- **Detection-Records zweier PatchEval-Familien:** Ihre Repair-Beispiele sind ausgeschlossen, weil die Revisionen nicht bestätigt sind. Die Detection-Records stammen unverändert aus r2, dessen Rechteprüfung auf Repository-Ebene liegt.
- **Q-Stufe:** setzt voraus, dass der V8.2-Multitask-Kandidat trainiert und verifiziert ist.
- **Vergleich mit E2:** Der Unterschied ist total (Daten, Kuratierung, Evidenzsätze, Endpunkt, Schritte). Ein Einzelfaktor lässt sich nicht isolieren.
- **Explorativ:** Ohne unabhängige Bestätigungskohorte ist der Vergleich explorativ; die Development-Daten wurden schon mehrfach genutzt.
- **Was Repair-Metriken messen:** nur Format, Anwendbarkeit und Übereinstimmung mit dem Upstream-Fix. Funktionale und Sicherheitstests gibt es nicht.
- **Repair-Validierung:** nur 3 Beispiele, also ein schwaches Lernsignal im Lauf.

## 9. Befehle auf dem AWS-Host (im Repository)

Export materialisieren (nach `v81-build`):

```bash
bash scripts/garden_v8_aws.sh v82-detection-repair
```

Verifikation des Exports:

```bash
.venv/bin/python -m sentinel.garden.v82.detection_repair verify
```

CPU-Preflight:

```bash
.venv/bin/python -m sentinel.sft preflight configs/sft/ornith15_9b_v82_detection_repair_s1234.yaml --cpu
```

GPU-Preflight:

```bash
HF_HUB_OFFLINE=1 .venv/bin/python -m sentinel.sft preflight configs/sft/ornith15_9b_v82_detection_repair_s1234.yaml
```

Training (nur mit Owner-Freigaben; Wiederaufnahme mit `--resume`):

```bash
SENTINEL_SFT_TRAIN_APPROVED=1 GARDEN_V82_REPAIR_TRAIN_APPROVED=1 SENTINEL_SFT_DATA_BINDING=d189a684b5d4f681123fd6c47be0393907a2035f186bd36e358de8110be282de HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv/bin/python -m sentinel.sft train configs/sft/ornith15_9b_v82_detection_repair_s1234.yaml
```

Lauf verifizieren:

```bash
.venv/bin/python -m sentinel.sft verify configs/sft/ornith15_9b_v82_detection_repair_s1234.yaml
```

Q-Evaluation (vier Arme, eine Laufzeit):

```bash
SENTINEL_SFT_EVAL_APPROVED=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv/bin/python -m sentinel.eval.q eval --stage sft-ornith-v82-detection-repair
```
