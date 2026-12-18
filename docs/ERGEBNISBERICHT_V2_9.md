# Quantum Sentinel Alpha — Ergebnisbericht v2.9: Re-Runs und Tier-B-Zuverlässigkeit

Stand: 18.12.2026. Ausgangsstand `271c522`. Technische Details: [GARDEN_V82_DETECTION_REPAIR.md § 9 und § 10](GARDEN_V82_DETECTION_REPAIR.md).

> **Überholt durch [Ergebnisbericht v2.10](ERGEBNISBERICHT_V2_10.md):** Version 4 des Kandidaten (2.706 Trainingsbeispiele, Binding `4395655…`), deine Freigabe und der Startbefehl stehen dort. Dieser Bericht beschreibt Version 3 (unverändert als Historie).

## 1. Kurzfassung

- **Schritt 1, Re-Runs der unfertigen Tier-C-Familien:** 64 von 167 Familien wurden isoliert neu ausgeführt.
  - Dabei kamen drei echte Defekte im Verifier ans Licht und wurden behoben (Runner-Revision 4).
  - Ergebnis: **1 Familie neu verifiziert** (pyopenssl) und regulär aufgenommen. 3 weitere sind verifiziert, brauchen aber eine menschliche Prüfung.
  - Der Rest bleibt unfertig, überwiegend aus strukturellen Gründen.
- **Schritt 2, wie zuverlässig ist Tier B?** Gemessen an Ausführungsergebnissen ist Tier B **nicht nachweisbar zuverlässiger** als Tier C:
  - Tier B: 57 % Übereinstimmung (95 %-Intervall 39–73 %);
  - Tier C: 45 % (30–62 %).

  Der Unterschied ist nicht signifikant, auch nicht nach einer Sensitivitätskorrektur.
- **Kandidat:** 2.684 Trainingsbeispiele (vorher 2.678, E2: 2.758), neues Binding. Nicht trainiert; die GPU-Qualifikation ist offen.

## 2. Schritt 1: Re-Runs

**Ausgangslage:** 167 Tier-C-Familien (152 Training, 15 Validierung) hatten kein abgeschlossenes Ausführungsergebnis. Ein abgeschlossenes Ergebnis kann eine Familie auf Tier-A-Evidenz heben und damit in die Daten bringen.

| Runde | Familien | Ergebnis |
| --- | ---: | --- |
| 1: alle unfertigen (durch einen Container-Neustart abgebrochen) | 14 | 14 × identisches Ergebnis |
| 2: vorübergehende Fehlerklassen (Downloads, Installationen) | 43 | 3 Vitest-Abgleiche (Prüfung offen), 40 unfertig |
| 3: drei vergessene Python-Familien | 3 | 3 unfertig |
| 4: Python-Familien, deren Abhängigkeiten sich durch den Fix ändern | 12 | **1 verifiziert**, 11 unfertig |

**Gefundene Verifier-Defekte.** Die Fehlermeldungen der Wheel-Downloads zeigten, dass der Extraktor Pakete „erfunden“ hatte:
- `setup.py` wurde per Regex gelesen, dadurch zerfielen Umgebungsmarker in Bruchstücke wie `and` oder `python_version<`;
- tox-Faktor-Bedingungen (`django110: Django<1.11`) wurden als Paket `django110` gelesen;
- `requirements/python-version.txt` mit dem Inhalt `3.8` galt als Paket.

Der Fix parst `setup.py` jetzt per AST (ohne Ausführung) und liest dessen Test-Extras mit, so wie bei `setup.cfg` schon üblich. Die Isolation ist unverändert. Nur die 12 Familien mit tatsächlich geänderten Abhängigkeiten wurden neu ausgeführt.

**Neu verifiziert:** pyca/pyopenssl, GHSA-vp96-hxj8-p424 (CWE-636).
- Der Test des Fixes scheitert auf dem verwundbaren Stand und läuft nach dem Fix durch.
- Vorher scheiterte nur der Download, wegen der Bruchstücke `and` und `python_version<`.
- Die Familie ist über die neue Kurationsstufe r4 im Kandidaten.

**Verifiziert, aber Prüfung offen** (Vitest-Assertion-Abgleich; laut Policy entscheidet ein Mensch):
- octokit/plugin-paginate-rest.js, CVE-2025-25288 (ReDoS);
- octokit/request-error.js, CVE-2025-25289 (ReDoS);
- geelen/mcp-remote, CVE-2025-6514 (Command Injection).

Bei den beiden ReDoS-Fällen braucht der verwundbare Stand 12–17 s, der gefixte 1–2 s. Das ist plausibel, aber keine Freigabe. Ich erteile sie nicht selbst.

**Nicht erneut ausgeführt: 103 Familien.** Ihre Fehlerklassen sind deterministisch: In Runde 1 kam bei 14 von 14 Familien exakt dasselbe Ergebnis heraus. Die Klassen:
- Umgebungsfehler am verwundbaren Stand (45);
- nicht unterstützter Test-Runner (26);
- Fehler nicht auf Testebene (19);
- Laufzeitfehler (8);
- sonstige (5).

Ein erneuter Lauf mit demselben Runner bringt dort nichts.

**Weiter offen:**
- 31 Wheel-Fehler, überwiegend Pakete ohne Binary-Wheel für Python 3.12 (`ffmpeg`, `mysqlclient`, `pywin32` …);
- 5 Python-Familien scheitern jetzt beim Import, 3 davon vyper. Der Verifier speichert nur Ausgabe-Hashes; eine Diagnose bräuchte eigene Container-Läufe mit Log.

**Ehrliche Einordnung:** Der Ertrag ist klein: +1 Familie, +6 Beispiele. Die unfertigen Tier-C-Familien sind kein großes verstecktes Reservoir.

## 3. Schritt 2: Wie zuverlässig ist Tier B?

**Methode:** Für jede Familie mit abgeschlossenem Ausführungsergebnis wird geprüft, ob es das Label bestätigt. Gold sind nur endgültige Ergebnisse; Prüfung-offen-Fälle zählen nicht. Der Datensatz liegt in `data/garden/v82/tier_b_audit.json` und ist byte-genau reproduzierbar.

| | Übereinstimmung | 95 %-Intervall | ohne Harness-Fehler¹ |
| --- | ---: | --- | ---: |
| Tier B (statischer Mechanismus) | 17/30 = 57 % | 39–73 % | 17/24 = 71 % (51–85 %) |
| Tier C (nur Advisory) | 15/33 = 45 % | 30–62 % | 15/22 = 68 % (47–84 %) |
| Tier B, Go | 15/18 = 83 % | 61–94 % | gleich |
| Tier B, JavaScript + Python | 0/10 | je 0–43 % | 0/4 |
| Tier B, v8.1-Intake | 14/16 = 88 % | 64–97 % | gleich |
| Tier B, v8-Register | 3/14 = 21 % | 8–48 % | 3/8 = 38 % |

¹ Ohne die Fälle `reference_fix_fails_poc`: Dort scheitert der Test auch am gefixten Stand. Das spricht eher für ein Harness-Problem als gegen das Label.

**Was das bedeutet:**
- Statische Mechanismus-Evidenz (Tier B) macht ein Label nicht messbar verlässlicher als das Advisory allein. Nur Ausführungs-Evidenz (Tier A) ist ein gemessen starkes Signal. Tier B heißt ab jetzt „statisch, ungemessen“, nicht „belegt“.
- Die Übereinstimmung hängt eher an Sprache und Herkunft (Go, v8.1) als am Tier.
- **Kritischer Punkt:** Die schwächste Gruppe ist zugleich die größte im Kandidaten, nämlich Tier B aus dem v8-Register (3/14 Übereinstimmung): 239 von 425 Trainingsfamilien und 1.100 von 1.949 Detection-Records.

**Warum ich trotzdem nichts entfernt habe:**
- Die Stichproben sind zu klein: 8 bis 14 Messungen gegen über die Hälfte der Daten.
- Die Gold-Menge ist keine Zufallsstichprobe; nur Fixes mit eigenem Test können Gold sein.
- Die Widersprüche haben zwei Ursachen, von denen keine eindeutig ein falsches Label belegt:
  - Bei 5 lief der eigene Test des Fixes schon vor dem Fix durch;
  - bei 6 scheiterte er auch danach.
- Alle widersprechenden Familien sind ohnehin bereits ausgeschlossen.

**Was es klären würde:** eine menschliche Label-Stichprobe von Tier B, geschichtet nach Sprache und Herkunft. Das ist deine Entscheidung.

## 4. Was sich im Code geändert hat

| Änderung | Datei |
| --- | --- |
| Runner-Revision 4: Abhängigkeits-Extraktor (AST für `setup.py`, tox-Faktoren, Versionsdateien) | `sentinel/garden/v8/regress.py` |
| Re-Runs schreiben einen eigenen Evidenz-Record (`--summary`) und können auf Familien eingeschränkt werden (`--families`). Ein abgeschlossener Eintrag geht nie verloren, auch nicht durch eine veraltete Vorversion. | `sentinel/garden/v82/execution.py` |
| Kurationsstufe r4 = r3 auf dem neuen Evidenz-Record; Baseline, r2 und r3 bleiben byte-genau | `sentinel/garden/v82/curate.py` |
| Detection+Repair-Export Version 3 auf Basis r4; Rechte neu geprüft | `sentinel/garden/v82/detection_repair.py`, `data/garden/v82/dr/` |
| Tier-B-Audit (neu) | `sentinel/garden/v82/tier_b_audit.py` |
| Patch-Scorer: eine `SyntaxWarning` zählt nicht mehr als Syntaxfehler, auch nicht unter `python -W error` | `sentinel/eval/patch.py` |

## 5. Zahlen des Kandidaten

| | Version 2 | **Version 3 (aktuell)** | E2 |
| --- | ---: | ---: | ---: |
| Detection (Training) | 1.945 | **1.949** | 2.024 |
| Repair (Training) | 733 | **735** | 734 |
| **Trainingsbeispiele** | 2.678 | **2.684** | 2.758 |
| Familien / unabhängige Fixes | 424 / 404 | **425 / 405** | ≈ 848 |
| Schritte | 336 | 336 | 346 |

Binding: `7ce4488c9ff07e4fb86810f44adc6a00aa6e0934adf1d4608d5a607ecf1ff6cd`

## 6. Prüfungen

| Prüfung | Ergebnis |
| --- | --- |
| Baseline / r2 / r3 `verify` | byte-genau, unverändert |
| r4, Detection+Repair v3, Tier-B-Audit `verify` | byte-genau reproduzierbar |
| Readiness | 2.684 / 171 Beispiele, 0 verworfen, 336 Schritte, Schätzung 1,48 GPU-h |
| Neue Regressionstests | Extraktor-Defekte, Evidenz-Record, r4-Governance, Tier-B-Audit, Scorer-Warnung |
| Gesamte Suite (lokal) | 2.705 bestanden, 31 übersprungen; ausgenommen der vorbestehende V7-Test, lokal rot und in CI grün |
| CPU-Preflight auf `a2f889d` | `blocked` nur wegen fehlender Owner-Freigaben; Daten, Governance, Git, Tokenizer, Readiness und Budget ok; Paketreferenz-Warnung (erst auf dem GPU-Host) |
| CI auf `a2f889d` | `test` und `inference-cpu` grün |
| GPU-Preflight | offen: auf diesem Host gibt es keine GPU |

## 7. Befehle auf dem AWS-Host

Export materialisieren:

```bash
bash scripts/garden_v8_aws.sh v82-detection-repair
```

CPU-Preflight:

```bash
.venv/bin/python -m sentinel.sft preflight configs/sft/ornith15_9b_v82_detection_repair_s1234.yaml --cpu
```

GPU-Preflight:

```bash
HF_HUB_OFFLINE=1 .venv/bin/python -m sentinel.sft preflight configs/sft/ornith15_9b_v82_detection_repair_s1234.yaml
```

Training (nur mit Owner-Freigaben):

```bash
SENTINEL_SFT_TRAIN_APPROVED=1 GARDEN_V82_REPAIR_TRAIN_APPROVED=1 SENTINEL_SFT_DATA_BINDING=7ce4488c9ff07e4fb86810f44adc6a00aa6e0934adf1d4608d5a607ecf1ff6cd HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv/bin/python -m sentinel.sft train configs/sft/ornith15_9b_v82_detection_repair_s1234.yaml
```

Q-Evaluation:

```bash
SENTINEL_SFT_EVAL_APPROVED=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv/bin/python -m sentinel.eval.q eval --stage sft-ornith-v82-detection-repair
```

## 8. Offene Entscheidungen (deine)

1. Die 3 Vitest-Familien prüfen und freigeben oder ablehnen.
2. Eine menschliche Label-Stichprobe von Tier B in Auftrag geben.
3. Den Kandidaten freigeben: `GARDEN_V82_REPAIR_TRAIN_APPROVED`, `SENTINEL_SFT_TRAIN_APPROVED` und das Binding.
