# Quantum Sentinel Alpha — Ergebnisbericht v2.8: Detection + Repair auf E2-Größe

Stand: 17.12.2026. Ausgangsstand `13ac36b`. Technische Details: [GARDEN_V82_DETECTION_REPAIR.md § 8](GARDEN_V82_DETECTION_REPAIR.md).

> **Überholt durch [Ergebnisbericht v2.9](ERGEBNISBERICHT_V2_9.md):** Version 3 des Kandidaten (2.684 Trainingsbeispiele, Binding `7ce4488c…`) und die aktuellen Befehle stehen dort. Dieser Bericht beschreibt Version 2 (unverändert als Historie).

## 1. Kurzfassung

- **Auftrag:** etwa so viele Beispiele wie E2, bei höherer Qualität.
- **Erreicht:**
  - 2.678 Trainingsbeispiele, das sind 97 % von E2s 2.758.
  - Repair: 733 Beispiele, bei E2 waren es 734.
  - Jedes Beispiel erfüllt mindestens die Evidenzanforderung der vorigen Version.
- **Nicht erreicht:** E2s Zahl unabhängiger Schwachstellen. Es sind 424 Familien gegen etwa 848 bei E2. Der Grund steht in Abschnitt 4.
- **Unverändert:** V8.2-Baseline, r2 und alle abgeschlossenen Läufe. Nicht trainiert; die GPU-Qualifikation ist offen.

## 2. Was sich geändert hat

1. **Neue Kurationsstufe r3:** r2 plus 17 Trainings- und 3 Validierungsfamilien.
   - Bei diesen Familien nennt das Go-Security-Team in einem geprüften vulndb-Bericht genau die Zielfunktion als verwundbar und listet den Fix-Commit.
   - Diese Bestätigung ist eine menschliche Prüfung der Lokalisierung. Sie ist nicht völlig unabhängig, weil das Werkzeug geänderte Funktionen vorschlagen kann.
   - Die Records bleiben Tier C. Ihre Evidenzstufe ist eigens ausgewiesen.
2. **Repair in beiden Code-Varianten:** mit Kontext und nur die Funktion, wie es bei Detection schon immer war.
   - Beide Beispiele einer Familie sind Ansichten **desselben** verifizierten Fixes.
   - Unabhängig sind 404 Fixes.

**Bewusst nicht gemacht:**
- 431 Tier-C-Familien ohne Zusatzevidenz aufnehmen. Das hätte E2s Familienzahl erreicht, aber nur auf E2s Evidenzniveau.
- Patches erzeugen oder Evidenz unterstellen.

## 3. Zahlen

| | E2 | Version 1 | **Version 2 (aktuell)** |
| --- | ---: | ---: | ---: |
| Detection (Training) | 2.024 | 1.864 | **1.945** |
| Repair (Training) | 734 | 388 | **733** |
| **Trainingsbeispiele gesamt** | **2.758** | 2.252 | **2.678** |
| Unabhängige Schwachstellen | ≈ 848 | 407 | **424** (Repair: 404) |
| Schritte | 346 (Step 200 ausgewählt) | 282 | **336** (letzter Schritt) |
| Validierung | — | 156 | 171 |

**Detection in Version 2:**

| | finding | no_finding | abstain |
| --- | ---: | ---: | ---: |
| Training | 753 | 757 | 435 |
| Validierung | 64 | 64 | 39 |

**Evidenz der 733 Repair-Beispiele:**

| Evidenzstufe | Beispiele |
| --- | ---: |
| Ausgeführter Fix, Patch ist die ganze Änderung | 137 |
| Ausgeführter Fix, Patch ist nur ein Teil davon | 74 |
| Prüfung offen | 2 |
| Statischer Mechanismus in der Funktion | 489 |
| Geprüft verwundbare Funktion (vulndb) | 31 |

**Rechte:** Für 407 Familien ist die Lizenzdatei an jedem Fix-Commit und seinem ersten Vorgänger gebunden. Ausgeschlossen bleiben 2 Familien mit unbestätigter Revision und 1 Familie mit abgekürztem Hash.

## 3a. Qualität gegenüber E2: was belegt ist und was nicht

- **Belegt:** Jede Familie hat mindestens Mechanismus-Evidenz, geprüfte Symbol-Bestätigung oder Ausführungs-Evidenz. E2 hatte als Kriterium nur „das Advisory nennt den Fix-Commit“.
- **Belegt:** Aussortiert sind:
  - Label-Konflikte, Duplikate und Ausführungs-Widersprüche. In Beta-2, das überwiegend auf denselben Garden-v6-Fixes wie E2 aufbaut, betraf das zum Beispiel 300 Records mit widersprechender Ausführung;
  - Pillar-CWEs;
  - Leakage durch Fix-Kommentare.
- **Belegt:** Jeder Patch trifft die Finding-Zeilen, erzeugt keinen Syntaxfehler und überschneidet sich mit keinem Q-Evaluationsfall.
- **Nicht belegt:** dass das Modell dadurch besser wird. Das misst erst die Q-Stufe. Bisherige V8.x-Läufe lagen unter E2.

## 4. Warum nicht mehr unabhängige Schwachstellen

Mehr unabhängige Familien mit echter Zusatzevidenz brauchen Dinge, die es hier nicht gibt:
- Ausführungs-Re-Runs auf einem Build-Host mit Docker;
- deine Entscheidung zu SVEN (X1);
- den Aufbau der 144 vulndb-Kandidaten mit symbolgeführter Lokalisierung.

Jeder dieser Wege ist echte Arbeit mit offenem Ertrag. Keiner davon wäre in dieser Sitzung belastbar abzuschließen gewesen.

## 5. Prüfungen

| Prüfung | Ergebnis |
| --- | --- |
| Baseline / r2 `verify` | byte-genau, unverändert |
| r3 und Detection+Repair-Export `verify` | byte-genau |
| Readiness | 2.678 / 171 Beispiele, 0 verworfen; Binding `3580b0631673d4ebb38168aa3ff376675c9c39068803acc881ca14c5eece1a0e` |
| Betroffene Testsuiten | 64 bestanden, inklusive neuem r3-Regressionstest |
| Gesamte Suite (lokal) | 2.701 bestanden, 31 übersprungen; 1 fehlgeschlagen: der vorbestehende V7-Test, in CI grün |
| CPU-Preflight auf `fb1b8b7` | `blocked` nur wegen fehlender Owner-Freigaben. Daten, Governance, Git, Tokenizer, Readiness und Budget ok; Paketreferenz-Warnung (erst auf dem GPU-Host) |
| GPU-Preflight | offen: auf diesem Host gibt es keine GPU |
| CI auf `fb1b8b7` | `test` und `inference-cpu` grün |

## 6. Befehle auf dem AWS-Host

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
SENTINEL_SFT_TRAIN_APPROVED=1 GARDEN_V82_REPAIR_TRAIN_APPROVED=1 SENTINEL_SFT_DATA_BINDING=3580b0631673d4ebb38168aa3ff376675c9c39068803acc881ca14c5eece1a0e HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv/bin/python -m sentinel.sft train configs/sft/ornith15_9b_v82_detection_repair_s1234.yaml
```

Lauf verifizieren:

```bash
.venv/bin/python -m sentinel.sft verify configs/sft/ornith15_9b_v82_detection_repair_s1234.yaml
```

Q-Evaluation:

```bash
SENTINEL_SFT_EVAL_APPROVED=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv/bin/python -m sentinel.eval.q eval --stage sft-ornith-v82-detection-repair
```
