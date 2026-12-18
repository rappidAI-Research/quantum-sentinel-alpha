# Quantum Sentinel Alpha — Ergebnisbericht v2.0: Rückkehr zu einer konventionellen Trainingspipeline

Stand: 14.12.2026. Ausgangsstand `285f451`. Technische Details: [SFT_PIPELINE.md](SFT_PIPELINE.md).

**Kurzfassung.**
- Es gibt jetzt eine schlanke, getestete SFT-Pipeline (`sentinel.sft`) und einen ausführbaren Kandidaten: Ornith-1.5-9B, QLoRA, Beta-2 nach Quarantäne.
- Seine CPU-Bereitschaft ist auf den echten Daten und mit dem echten Tokenizer belegt.
- Es wurde **nichts auf der GPU gestartet und kein Modell trainiert**. Eine Verbesserung gegenüber E2 ist daher **nicht** belegt.

## 1. Was umgesetzt ist

| Lieferung | Stand |
| --- | --- |
| Vereinfachte Architektur | `sentinel/sft`: getrennte Komponenten für Konfiguration, Daten und Integrität, Modell, Training, Checkpoints, Budget, Evaluation, Bericht und Freigaben. Der historische Code bleibt unverändert; zwei generische Funktionen wurden verhaltensgleich herausgelöst. |
| Allgemeiner Trainings-Workflow | Auf CPU mit einem Mini-Modell und einer harmlosen synthetischen Klassifikationsaufgabe verifiziert (§ 2). |
| Reproduzierbare Konfiguration und Abhängigkeiten | Eine YAML-Datei pro Lauf, strikt validiert und per SHA-256 gebunden. `constraints/train-cpu.txt` pinnt den CPU-Stack in der CI. Der GPU-Host bleibt über seine eingefrorene Laufzeitreferenz gebunden. |
| Checkpoints und Evaluation | Prüfsummen, Bindung, bitgenaues Resume, Übergabe an den bestehenden vergleichbaren Evaluator (Q-Stufe `sft-ornith`). |
| Tests und CI | 31 Tests ohne torch (Haupt-Job), 8 End-to-End-Tests mit torch (Job `inference-cpu`), dazu die erweiterte Q-Stufen-Prüfung. Gesamtsuite lokal: 2.513 bestanden, 0 fehlgeschlagen. Ein unabhängiges Code-Review fand 8 Mängel; alle sind behoben und getestet (§ 2). |

## 2. Was die Tests zeigen (Mini-Modell, harmlose Farbaufgabe, CPU)

- **Lernen:** Der Verlust sinkt. Auf ungesehenen Gruppen steigt die Genauigkeit von 0,33 auf 0,92 (Test-Schwelle ≥ 0,75), die ROC-AUC auf 1,0 (Schwelle ≥ 0,8).
- **Reproduzierbarkeit:** Zwei Läufe ergeben identische Verluste und byte-identische Adapter.
- **Absturz und Resume:** Ein Absturz bei Schritt 10, fortgesetzt ab Checkpoint 8, ergibt einen byte-identischen End-Adapter.
- **Abgelehnt werden:** ein Resume mit geänderter Konfiguration, ein beschädigter Checkpoint, ein überschrittenes Budget, ein nicht-endlicher Verlust (ohne Checkpoint dieses Zustands) und eine vom Readiness-Record abweichende Tokenisierung.
- **Kompatibilität:** Der End-Adapter wird von den bestehenden Evaluations-Backends akzeptiert, und die Checkpoint-Evaluation reproduziert die laufinterne.
- **Behobene Review-Befunde:**
  - Ein abgewiesener Versuch überschreibt `run.json` nicht mehr.
  - Ein Budget lässt sich ausdrücklich und protokolliert erweitern; danach läuft der gestoppte Lauf zu Ende.
  - Ob Daten Garden-Daten sind, wird am Inhalt erkannt, nicht am Dateinamen; Kopien oder Teilmengen umgehen die Beta-2-Freigaben nicht.
  - Geschützte Pfade werden aufgelöst geprüft.
  - Ausschlussdateien müssen an die Trainingsdatei gebunden sein.
  - Vor jeder Evaluation wird das Budget geprüft.

## 3. Datenqualität (Beta-2, Detektion nach Quarantäne v1; nichts umgelabelt)

- **Unabhängig bestätigt (lokal, privater Export):** 4.098 Trainings- und 308 Validierungszeilen, 0 widersprüchliche Eingaben. Der Digest der verbleibenden Zeilen `36dff86a…` ist identisch mit dem Quarantäne-Audit.
- **Leakage:**
  - 0 Prompts in beiden Splits;
  - 0 Familien in beiden Splits;
  - **0 Repositories** gemeinsam mit den v6-Kohorten, auf denen E2s Referenzwerte gemessen wurden.
- **Neu gefunden:** 10 Paare identischer Enthaltungs-Prompts aus je zwei verschiedenen Familien (20 Zeilen, 0,5 %). Das Label ist konsistent. Sie sind berichtet, nicht entfernt.
- **Grenzen der Labels:**
  - Labels stammen aus der Fix-Historie, nicht aus unabhängiger Annotation;
  - nur 12 % sind ausführungsverifiziert (Tier A), 51 % Tier C;
  - minimale Ziele enthalten keine Erklärung;
  - drei Konflikte der semantischen Aufgabe liegen außerhalb des Quarantäne-Umfangs; der Kandidat nutzt diese Aufgabe nicht.

## 4. Unterstützter Kandidatenumfang

| Aufgabe | Bewertung |
| --- | --- |
| Klassifikation eines Code-Ausschnitts: finding / no_finding / abstain, mit CWE und Zeilenbereich | **Unterstützt.** Freigegebene Daten (621 Repositories mit Lizenznachweis), Training vorbereitet. Gemessen wird nur vergleichbar mit E2 (§ 5). |
| Bewertung bereits gemeldeter Befunde (Befund bestätigen oder widerlegen) | **Teilweise.** Ableitbar aus den verwundbar/korrigiert-Zwillingen, braucht aber einen neuen Prompt-Vertrag und eine eigene Evaluation. Nicht umgesetzt. |
| Erklärungen in freiem Text | **Nicht unterstützt.** Es gibt keine unabhängig verfassten Erklärungen; die vorhandenen Ziele sind minimal oder schablonenhaft. |
| Exploit-Erstellung, offensive Nutzung, autonome Schwachstellensuche | **Ausgeschlossen.** Nicht Teil der Daten oder der Pipeline. |

## 5. Vergleich mit E2 Step 200 (noch nicht gemessen)

- **Messverfahren:** Die Q-Stufe `sft-ornith` evaluiert E2 und den Kandidaten in derselben Laufzeitumgebung. Beide bekommen dieselben Prompts, dasselbe Decoding und denselben Parser, auf den v6-Kohorten, mit Kalibrierung nur auf Validierung je Arm. So entstanden E2s Werte (60,25 / 75,81 / 41,59 / 15,15 / 14,16 %).
- **Was ein Unterschied bedeuten würde:** E2 trainierte Detektion und Reparatur auf v6, der Kandidat nur Detektion auf Beta-2. Ein Unterschied ist ein **Gesamtunterschied**, kein reiner Dateneffekt.
- **Statistik:** Entwicklung umfasst nur 239 Fälle und wurde schon wiederholt genutzt. Ergebnisse dort sind explorativ; das Recall-Intervall beträgt etwa ±9 Punkte.

## 6. Offene Owner-Entscheidungen (Befehle in SFT_PIPELINE.md § 6)

1. **Datenbindung freigeben:** `SENTINEL_SFT_DATA_BINDING=cc8189b2…`. Das ist die Freigabe der neuen, quarantänebereinigten Bindung, die die Final-QA verlangt.
2. **GPU-Training:** `SENTINEL_SFT_TRAIN_APPROVED=1` und `GARDEN_V81_TRAIN_APPROVED=1`, etwa 2,2 GPU-h (≈ 4 USD), Budget-Deckel 3 h.
3. **Vergleichbare Evaluation:** `SENTINEL_SFT_EVAL_APPROVED=1`, bis 4 GPU-h.

**Ehrliche Einschätzung.** Die bisher evaluierten Endstände von E2, Q1 und v8 lagen in der Trennschärfe innerhalb des Rauschens (Validierung 0,713–0,722 Cross-pair-AUC). Dass der Kandidat E2 klar übertrifft, ist **nicht** zu erwarten. Der Lauf ist dennoch der kleinste Schritt, der eine echte, vergleichbare Messung liefert.
