# Quantum Sentinel Alpha — Ergebnisbericht v2.2: Multi-Task-SFT, Engineering und Trainingsbereitschaft

Stand: 14.12.2026. Ausgangsstand `e483bde`. Technische Details: [SFT_PIPELINE.md](SFT_PIPELINE.md) §§ 11–12.

**Urteil.**
- **Das Engineering für einen Multi-Task-Kandidaten (Detektion + Semantik) ist abgeschlossen und auf CPU verifiziert.** Datenverträge, Quarantäne, Governance, Readiness, Training, Resume, Budget und die Prüfwerkzeuge sind getestet.
- **Ausführungsbereit ist der Kandidat erst nach den Entscheidungen des Owners** (§ 6). Er ist nicht GPU-qualifiziert; es wurde kein GPU-Job gestartet.
- **Über die Modellqualität sagt dieser Bericht nichts.** Ob die semantischen Records die Detektion verbessern, ist offen.

## 1. Ausgangslage: Ergebnis des Detection-Laufs (vom Owner berichtet)

Der Lauf und seine Artefakte liegen nicht im Repository. Die Zahlen sind deshalb hier **nicht nachgeprüft**.

| Metrik | E2 Step 200 | V8.1 Step 514 (SFT Detektion) |
| --- | --- | --- |
| Accuracy | 60,25 % | 53,14 % |
| Precision | 75,81 % | 71,11 % |
| Recall | 41,59 % | 28,32 % |
| FPR | 15,15 % | 13,13 % |
| Strict Recall | 14,16 % | 10,62 % |
| ROC-AUC | 0,7290 | 0,7186 |

- **Forschungsziel verfehlt.** Der Detection-SFT-Kandidat liegt bei Accuracy, Recall, Strict Recall und ROC-AUC unter E2. Nur die FPR ist niedriger, bei deutlich weniger Treffern.
- **Differenzen nur explorativ lesbar.** Bei 239 Entwicklungsfällen (113 positiv) ist das 95-%-Intervall eines Recalls um 0,4 etwa ±9 Punkte breit. Der ROC-AUC-Unterschied von 0,01 ist auf dieser Größe nicht interpretierbar.
- **Alle früheren Ergebnisse und Artefakte bleiben unverändert.** `verify` meldet einen mit älterem Renderer erzeugten `report.md` nur als Warnung und überschreibt nichts.

## 2. Umgesetzte Änderungen

| Bereich | Änderung |
| --- | --- |
| Konfiguration | `task: [detection, semantic]` mit genau einer Antwortquelle pro Task. Kanonische Task-Reihenfolge. Semantik allein ist verboten. Single-Task-Bindungen bleiben bytegleich (Regressionsanker). |
| Datenverträge | Semantik: genau die 10 Schlüssel des Garden-v8-Analyseobjekts; `cwe` genau bei `finding`. Twin-Regel: zu jedem `X:semantic` gehört der behaltene Detektions-Record `X`, im selben Split, in derselben Familie, mit gleicher Entscheidung und gleicher CWE. Ausschlüsse ohne Twin werden abgelehnt. Fehler werden mit Datei und Zeile gemeldet. |
| Quarantäne | Vorschlag `quarantine_v1_multitask.json` (`0db97354…`): v1 plus die 6 semantischen Geschwister. Read-only-Audit `sentinel.garden.v81.quarantine_multitask`. |
| Governance | Beta-2 trainiert nur `detection` oder `[detection, semantic]`, jeweils mit der eigenen gepinnten Ausschlussdatei und den auditierten Identitäten pro Task. |
| Training | Jedes Beispiel zählt gleich. Das Entscheidungs-Token-Gewicht gilt nur für Detektion. Ein überlanges Detektionsbeispiel nimmt seinen Zwilling mit. Readiness enthält die Zusammensetzung pro Task. |
| Evaluation | Entscheidungsmetriken nur auf Detektion. `validation_loss` bleibt der Detektionsverlust; neu ist `validation_loss_by_task`. Neue Q-Stufe `sft-ornith-multitask`: E2, Detection-SFT und Multi-Task-SFT in einer Laufzeit. |
| Budget | `budget-extend` nimmt jetzt `--add-hours H` (zusätzliches Kontingent) **oder** `--new-total-hours T` (neues Gesamtlimit). Das bisherige `--hours` wird als mehrdeutig abgelehnt. Jede Erweiterung speichert altes Limit, Zuwachs und neues Limit. Die CLI zeigt Limit, Verbrauch und Rest. |
| Betrieb | `preflight` prüft alle Vorbedingungen von `train` und nennt zu jedem Fehler die Abhilfe. Exit-Code 0 bedeutet bereit, 4 bedeutet „nur Owner-Entscheidungen fehlen“, 1 bedeutet Fehler. `--cpu` prüft ohne GPU-Host. `verify` prüft einen fertigen Lauf: Checkpoints, finaler Adapter als reines LoRA, Evaluation, Report und Ledger. Abbrüche von `train` geben eine klare Meldung statt eines Tracebacks; Readiness- und Paketabweichungen sagen, was zu tun ist. |

## 3. Datenqualifikation (privater Beta-2-Export, lokal; Datei-Hashes = Manifest)

**Fakten:**

| Prüfung | Ergebnis |
| --- | --- |
| Train / Validierung | 8.196 (je Task 4.098) / 616 (je 308) |
| Labels je Task, Train | 1.600 finding / 1.602 no_finding / 896 abstain |
| Twin-Paare | 4.406 gepaart; 0 Detektions-Records ohne Twin |
| Entscheidung und CWE der Semantik gegen den Twin | für jedes behaltene Paar gleich |
| Widersprüche nach Quarantäne-Erweiterung | 0 (12 Zeilen ausgeschlossen) |
| Prompts oder Familien in beiden Splits | 0 / 0 |
| Exakte Wiederholungen im Train | 20: die bekannten 10 Abstain-Paare, in beiden Tasks |
| Überlang (4.096 Tokens) | 0; längstes Beispiel 3.825 Tokens |
| Unabhängigkeit der Validierung | Familien und Repositories disjunkt; die Garden-v6-Kohorten der Q-Stufe teilen 0 Repositories mit dem Training |
| Geschützte Holdout- oder Bestätigungsdaten | nicht verwendet, nicht gelesen |

**Ungelöst bzw. offen gelegt:**
- **Herkunft der Semantik-Records.** Die Garden-v8-Pipeline hat sie erzeugt; niemand hat sie geschrieben oder geprüft. Ihr eigenes `uncertainty`-Feld nennt die Katalogtreffer heuristisch. Sie bringen keine neue Label-Information, sondern Erklärungstext, dessen Richtigkeit nicht unabhängig geprüft ist.
- **Rechte (Annahme).** Jeder Semantik-Record teilt Familie, Advisory und Repository mit seinem Twin und ist eine Zeile derselben gepinnten Dateien. Dass die Rechteprüfung des Exports den Analysetext mit abdeckt, ist eine Annahme; separat nachgeprüft wurde das nicht.
- **Zwei Konstanten aus dem Vorgänger.** Die 10 doppelten Abstain-Paare sind berichtet und behalten. Der C2-Kalibrierkohorte fehlt weiterhin die Unabhängigkeit; die Q-Stufe nutzt sie nicht.
- Es wurde nichts umgelabelt.

## 4. Multi-Task-Kandidat

`configs/sft/ornith15_9b_beta2_multitask_s1234.yaml` (Config-SHA `66160df5…`):
- E2-Rezept wie der Detection-Kandidat: Ornith-1.5-9B @ `489cb97`, QLoRA NF4, LoRA r16/α32 auf 200 Modulen, LR 1e-4, 2 Epochen, 16 Beispiele pro Schritt, Entscheidungs-Token-Gewicht 10;
- Readiness: `data/sft/qsa-sft-ornith15-9b-beta2-multitask-s1234.json`;
- Datenbindung `42f239e0c0808d7b1337ad5d1a3d50cf6dbe542bbc7331cb3dcb9543f05160e4`;
- 1.026 Schritte;
- Schätzung etwa 4,4 GPU-h (etwa 8,1 USD) ohne Evaluation; Budgetgrenze 6 h.

**Vergleichbarkeit.** Jedes Detektionsbeispiel wird so oft gesehen wie im Detection-Lauf. Die Vereinigung verdoppelt aber die Optimizer-Schritte und streckt den Cosine-Plan. Der Vergleich misst also „semantische Records hinzufügen“ als Ganzes, nicht den Task-Effekt allein.

## 5. CPU-Verifikation und Regression

- **SFT-Tests:** 106, alle grün mit Torch (inference-cpu-Job); 81 laufen auch ohne Torch (Haupt-Job).
  - Neu: `test_sft_multitask.py` (22) und `test_sft_checks.py` (13).
  - Erweitert: `test_sft_core.py` (Budget-Schnittstelle, Multi-Task-Governance).
- **Q-Tests:** 7 grün, 2 übersprungen.
- **Gesamtsuite lokal** (Stand nach den Review-Korrekturen): 2.599 bestanden, 31 übersprungen, 1 fehlgeschlagen. Ein danach ergänzter `preflight`-Test (beschädigtes `run.json`) lief mit den SFT-Suites grün.
  - Der Fehlschlag `test_garden_v7_review_audit::test_historical_review_package_stays_exactly_reproducible` tritt **auch auf einem sauberen Checkout von `e483bde`** auf, in dieser lokalen Umgebung (Python 3.13). Er berührt keinen geänderten Code. In der CI (Python 3.12) war er grün.
- **Regressionsanker:**
  - Bindung und Readiness des Detection-Kandidaten sind unverändert: `plan` reproduziert den committeten Record bytegleich.
  - Die synthetischen Bindungsanker sind unverändert.
  - Python-3.11-Kompilierung ist ok.
- **Echte Daten:**
  - `check-data` und der Multi-Task-Audit liefern dieselben Identitäten pro Task.
  - `preflight --cpu` auf beiden Kandidaten zeigt Daten, Governance, Tokenizer, Readiness, Ausgabeverzeichnis und Budget als ok. Die Freigaben stehen korrekt auf „blocked“, nicht auf gesetzt.
- **Unabhängige Review** (code-review, high): 8 Befunde, alle behoben und mit Regressionstest. Die wichtigsten:
  - `preflight` konnte „bereit“ melden, wo `train` ablehnt.
  - Ein als überlang verworfenes Detektionsbeispiel konnte seinen Semantik-Zwilling allein im Training lassen.
  - Ein Befund (nicht-String-`record_id`) erwies sich bei Prüfung als bereits abgefangen; ein Test sichert das jetzt ab.

## 6. Owner-Entscheidungen (Blocker)

1. **Quarantäne-Erweiterung freigeben**, durch Abzeichnen der Datenbindung: `SENTINEL_SFT_DATA_BINDING=42f239e0c0808d7b1337ad5d1a3d50cf6dbe542bbc7331cb3dcb9543f05160e4`. Keine Datei erteilt diese Freigabe; `training_approved` bleibt `false`.
2. **GPU-Training freigeben** mit `GARDEN_V81_TRAIN_APPROVED=1` und `SENTINEL_SFT_TRAIN_APPROVED=1`.
3. **Vergleichende Evaluation gesondert freigeben** mit `SENTINEL_SFT_EVAL_APPROVED=1`. Voraussetzung: Der Ausgabeordner des Detection-Laufs liegt auf dem Host und besteht `verify`.

## 7. Bereitschaft vs. GPU-Qualifikation

| Verifiziert (CPU) | Offen (nur auf dem GPU-Host prüfbar) |
| --- | --- |
| Datenverträge, Twin-Regel, Quarantäne, Governance, Readiness-Reproduktion, Budgetlogik, Checkpoint- und Resume-Integrität (bitgenau auf CPU), Fehlerpfade, Prüfwerkzeuge | GPU-Speicher bei Antworten bis 3.825 Tokens; Durchsatz gegen die Schätzung; volle GPU-Platzierung und optimierte Kernel; Resume auf der GPU; Host-Teil von `preflight` (GPU, CUDA, bitsandbytes, Gewichte im Cache) |

Der erste freigegebene Multi-Task-Lauf ist zugleich seine GPU-Qualifikation und wird so berichtet.

## 8. Entscheidungen, Grenzen, Annahmen

- **Entscheidung: einheitliches Gewicht 1,0.** Die Export-Gewichte der Semantik (0,2 / 0,375 / 0,5) gehören zu den Garden-v8-Rezepten und werden nicht angewendet. Damit wiegt Semantik pro Beispiel so viel wie Detektion.
- **Entscheidung: Endpunkt ist der letzte Schritt.** Es gibt keine Checkpoint-Auswahl auf Entwicklungsdaten. Die In-Run-Evaluation dient nur der Beobachtung.
- **Späteres 8-Bit-Inferencing.** Der Adapter ist reines PEFT-LoRA ohne Zusatzköpfe; `verify` prüft das. Trainiert wurde gegen die NF4-Basis, daher muss die 8-Bit-Qualität gemessen werden. Sie wird nicht angenommen.
- **Annahmen:**
  - Die Messwerte in § 1 stammen vom Owner.
  - Die Rechte des Analysetexts sind durch den Export abgedeckt.
  - Die Durchsatzschätzung überträgt die 45 s/Schritt der Referenz linear auf die mittlere Länge.
- **Grenzen:**
  - Die Entwicklungskohorte ist wiederverwendet; jede Differenz ist explorativ.
  - Eine Verbesserung gegenüber E2 ist durch nichts in diesem Bericht belegt. Nach dem Detection-Ergebnis ist sie auch nicht zu erwarten, nur weil Semantik hinzukommt.

## 9. Kurz-Runbook

Vollständig in [SFT_PIPELINE.md § 12](SFT_PIPELINE.md).
1. `preflight CONFIG --cpu`, dann auf dem GPU-Host `preflight CONFIG`.
2. Nach den Freigaben `train CONFIG`; nach einer Unterbrechung `train CONFIG --resume`.
3. Bei SIGKILL: `budget-recover`. Bei Budgetende: `budget-extend --add-hours H` oder `--new-total-hours T`, jeweils mit `--note`.
4. Danach `verify CONFIG`, mit gesonderter Freigabe dann `sentinel.eval.q eval --stage sft-ornith-multitask`.
