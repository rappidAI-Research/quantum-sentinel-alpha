# Quantum Sentinel Alpha — Ergebnisbericht v1.7

Stand: 2026-12-11. Nachfolger von Ergebnisbericht v1.6, der unverändert bleibt.

**Geltungsbereich.** Diese Runde lief nur auf CPU. Kein Modell wurde trainiert oder evaluiert. Die historischen v8-Ergebnisse aus v1.6 gelten unverändert, mit den Korrekturen in § 1. `Garden-V8-Final-Results.json` lag weiterhin nicht vor.

## 1. Korrekturen an Schlussfolgerungen (docs/GARDEN_V81_RCA.md, Korrekturnotiz)

| Frühere Aussage | Korrigiert |
| --- | --- |
| Die semantischen Labels sind redundant, also tragen sie kein Lernsignal. | Redundanz der Labels heißt nicht, dass kein Lernsignal existiert. Andere Formulierung, Tokenpositionen und Begründungstext können trotzdem wirken. Belegt ist nur: kein nachgewiesener Nutzen. |
| Die CPU-Gradientenmessung am kleinen Modell beschreibt das 9B-Training. | Die Messung an einem Stellvertretermodell überträgt sich nicht auf 9B. Sie ist nur ein Plausibilitätshinweis. |
| Keine Near-Duplicates, also keine Kontamination. | Ohne Near-Duplicates kann es trotzdem semantische Überlappung geben, etwa gleiche Advisory oder gleiches Muster in anderem Code. Belegt ist nur: keine Textduplikate über der Schwelle. |
| Keine Signifikanz, also gleichwertig. | Fehlende Signifikanz heißt nicht Gleichwertigkeit. Die Intervalle schließen Unterschiede in der Größe des Erfolgskriteriums ein. |
| Holm über 48 Kontraste entscheidet über den Primärvergleich. | Holm bewertet nur die explorativen Kontraste. Der vorregistrierte Primärvergleich wird nach seiner eigenen Regel beurteilt. Die Cross-pair AUC von +0,051 [−0,012; 0,115] ist inconclusive. Der Recall bei 10 % FPR verfehlt mit +0,030 die geforderten +0,08. Das v8-Kriterium ist damit nicht erreicht. |

## 2. Beta-Datensatz (docs/GARDEN_V81_DATASET.md § 3b)

| Trainingssplit | v8 | v8.1 Beta |
| --- | ---: | ---: |
| Unabhängige Familien | 721 | **782** |
| Repositories | 536 | 539 |
| Detection-Records: finding / no_finding / abstain | 1.330 / 1.331 / 717 | 1.430 / 1.431 / 781 |
| Tier A / B / C | 106 / 249 / 366 | 106 / 274 / 402 |
| Go / Python / JavaScript / TypeScript (Familien) | 197 / 225 / 193 / 106 | 224 / 243 / 194 / 121 |
| Verschiedene Detection-Records pro Epoche (842 Schritte) | 3.378 | 3.642 |

### Stufenausbeute der 516 Advisories

| Stufe (Lauf mit Diversitätsgrenzen) | Anzahl |
| --- | ---: |
| entdeckt | 516 |
| nicht verarbeitet: Kandidatengrenze pro Repository | 373 |
| Quelle nicht verfügbar / Root-Commit / Fix nach Cutoff | 5 / 4 / 1 |
| keine Änderung auf Funktionsebene in der Familiensprache | 21 |
| lokalisiert und gebaut | 112 |
| Build: entscheidende Änderung außerhalb des sichtbaren Inputs / Ziel > 150 Zeilen / Zielregion nicht geändert | 22 / 4 / 3 |
| Rechte: Lizenzdatei weicht an der genutzten Revision ab | 10 |
| Near-Duplicate einer bestehenden Familie | 5 |
| Familiengrenze pro Repository | 7 |
| **akzeptiert** | **61** (Tier B 25, Tier C 36) |

Der erste Lauf ohne Grenzen ergab 142 Familien, davon 94 aus einem einzigen Repository. Er bleibt als Messung erhalten (`data/garden/v81/intake/run1_uncapped/`).

### Qualität und Reproduzierbarkeit

- **Qualität:**
  - 0 Widerspruchs-Quarantänen und 0 neu verankerte Evidenzsätze;
  - die Oberflächen-Shortcut-AUC verändert sich höchstens um 0,002, nichts ist markiert.
- **Reproduzierbarkeit:**
  - byte-gleich in drei Prozessen mit verschiedenen Hash-Seeds;
  - byte-gleich nach einem Replay aus der aufgezeichneten Kandidatenliste;
  - byte-gleich nach erneutem Abruf von 12 Kandidaten aus 12 Repositories direkt von GitHub.

**Bewertung.** Der Beta-Datensatz ist sauber, aber nur mäßig größer als v8, mit kaum neuer Repository-Vielfalt und abstrakten CWE-Labels: 13 der 61 neuen Familien tragen CWE-284. Als alleinige Grundlage für D1 ist er zu schwach.

## 3. Hard Negatives

- **Mining:** 15 Kandidaten aus etwa 160.000 gescannten Funktionen.
- **Verifikation v2** (AST, Kontrollfluss, Rebinding, Governance, mehrdeutige Fälle verworfen): **10 verifiziert**, 5 Pfad- und 5 Markup-Fälle.
- **Verworfen:**
  - 2 wegen Neuzuweisung des geschützten Werts vor der Senke;
  - 1 ohne regelnde Schutzmaßnahme;
  - 1 Containment ohne Normalisierung (konservativ);
  - 1 nicht verifizierbarer Go-Fall.
- **Verwendung:** Die verifizierten Negative gelten nur für ihre jeweilige Eigenschaft. Sie bleiben aus dem globalen Detection-SFT draußen, weil ihr Label sonst „sicher“ für die ganze Funktion behaupten würde.
- **Shortcut-Cue entfernt:** Das Ausblenden von Kommentaren nur bei Negativen erzeugte ein asymmetrisches Merkmal und wurde gestrichen.
- **Engpass ungelöst:** Statisches Mining skaliert nicht. Skalierbar sind nur korrigierte Zwillinge neu verifizierter Familien.

## 4. Foundation-Kompatibilität (CPU)

Ornith-1.5-9B und Qwen3.5-9B sind auf allen CPU-prüfbaren Eigenschaften identisch:
- Architektur: 32 Schichten, 24 linear, 8 mit voller Attention;
- 775 Tensorformen;
- Tokenizer, EOT-ID 248046;
- Entscheidungs-IDs: finding 64919, no_finding 2083, abstain 365;
- 200 LoRA-Ziele;
- gerenderte Prompts in drei Thinking-Modi und das Trainingsgespräch, byte-identisch.

Unterschiede:
- die Chat-Template-Datei, nur im ungenutzten Mehrturn-Reasoning-Zweig;
- 48 F32-Tensoren bei Qwen gegenüber BF16 bei Ornith. Das prüft der GPU-Smoke-Test.

## 5. Evaluation und Statistik

- **Scoring-Vertrag** (`sentinel.eval.v81_metrics`):
  - ein Zwei-Wege-Score;
  - Cross-pair AUC ohne Paare innerhalb einer Familie und ohne Bootstrap-Kopien;
  - Recall bei empirischer FPR getrennt von Recall bei eingefrorener Kalibrierungsschwelle.
  - 249 Tests gegen Brute-Force-Implementierungen.
- **Neu: Repository-Cluster-Bootstrap.** Er zieht ganze Repositories statt einzelner Familien.
  - Anlass: Die öffentliche Kalibrierungsliste von C1 stammt zu 44 % aus `mattermost/mattermost` (38 von 87 Advisories, 27 Repositories).
  - Bei einer Korrelation von 0,1 innerhalb eines Repositories entspricht C1 nur etwa 30 unabhängigen Advisories statt 87.
  - Der Vorschlag A2 in der Preregistrierung ist nicht in Kraft.
- **Versiegelung:**
  - fail-closed gegen Lock-Datei;
  - Entsiegelung nur mit Freigabe, nach abgeschlossenem Training aller Arme des eingefrorenen Studienplans, und nur einmal pro Kohortenversion.

## 6. Training (vorbereitet, nicht ausgeführt)

Committete CPU-Pläne (`data/garden/v81/plans/`), jeweils 842 Schritte, 6.736 Beispiele und 0 Überlängen:

| Arm | Tokens | Überwachte Tokens | geschätzte GPU-h | geschätzte USD |
| --- | ---: | ---: | ---: | ---: |
| d1_qwen_v8_control_s2 | 8.979.135 | 193.885 | 3,43 | 6,37 |
| d1_qwen_v81_control_s1234 | 9.070.309 | 193.732 | 3,46 | 6,44 |
| d1_qwen_v81_control_s2 | 9.130.927 | 194.224 | 3,48 | 6,48 |
| d2_ornith_v81_control_s1234 | 9.070.309 | 193.732 | 3,46 | 6,44 |
| d3_qwen_v81_grounded_s1234 | 9.199.322 | 322.745 | 3,51 | 6,53 |

Die Schätzungen beruhen auf der Q1-Laufzeit (45 s pro Schritt bei 4.096 Tokens) und 1,861 USD/h. Sie sind keine Messung.

## 7. Bewertung

Diese Runde hat keine Modellverbesserung nachgewiesen, weil nichts trainiert wurde. Sie hat Folgendes geliefert:
- einen sauberen, reproduzierbaren und rechtlich gebundenen Beta-Datensatz;
- gemessene Ausbeuten statt Annahmen;
- eine strengere Evaluationsbasis;
- eine Trainingsinfrastruktur, die nur auf geprüften Daten startet.

Das wichtigste neue Risiko ist die Repository-Konzentration der Kohorte C1. Sie würde ohne Gegenmaßnahme die Unsicherheit eines D1-Ergebnisses unterschätzen.

## Nachtrag 2026-12-11 (später): Beta-2 (docs/GARDEN_V81_DATASET.md § 3c)

| Trainingssplit | v8 | Beta-1 | Beta-2 |
| --- | ---: | ---: | ---: |
| Unabhängige Familien | 721 | 782 | **887** |
| Repositories | 536 | 539 | **621** |
| Detection-Records: finding / no_finding / abstain | 1.330 / 1.331 / 717 | 1.430 / 1.431 / 781 | 1.603 / 1.604 / 897 |
| Tier A / B / C | 106 / 249 / 366 | 106 / 274 / 402 | 106 / 329 / 452 |
| Go / Python / JavaScript / TypeScript | 197 / 225 / 193 / 106 | 224 / 243 / 194 / 121 | 273 / 279 / 207 / 128 |

**Zweite Welle (748 Advisories):**

| Stufe | Anzahl |
| --- | ---: |
| vom Owner ausgeschlossen, nie abgerufen | 515 |
| Quelle nicht auflösbar (abgekürzte Commit-SHA in OSV) | 16 |
| Root-Commit ohne Parent | 3 |
| keine Änderung auf Funktionsebene in der Familiensprache | 53 |
| Build: entscheidende Änderung außerhalb des sichtbaren Inputs / Ziel > 150 Zeilen / Zielregion nicht geändert | 42 / 3 / 3 |
| Lizenzdatei an der genutzten Revision abweichend | 4 |
| Near-Duplicate einer bestehenden Familie | 4 |
| **akzeptiert** | **105** aus 82 Repositories |

**Qualität:**
- keine Shortcut-Markierung; die Oberflächen-AUC verändert sich höchstens um 0,005;
- 0 Qualitätsdefekte, 6 neu verankerte Evidenzsätze.

**CWE-Labels** bleiben oft abstrakt: CWE-284 bei 27 der 166 neuen Familien.

**Reproduzierbarkeit:**
- Beta-2 (`d6ac478a…`) reproduziert byte-genau in einem frischen Prozess.
- Beta-1 (`f8ff6880…`) reproduziert weiterhin byte-genau aus dem Archiv.
