# Quantum Sentinel Alpha — Ergebnisbericht v2.1: Abschließende Qualitäts- und Bereitschaftsprüfung

Stand: 14.12.2026. Ausgangsstand `fa6d5f4`. Technische Details: [SFT_PIPELINE.md](SFT_PIPELINE.md) §§ 9–10.

**Urteil.**
- **Die Infrastruktur ist auf CPU verifiziert und bereit für einen ersten, freigegebenen GPU-Lauf.**
- **Ausführungsbereit ist der Kandidat noch nicht.** Es fehlen die drei Owner-Freigaben (§ 5). Der erste echte Lauf ist zugleich die GPU-Qualifikation dieser Schleife (§ 4).
- Es wurde kein GPU-Job gestartet und kein Modell trainiert. Eine Verbesserung gegenüber E2 ist nicht belegt.

## 1. Gefundene Defekte und Korrekturen

Jeder Defekt wurde vor der Korrektur nachgewiesen. Jede Korrektur hat einen Regressionstest.

| # | Defekt | Schwere | Korrektur |
| --- | --- | --- | --- |
| 1 | Nicht-endlicher Gradient bei endlichem Verlust wurde angewendet: Lauf „completed“, NaN-Gewichte im End-Adapter, Evaluation sagte für alle Fälle dasselbe Label voraus | kritisch | Gradientennorm wird **vor** dem Optimizer-Schritt geprüft; Lauf „failed“, kein Checkpoint dieses Zustands |
| 2 | NaN-Scores wurden still zur Vorhersage des ersten Labels | hoch | Fehler statt Vorhersage; im Training scheitert der Lauf |
| 3 | Fehlschlag vor dem ersten Checkpoint blockierte das Verzeichnis (weder Neustart noch Resume möglich; Ausweg hätte den Readiness-Record ungültig gemacht) | hoch | Neustart erlaubt, wenn der Versuch nie über Schritt 0 kam; Historie und Budget bleiben erhalten |
| 4 | Echter GPU-Pfad ohne die Prüfungen des historischen Trainers (volle GPU-Platzierung, optimierte Kernel, Paketabweichung, sauberer Checkout); bei langsamer Fallback-Implementierung wäre das Budget verbraucht worden | hoch | Vorbedingungen vor Budget und Laden; Platzierungs- und Kernelprüfung nach dem Laden (nur fürs Training) |
| 5 | Readiness-Abweichung erst **nach** dem Laden des 9B-Modells erkannt | mittel | Prüfung vorher, mit dem digest-geprüften gepinnten Tokenizer |
| 6 | Doppelte YAML-Schlüssel stillschweigend akzeptiert (`learning_rate` doppelt → letzter Wert gewinnt) | mittel | Abgelehnt mit Zeilenangabe |
| 7 | Fehlerhafte Records ergaben rohe Fehler ohne Ort | mittel | Schemaprüfung mit Datei und Zeile; alle 8.824 echten Records bestehen |
| 8 | `evaluate` sagte nicht, ob ein Checkpoint das Ergebnis des Laufs ist | niedrig | `run_status` und `final_checkpoint` in der Ausgabe |
| 9 | „Bitgenaues Resume“ pauschal behauptet | Dokumentation | Präzisiert: exakt auf CPU, auf GPU numerisch nahe |

**Zweite unabhängige Review.** Sie fand sieben weitere Punkte, darunter drei wichtige; alle sind behoben und getestet:
- Die GPU-Pflicht galt versehentlich auch für die Evaluation.
- Ein leerer Tokenizer-Cache führte zu einem unklaren Fehler.
- Ein Neustart hätte die Historie eines fortgeschrittenen Versuchs überschreiben können, wenn dessen Checkpoints gelöscht waren.
- Vier kleinere Punkte: Hinweistext bei Abbruch, robuste `evaluate`-CLI, unhashbare YAML-Schlüssel, `system`-Nachricht nur an erster Stelle.

## 2. Datenintegrität (privater Beta-2-Export, lokal geprüft)

| Prüfung | Ergebnis |
| --- | --- |
| Datei- und Record-Hashes gegen das Manifest | identisch |
| Schema und Serialisierung (alle Records kanonisch) | keine Abweichung |
| Detektion nach Quarantäne | 4.098 Zeilen (Train), 308 (Validierung), 0 Widersprüche |
| Quarantänierte Zeilen im Training | 0 |
| Prompts oder Familien in beiden Splits | 0 / 0 |
| ESS und geschützte Kohorten im Training | 0 |
| Readiness-Record | offline exakt reproduziert |
| Datenbindung | `cc8189b2…`, unverändert |

**Keine neuen Datendefekte.** Bekannt bleiben:
- 10 Paare doppelter Enthaltungs-Prompts aus verschiedenen Familien;
- 3 Konflikte der semantischen Aufgabe außerhalb des Umfangs;
- Labels aus der Fix-Historie, nicht unabhängig annotiert.

**Klarstellung zur Validierung.** Die 68 Validierungsfamilien sind die eingefrorenen v8-Evaluationsfamilien. Sie dienen nur der Beobachtung; die Pipeline wählt keinen Checkpoint aus.

## 3. Foundation und Abhängigkeiten

- **Kandidat und E2:** gleiche Foundation (Ornith-1.5-9B @ `489cb97`), gleiches QLoRA/LoRA, gleiche Trainingseinstellungen. Ein Regressionstest sichert das.
- **Tokenizer:** Die Dateien stimmen mit den gepinnten Digests überein. Alle Beispiele passen in 4.096 Token, die Label-Token sind eindeutig.
- **CPU-Abhängigkeiten:** gepinnt (`constraints/train-cpu.txt`).
- **GPU-Host:** gebunden über seine eingefrorene Laufzeitreferenz. Abweichung führt jetzt zur Ablehnung.

## 4. CPU-Verifikation und offene GPU-Qualifikation

**Was die CPU-Tests belegen:**
- Mini-Modell, harmlose Aufgabe: das Modell lernt;
- Reproduzierbarkeit, bitgenaues Resume nach Absturz;
- Fehlerinjektion: NaN, Abbruch, Budget, beschädigte Checkpoints, Ladefehler, abweichende Tokenizer und Pakete, fehlende GPU-Kernel;
- Metriken gegen den kanonischen Scorer.

Gesamtsuite lokal: 2.546 bestanden, 0 fehlgeschlagen (31 übersprungen: Docker und Tokenizer-Assets lokal nicht verfügbar). Linux-CI für `2a8957a`: beide Jobs grün, im Job `inference-cpu` 65 SFT-Tests bestanden.

**Was erst der GPU-Lauf zeigen kann:**
- Speicher auf der L40S;
- Laufzeit;
- endliche Verluste über 514 Schritte;
- Speichern und Prüfen von Checkpoints auf dem Host;
- ein Resume auf der GPU.

Der erste Lauf ist deshalb gleichzeitig Qualifikation und wird so berichtet.

## 5. Freigaben (unverändert erforderlich)

1. Datenbindung: `SENTINEL_SFT_DATA_BINDING=cc8189b26c51bded918ad5cb20dbea81d0de0b0557bbafe5d9c305ea40534817`
2. GPU-Training: `SENTINEL_SFT_TRAIN_APPROVED=1` und `GARDEN_V81_TRAIN_APPROVED=1`. Etwa 2,2 GPU-h, Deckel 3 h.
3. Vergleichende Evaluation mit E2: `SENTINEL_SFT_EVAL_APPROVED=1`, bis 4 GPU-h.

Die Befehle stehen in SFT_PIPELINE.md § 6.

## 6. Verbleibende Risiken

- **Nicht qualifizierte Schleife:** Ihr Zusammenspiel auf der GPU ist ungeprüft. Die Bausteine sind dieselben wie in den historischen Läufen.
- **Vergleich mit E2:** Die Entwicklungskohorte ist klein (239 Fälle, Recall ±9 Punkte) und wiederverwendet. Ergebnisse sind explorativ.
- **Erwartung:** Ein klarer Vorsprung vor E2 ist nach den bisherigen Ergebnissen nicht zu erwarten. Der Lauf liefert eine ehrliche, vergleichbare Messung.
