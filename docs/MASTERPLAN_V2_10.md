# Quantum Sentinel Alpha — Gesamtmasterplan v2.10

Stand: 2026-12-11. Nachfolger von Masterplan v2.9, der unverändert bleibt.

## Änderungen gegenüber v2.9

- **§ 2:** Messergebnisse dieser Runde (Beta-Datensatz, Ausbeuten, Kosten).
- **§ 3:** Neue Reihenfolge. D1 wartet auf die C1/C2-Kohorten und auf die Entscheidung zur zweiten Welle.
- **§ 4:** Stufentabelle mit gemessenen Kosten.
- **§ 5:** Neu sind der Änderungsvorschlag A2 (Repository-Konzentration der Kohorten) und der Schutz eingefrorener Artefakte.
- **§ 6:** Die Erwartung wird von Annahmen auf Messwerte umgestellt.

## 1. Mission (unverändert)

Eine erhebliche, messbare und generalisierbare Verbesserung von Quantum Sentinel Alpha als Security-Sprachmodell für Python, JavaScript, TypeScript und Go. Infrastruktur oder kosmetische Metrikgewinne zählen nicht als Erfolg.

## 2. Was seit v2.9 gemessen ist

1. **Beta-Datensatz.** 782 statt 721 unabhängige Trainingsfamilien (+61, +8,5 %).
   - Repositories: 539 statt 536.
   - Keine neue Tier-A-Familie: Docker fehlt in der Arbeitsumgebung.
   - Eingefroren und byte-genau reproduzierbar, Manifest `f8ff6880…`.
2. **Ausbeute neuer Advisories, erstmals gemessen.**
   - 54 % der erreichbaren Kandidaten werden zu Familien (erster Lauf: 142 von 261).
   - Mit Diversitätsgrenzen sind es 43 % der verarbeiteten (61 von 143).
   - v2.9 hatte 30–60 % angenommen.
3. **Konzentration ist das Hauptproblem der neuen Daten.**
   - 413 der 516 Kandidaten der ersten Welle stammen aus einem Repository (`openclaw/openclaw`). Deshalb gibt es Grenzen: höchstens 40 verarbeitete Kandidaten und 12 Familien pro Repository.
   - Die öffentliche Kalibrierungsliste der Kohorte C1 stammt zu 44 % aus `mattermost/mattermost`.
4. **Training ist technisch vorbereitet.**
   - Fünf v8.1-Arme sind im Trainer lauffähig, jeder mit 842 Schritten (gematchte Rechenmenge).
   - CPU-Pläne sind committet: 3,43–3,51 geschätzte GPU-Stunden und 6,37–6,53 USD pro Arm.
5. **Ornith und Qwen sind auf allen CPU-prüfbaren Eigenschaften kompatibel.** Dazu zählen Architektur, Tensorformen, Tokenizer, Entscheidungs-Token, LoRA-Ziele und byte-identische Prompts.
   - Abweichend sind nur die Chat-Template-Datei (ein ungenutzter Zweig) und die Datentypen von 48 Tensoren (Qwen F32, Ornith BF16).
   - Die Datentypen prüft der GPU-Smoke-Test.
6. **Verifizierte Hard Negatives sind selten.** 10 von etwa 160.000 gescannten Funktionen. Sie sind eigenschaftsbezogen und bleiben aus dem globalen SFT draußen.

## 3. Strategische Konsequenz

Mit 8,5 % mehr Familien und praktisch ohne neue Repositories ist der Beta-Datensatz **kein guter Kandidat für D1**. Der erwartbare Effekt liegt weit unter der nachweisbaren Mindestdifferenz von etwa 0,03 Cross-pair AUC. Ein D1-Lauf jetzt würde mit hoher Wahrscheinlichkeit „inconclusive“ enden und die einmalig nutzbare Bestätigungskohorte verbrauchen.

Neue Reihenfolge:
1. **G1** (freigegeben): ESS-C/D-Diagnose auf AWS.
2. **Zweite Welle**, nach Owner-Bestätigung des Rechte-Prüfpakets: erwartet etwa 110–190 weitere Familien aus bis zu 179 neuen Repositories. Der eigentliche Hebel ist die Repository-Vielfalt.
3. **C1/C2-Builder** implementieren, Kohorten bauen und prüfen, ob mindestens 300 Bestätigungsfamilien entstehen (Vorbedingung von G2).
4. **Studienplan einfrieren** (`cohorts freeze-plan`) auf dem dann aktuellen Export.
5. **D1** (G2).

## 4. Stufen

| Stufe | Inhalt | Ressourcen | Freigabe |
| --- | --- | --- | --- |
| G0a, erledigt | Beta aus 516 Advisories: Intake, Qualifikation, Export, Reproduzierbarkeit | CPU | freigegeben 2026-12-11 |
| G0b | Zweite Welle (188 Repositories, 758 Advisories) | CPU, Netzwerk, ca. 20–40 GB transient | **Owner-Bestätigung per Prüfpaket offen** |
| G0c | C1/C2-Builder und Kohortenbau (705 Bestätigungs- und 301 Kalibrierungs-Advisories) | CPU | freigegeben (G0); Implementierung offen; Entscheidung zu A2 offen |
| G1 | ESS-C/D-Diagnose, 7 Arme | ≤ ca. 2 GPU-h, ≤ ca. 4 USD | freigegeben 2026-12-11 |
| GPU-Smoke-Test | 2 Schritte pro Foundation, Resume-Äquivalenz, 10 ESS-Items | ca. 0,5 GPU-h, ca. 1 USD | **separate Freigabe nötig**; Scratch-Modus im Trainer fehlt noch |
| G2 | D1: 3 Trainings + Evaluation von 4 Armen | 10,4 GPU-h Training (geschätzt) + ca. 2 h Evaluation, ca. 23 USD | freigegeben unter Vorbedingungen; **diese sind nicht erfüllt** |
| G3 | D2 Foundation (Ornith) | 3,5 GPU-h, ca. 6,5 USD pro Seed | nach D1 |
| G4 | D3 Objective / D4 Repair | ca. 3,5 GPU-h je Arm | nur bei Evidenz aus D1/D2 |

## 5. Verbindliche Regeln (ergänzt)

- Alle Regeln aus v2.9 gelten weiter: Holdout gesperrt, keine rückwirkenden Änderungen, keine GPU ohne Freigabe, PR #27 bleibt offen.
- **Eingefrorene Artefakte werden nicht überschrieben.**
  - `build` verweigert das Ersetzen eines abweichenden Manifests.
  - `build --materialize` schreibt nur bei byte-gleichem Ergebnis.
  - `build --alpha` kann den Beta-Export nicht mehr überschreiben.
- **Ein Host trainiert nur auf geprüften Daten.** Der Preflight vergleicht Readiness- und Encoding-Digests mit den committeten CPU-Plänen.
- **Änderungsvorschlag A2** (nicht in Kraft, Owner-Entscheidung vor dem Kohortenbau):
  - höchstens 12 Familien pro Repository und Kohorte;
  - Repository-Cluster-Bootstrap als primäres Intervall.

  Beides macht den Test strenger, nie leichter.
- **Rechte.** Die Owner-Entscheidung vom 2026-12-11 ist erfasst. Für die zweite Welle wird vor dem Lauf eine Bestätigung auf Basis des Prüfpakets eingeholt. Gründe:
  - 30 Repositories mit Copyleft-Lizenz (65 Advisories);
  - 7 mit nicht erkannter Lizenz;
  - 10, deren Lizenzdatei sich zwischen Fix-Commits ändert.

  Ohne diese Bestätigung erteilt das Projekt keine Rechte im Namen des Owners.

## 6. Realistische Erwartung (aktualisiert)

- **Trainingsdaten:**

  | Stand | Familien | Zuwachs gegenüber v8 |
  | --- | ---: | ---: |
  | Beta | 782 | +8,5 % |
  | mit zweiter Welle, geschätzt | ca. 890–970 | +23–35 % |

  - Grundlage der Schätzung: gemessene Ausbeute 35–55 %, Grenze 12 Familien pro Repository.
  - Ohne Copyleft- und nicht erkannte Lizenzen sind es eher 110–130 neue Familien.
  - Die geschätzten 1.500–2.500 Familien aus früheren Plänen sind mit öffentlichen OSV-Daten nicht erreichbar.
- **Bestätigungskohorte:** Bei gemessener Ausbeute ergeben sich etwa 300–380 Familien. Mit Vorschlag A2 werden es weniger, aber unabhängigere. Die nachweisbare Mindestdifferenz liegt bei etwa 0,033–0,037 Cross-pair AUC und wird mit Repository-Clustern größer.
- **Absolute Ziele** (Accuracy ≥ 70 %, Precision ≥ 85 %, FPR ≤ 12 % usw.): Sie bleiben Forschungsziele ohne Evidenz, dass ein einzelner nächster Schritt sie erreicht.

## Nachtrag 2026-12-11 (später): zweite Welle umgesetzt

- **Owner-Entscheidung:** Die zweite Welle ist bestätigt.
  - Freigegeben bleiben 163 Repositories mit 233 Advisories, darunter 28 mit Copyleft-Lizenz, ausdrücklich bestätigt.
  - Ausgeschlossen sind 16 Repositories mit 515 Advisories: 7 mit nicht erkannter Lizenz und 10, deren Lizenzdatei sich zwischen Fix-Commits ändert. Pillow fällt in beide Gruppen.
  - Protokoll: `docs/TRAINING_AUTHORIZATION.md`.
- **Ergebnis:** Beta-2 hat 887 Familien (+23 % gegenüber v8) aus 621 Repositories (+85).
  - Das liegt am unteren Rand der in § 6 erwarteten 890–970. Grund: Die beiden großen Repositories mit wechselnder Lizenzdatei (`tensorflow`, `airflow`) sind ausgeschlossen.
  - Beta-1 ist archiviert und bleibt verifizierbar.
- **Folge für § 3:** Schritt 2 der Reihenfolge ist erledigt. Offen bleiben:
  - der C1/C2-Builder und die Kohorten mit mindestens 300 Bestätigungsfamilien;
  - die Entscheidung zu A2;
  - das Einfrieren des Studienplans auf Beta-2;
  - danach D1.
- **D1-Kosten** mit Beta-2-Plänen: 3,43 + 3,51 + 3,52 = 10,5 geschätzte GPU-h Training, etwa 19,4 USD, plus Evaluation.
