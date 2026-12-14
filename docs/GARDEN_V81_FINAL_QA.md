# Garden V8.1 · Prüfung der Forschungsgrundlage

**Stand 13. Dezember 2026. Keine Trainingsfreigabe, kein Nachweis einer Verbesserung gegenüber E2.** Geprüfte Ausgangsrevision `c5728279d5e14d211baacef54153fa2cf0c06018`. [PR 27](https://github.com/rappidAI-Research/quantum-sentinel-alpha/pull/27) bleibt offen. Der zugehörige Commit und die beiden Linux-Prüfungen sind über den PR-Verlauf nachvollziehbar.

## Startentscheidung · 14. Dezember 2026

**Kein Trainingsstart.** Geprüfter Ausgangsstand `779ee9d96ddacbaf8e4196d8fdd10384ef0ffa3f`. Ein explorativer Vergleich mit E2 Schritt 200 ist vorgesehen. Die bestehende [Ornith-Konfiguration](../configs/train/qlora_ornith15_9b_garden_v81_d2_control_s1234.yaml) besteht die Konfigurationsprüfung für Ornith-1.5-9B, QLoRA und ausschließlich Detektion ohne Ranking. E2 nutzte zusätzlich Reparatur. Unterschiede lassen sich daher nicht allein dem Datensatz zuschreiben.

1. **Datenbeleg.** Das ursprüngliche Beta-2-Manifest, die Quarantäneregel und die Trennung der registrierten Trainings- und Validierungsrepositories sind bestätigt. Der übermittelte AWS-Befund bleibt gültig für seinen Prüfumfang. Die ergänzte Prüfung erkennt nun vor dem Ausschluss auch Mitglieder der drei Konfliktgruppen in der Validierung. Dieser Fehler ließ sich an synthetischen Daten zeigen. Der frühere Archivbericht meldete keine splitübergreifenden Konflikte. Für eine unabhängige Bestätigung fehlen lokal der private Export und die Ergebnisdigests. Den vollständigen Quarantänebeleg mit Ausschluss- und Restmengenhash am Archivhost prüfen.
2. **Planbindung vor Start.** Der [historische D2-Plan](../data/garden/v81/plans/d2_ornith_v81_control_s1234.json) weist 4.104 Detektionsrecords aus. Die Quarantäne berechnet die 4.098 nur zur Prüfung im Speicher. Der bisherige Loader bindet weiterhin den Originalexport. Die Sperre gilt deshalb auch für Resume. Ein gültiger Plan braucht eine überprüfte Bindung der tatsächlich verwendeten IDs an beide Manifeste und die Restmenge sowie passende Nachweise für Tokenisierung, Längenverluste, Wiederholungen und Checkpoints. Historische Pläne und die früheren GPU-, Resume- und Evaluationsnachweise bleiben unverändert. Sie belegen keine neue Datenbindung.
3. **Entscheidung vor Start.** D2 vergleicht laut Präregistrierung mit D1 und bleibt von D1-Auswertung und G3 abhängig. Der gewünschte Vergleich mit E2 braucht eine separat dokumentierte explorative Freigabe mit einem Kandidaten, festen Endpunkten, Vergleichsfällen, Metriken und Abbruchregeln. Vor dem Start müssen die bestehenden Integritäts-, Laufzeit-, Budget- und Owner-Prüfungen erfüllt sein. Eine Richtungsentscheidung ersetzt diese Freigaben nicht.
4. **Spätere Aussagen.** Fehlende Kalibrierungsdateien sind für einen separaten reinen Trainingslauf keine technische Eingabe. Vorab festlegen, welche Aussagen bei fehlender Kalibrierung zulässig sind. Für Ergebnisse an einem kalibrierten Betriebspunkt sind unabhängige Kalibrierung und vor der Auswertung eingefrorene Schwellen erforderlich. Eine Bestätigung unterliegt den eigenen Studien- und Power-Kriterien. Der geschützte Bestand bleibt geschlossen.

## Kalibrierung · Abschlussprüfung am 14. Dezember 2026

**Keine Freigabe für einen unabhängig kalibrierten Vergleich.** Geprüfter Ausgangsstand `a4e5ae7f824f941b1a08cb7c1fef9c8928591daa`. Laut erfolgreichem AWS-Audit des Owners verbleiben nach Quarantäne **4.098 Detektionszeilen und null widersprüchliche Detektionslabels**. Das gilt für identische Eingaben in der geprüften Ansicht. Der Originalexport bleibt eingefroren. Die privaten Zeilen und die beiden Ergebnisdigests lagen lokal zur unabhängigen Wiederholung nicht vor.

### Was sich belegen lässt

Der [Inventartest](../tests/test_v81_calibration_inventory.py) verknüpft das [Manifest](../data/garden/v81/cohorts/calibration_manifest.json) mit dem historischen Build, dem aufgezeichneten Quellenpool und beiden damaligen Freigabelisten. Die geprüften SHA-256-Werte stimmen überein. Von 301 Kalibrierungskandidaten wurden 22 Familien aus 12 freigegebenen Repositories angenommen. Die Lizenznachweise wurden auf Metadatenebene geprüft. Es gab keinen erneuten Quellabruf.

| Historische Gruppe | Familien | Repositories | Familien mit Repository in Beta-2-Training / Validierung |
|---|---:|---:|---:|
| C1 repo_disjoint | 2 | 2 | 0 / 2 |
| C2 temporal | 20 | 10 | 17 / 0 |

Acht der zehn C2-Repositories kommen im Training vor. C1 ist gegenüber dem Training getrennt, beide Repositories kommen in der Validierung vor. Unter den registrierten Familien-IDs, Advisory-IDs einschließlich vorhandener Aliase und Fix-Commits fand sich keine Überschneidung mit Training oder Validierung. Das belegt keine inhaltliche Duplikatfreiheit. Auch eine vollständige Wiederherstellung erfüllt daher keine strikte Repository-Trennung für einen neuen unabhängigen Vergleich.

### Wiederherstellung

1. **Archivkopie möglich, Verfügbarkeit ungeklärt.** Auf dem zuletzt geprüften AWS-Host fehlte das Verzeichnis `runs/garden_v81/cohorts/calibration/`. Auch lokal liegt keine Kopie vor. Nur autorisierte Archivbestände dieses Verzeichnisses prüfen. Das Manifest enthält Prüfsummen, aus denen sich die Originaldaten nicht rekonstruieren lassen.
2. **Identität vor Verwendung prüfen.** Manifest-SHA-256 `54416de1264d6123b72d32b94aaaa16166d58f155c094e1c2e475998ba754c87`. Die vorhandenen Leser in [garden_v8_eval.py](../sentinel/eval/garden_v8_eval.py) prüfen den Dateihash von `labels.jsonl` und die kanonischen Einzelhashes der Inputs. Für B werden `inputs/B_context.jsonl` mit 55 eindeutigen Fällen (22 positiv, 22 negativ, 11 Enthaltungen) und die Original-Labeldatei benötigt. Für das vollständige Archiv zusätzlich `inputs/A_isolated.jsonl` mit 35 Fällen prüfen. Alle 90 Label-IDs müssen eindeutig und den beiden Bedingungen exakt zugeordnet sein. Der bestehende Archivcheck prüft nur B. Vorhandene Scores unter `runs/garden_v8/eval/c_calibration/<arm>/` separat an Lauf, Modellstand, IDs und Prüfsummen binden. Weder Scores noch Aggregate ersetzen die Originaldateien.
3. **Kein isolierter Replay im bestehenden Workflow.** Die AWS-Stufe `v81-cohorts` nutzt den [gemeinsamen Builder](../sentinel/garden/v81/cohort_build.py). Er verarbeitet beide Rollen vor der Auswahl, prüft gegen private Beta-2-, V8- und ESS-Referenzen und schreibt bei v1 auch Build und Manifest. Selbst ohne Ausgabe von Bestätigungsfällen verletzt dieser Weg hier die geforderte Isolation. Kein Replay oder Unseal ausgeführt. Der Beta-2-Replay stellt nur den Export wieder her. Ohne passende Archivkopie besteht unter diesen Vorgaben kein unterstützter Wiederherstellungsweg.

### Voraussetzungen für einen separaten Plan

1. Für einen unabhängigen Vergleich eine separat genehmigte, ausschließlich zur Kalibrierung bestimmte Stichprobe vor jeder Ergebnissichtung festlegen. Quellenrechte, Auswahlrahmen, unabhängige Annotation, Ausschlüsse, unveränderliche IDs und Hashes dokumentieren. Repositories, Familien, Aliase, Fixes, exakte und ähnliche Inhalte gegen vollständige Trainingsbestände einschließlich Quarantäne, Validierung, ESS und alle Vergleichsdaten abgleichen. Für die geschützte Kohorte ist ein autorisierter Trennungsnachweis ohne Offenlegung erforderlich. Bei fehlendem Nachweis gesperrt lassen. Keine Umwidmung bestehender Fälle.
2. Historisches E2 Schritt 200 und den unveränderten Ornith-Ansatz explizit unterscheiden. Vorab Modellstände, geprüfte Datenbindung nach Quarantäne, Fallmengen, Prompt, Decoding, Parser, Laufzeit, Budget und Fehlerbehandlung fixieren. Pro Arm Schwellen ausschließlich auf getrennter Kalibrierung festlegen und vor Auswertung einfrieren. Das alte gepoolte Screening verwendet C1/C2 als Auswertungsdaten. Dieselben Fälle dürfen dabei nicht auch Schwellen bestimmen.
3. FPR-Ziel, Gleichstände, tolerierbaren Recall-Verlust, Stichprobenumfang und Entscheidungsregel vorab genehmigen. FPR mit Zähler und Nenner, Recall, Präzision, Enthaltungen, ungültige Antworten und gepaarte Unsicherheit unter Repository-Clustering berichten. Bei 22 Negativen entspricht ein Fehlalarm 4,55 Prozentpunkten. Die [Präregistrierung](GARDEN_V81_PREREGISTRATION.md) verlangt für den D1-Freeze mindestens 200 Kalibrierungsnegative und 300 Bestätigungsnegative in B sowie sämtliche weiteren Power- und Diversitätskriterien. Ein separater explorativer Plan ersetzt diese Bedingungen nicht.
4. Vor jeder Ausführung die Quarantäne-Digests, aktualisierte Daten- und Plannachweise sowie die bestehenden Owner-, Ressourcen- und Laufzeitfreigaben prüfen. D2 bleibt an D1-Auswertung und G3 gebunden. Keine Bestätigung auf Entwicklungsdaten und keine Freigabe durch diesen Bericht.

## Nachtrag vom 14. Dezember 2026 · Quarantäne v1

Der Owner hat den symmetrischen Ausschluss von sechs Detektionszeilen genehmigt. [Das separate Manifest](../data/garden/v81/quarantine_v1.json) bindet die vermuteten Gruppen 821/7189, 1109/8041 und 1111/8043 an die SHA-256 der vollständigen Trainingsdatei (Zeilen ab 1). Die Sortierung der IDs im Exportmanifest belegt keine Zeilennummern. Die privaten Dateien fehlen lokal. Der oben dokumentierte AWS-Befund aktualisiert den damaligen Prüfstand.

Der lesende Prüfbefehl für den Archivhost lautet

```bash
CUDA_VISIBLE_DEVICES="" .venv/bin/python -B -m sentinel.garden.v81.quarantine
```

Der Prüfer verifiziert Manifest, Dateien, Einzelzeilen, Familien, Paarstruktur und semantische Zwillinge. Er verlangt dieselben vollständigen Konfliktgruppen für die Nachrichten vor der Antwort und den sichtbaren Nutzerinhalt. Erst danach berechnet er die Ausschlüsse im Speicher. Erwartet werden 4.098 verbleibende Detektionszeilen (1.600 positiv, 1.602 negativ, 896 Enthaltungen), 308 unveränderte Validierungsfälle und null widersprüchliche identische Detektionseingaben. Die beiden Identitätsprüfsummen im Ergebnis beziehen sich auf die geordneten Record-Hashes, bei Ausschlüssen inklusive Zeilennummer. Das Originalarchiv bleibt einschließlich seiner Konflikte unverändert.

Semantische Zwillinge und Paarpartner bleiben erhalten. Konflikte der semantischen Aufgabe und verbleibende Partner werden separat gezählt. Die Quarantäne gilt ausschließlich für Detektion ohne Paarverlustfunktion. Sie bescheinigt keine Konfliktfreiheit für andere Aufgaben. Vor jeder Labeländerung bleibt eine unabhängige Annotation erforderlich.

Die alten Beta-2-Pläne enthalten weiterhin die gesperrten Zeilen. Vorprüfung und Trainingszugang sperren ihre Verwendung einschließlich Resume. Auch ein erfolgreicher Audit erteilt keine Freigabe. Geänderte Datenbindung, Plan und Prüfsummen erfordern die bestehende separate Prüfung und Freigabe. Die historischen Nachweise bleiben erhalten.

## Verifizierte Befunde

- **Integrität.** Das [Beta-2-Manifest](../data/garden/v81/export_manifest.json) hat SHA-256 `d6ac478a53ad28b5ecda5319f2e60673f09c8b18d33073ac0d49963e6ec03ec0`. Laut AWS-Ausgaben stimmen beide Datei-Hashes mit dem Manifest überein. Vor dem Labelbefund hat der Archivleser die 8.824 Record-Hashes und Datensatzformate geprüft. Lokal lagen die privaten Zeilen nicht vor.
- **Umfang.** 8.208 Trainingszeilen, davon 4.104 semantische und 4.104 Detektionszeilen mit 1.603 positiven, 1.604 negativen und 897 Enthaltungslabels. Die 616 Validierungszeilen umfassen 308 Detektionszeilen. Der bestehende Ornith-Control-Plan verwendet ausschließlich Detektion. Wiederholungen im Plan erhöhen die Zahl unabhängiger Fälle nicht.
- **Trennung und Herkunft.** 887 Trainingsfamilien aus 621 Repositories, 68 Validierungsfamilien aus 55 weiteren Repositories. Keine Überschneidung der registrierten Familien oder Repositories. Die Zuordnung wurde aus den gepinnten V8-Daten und den Aufnahmeentscheidungen rekonstruiert. Für 539 Repositories gilt die ursprüngliche Freigabeliste, für 82 die Erweiterung. Alle 621 haben Projektfreigabe, Prüfer, Lizenzdatei und SHA-256, jeweils ohne Weiterverteilung. Die privaten Lizenzdateien an den genutzten Revisionen wurden hier nicht erneut gelesen.
- **Duplikate.** Die [AWS-Diagnose](GARDEN_V81_D4_REVIEW.md#archivbefund-vom-13-dezember-2026) ergab drei identische Eingaben mit widersprüchlichen Entscheidungen, jeweils eine V8-Zeile und eine Ergänzung. Zweimal steht finding gegen no_finding, einmal finding gegen abstain. Sechs Trainingszeilen aus vier Familien sind betroffen. Die frühere Einzelprüfung der beiden Bestände konnte diese Konflikte übersehen. Keine Labelkonflikte innerhalb der Validierung oder zwischen den Splits. Gleich beschriftete Wiederholungen und ähnliche Inhalte sind dadurch nicht ausgeschlossen.
- **Technik.** Alle fünf gespeicherten Konfigurationen passen zu ihren Exporten und Prüfsummen der CPU-Pläne. Die privaten Tokenfolgen wurden nicht neu erzeugt. Die [historische AWS-Qualifikation](GARDEN_V81_GPU_QUALIFICATION.md) umfasst Qwen, den kontrollierten Ornith-Wiederanlauf nach dem ursprünglichen Optimizer-Vergleichsfehler und die Evaluationsreproduktion. Sie gilt für die damaligen Pins und die eingefrorene Laufzeit. Treiber, Kernel, Pakete, Checkpoints und GPU vor Ort wurden hier nicht erneut qualifiziert. Der historische Smoke-Kostenbericht umfasst zehn Versuche, 1.371 Sekunden und geschätzt 0,71 USD.
- **Korrekturen.** Die Vorprüfung prüft nun den tatsächlichen Checkpoint samt Dateien, Schritt und Herkunft. Ein Run-Eintrag allein genügt nicht. Das Zeitbudget wird aus den einzelnen Reservierungen geprüft. Ungültige, aktive und ausgeschöpfte Budgets sowie ein fehlgeschlagener Git-Status blockieren die Prüfung. Die Prüfung des statischen Checkpoints belegt keine erfolgreiche Wiederherstellung im Arbeitsspeicher. Trainer, Daten, historische Qualifikationen und Studienkriterien blieben unverändert.

## Explorative Fragestellung, separat und nicht freigegeben

E2 Schritt 200 bleibt historische Referenz. E2 kombinierte Detektion und Reparatur auf Garden V6. Die bestehende Ornith-Konfiguration verwendet dieselbe Foundation und QLoRA-Grundlage mit Beta-2, jedoch ausschließlich Detektion und einen anderen Trainingsumfang. Ein Vergleich misst den Gesamtunterschied. Er isoliert keinen kausalen Dateneffekt. D2 prüft eine andere Hypothese und bleibt an D1-Auswertung und G3-Entscheidung gebunden. Die [Präregistrierung](GARDEN_V81_PREREGISTRATION.md) bleibt unverändert.

| Historische generierte E2-Entscheidungen, B_context | FPR und 95-%-Wilson-Intervall | Recall | Präzision | Enthaltungsrecall |
|---|---:|---:|---:|---:|
| [V8-Validierung](../data/garden/v8/results/validation_full.json) | 11/67 = 16,4 % (9,4–27,1 %) | 22/67 | 22/33 | 0/32 |
| [ESS](../data/garden/v8/results/ess.json) | 2/40 = 5,0 % (1,4–16,5 %) | 13/40 | 13/15 | 3/18 |

Die Intervalle beschreiben einzelne Anteile unter Unabhängigkeitsannahme. Die historische Präzision schließt Enthaltungsfälle aus. Diese Werte betreffen generierte Entscheidungen. Sie sind weder kalibrierte Betriebspunkte noch interpolierte ROC-Werte. Die historischen Teilberichte stimmen mit der Gesamtauswertung überein. 16 historische und 14 finale Angaben sowie 159 Kontraste waren konsistent. Die AWS-Archivprüfung belegte 700 Beobachtungen pro Arm und 644 Patch-Ergebnisse. Patch-Anwendung belegt keine erfolgreiche Reparatur.

Vor jeder neuen Auswertung Fall-IDs, Modellstände, Prompt, Kontext, Decoding, Parser, Metrikdefinitionen und Umgang mit ungültigen Antworten festhalten. Pro Arm ausschließlich separat zugewiesene Kalibrierungsdaten verwenden, Schwellen und Gleichstandsregel vor der Auswertung einfrieren. Für eine FPR-Aussage vorab den tolerierbaren Recall-Verlust und die Entscheidungskriterien festlegen. Pro Datensatz FP und Nenner, Recall, Präzision, Enthaltungsrecall, übermäßige Enthaltungen und ungültige Antworten gemeinsam berichten. Differenzen gepaart mit Unsicherheit auf Repository-Ebene ausweisen. Bei wenigen Clustern und nur 22 vorgesehenen Kalibrierungsnegativen bleibt die Aussage begrenzt. Keine Bestätigung auf wiederverwendeten Entwicklungsdaten.

## Offene Entscheidungen vom 13. Dezember (Punkt 1 durch den Nachtrag aktualisiert)

1. **Datenblocker.** Die sechs Originalzeilen und ihre Herkunft unabhängig annotieren lassen und das Urteil je Gruppe dokumentieren. Auch bei unklarer Zuordnung die Sperre beibehalten. Keine stillen Änderungen am eingefrorenen Export.
2. **Nachweisblocker für kalibrierte Vergleiche.** Auf AWS fehlen unter `runs/garden_v81/cohorts/calibration/` die Dateien `labels.jsonl` und `inputs/B_context.jsonl`. Vorhandene autorisierte Archivkopien und zugehörige Scores auf Identität, Vollständigkeit und Trennung prüfen. Aus den vorhandenen Aggregaten ergibt sich kein kalibrierter Vergleich.
3. **Owner-Entscheidung.** Nur ein ausdrücklich genehmigter explorativer Vergleich darf weiterverfolgt werden. Vor einer getrennten Ressourcenfreigabe die gespeicherten Laufzeit-, Resume- und Budgetnachweise am Host prüfen. Kein Zugriff auf die geschützte Kohorte.

**Für die reine Detektionsfrage optional.** Der fehlende private Export `runs/garden_v81/repair_v1/patches.jsonl` und die funktionalen Testprotokolle der 92 Reparaturfälle betreffen die separate Reparaturfrage. Die 594 geprüften Indexeinträge ersetzen diese Nachweise nicht.
