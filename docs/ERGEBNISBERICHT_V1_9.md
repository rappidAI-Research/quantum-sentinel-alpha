# Quantum Sentinel Alpha – Ergebnisbericht v1.9

12. Dezember 2026 · Ausgangspunkt `3dbd0a0d21f91f2585b678e693c8c278090f6932` · PR #27

**Entscheidung** Für ein Training fehlt die Freigabe. Die nächste sinnvolle Messung ist nach erfolgreichem CPU-Preflight und freigegebenem Smoke die historische ESS-C/D-Diagnose. Es gibt keine neuen Modellergebnisse.

## Wiederherstellung und Evidenz

Der zugängliche ältere Checkout enthielt einen separaten DSO2-Commit. Weder dort noch in den Remote-Branches war Claudes ungesicherter Zwischenstand vorhanden. Aus dem Remote-Stand übernommen wurden die finalen Q-Ergebnisse, die Auswertung, der kombinierte Smoke-Zähler, die v2-Grundstruktur und die vorhandene Go-Vendor-Erkennung. Alle Änderungen dieser Runde sind Rekonstruktionen oder neue Korrekturen.

Der Fehler von Linux-Lauf 48962810862 wurde vor der Korrektur lokal reproduziert. Der unveränderte Leakage-Test benötigt jetzt nur die versionierten Metadaten. Die Zuordnung verknüpft das eingefrorene Manifest mit den v8- und Intake-Entscheidungen und prüft zusätzlich die Hashes von Register, v8-Inventar und Discovery. Lokale Familien dürfen dieser Zuordnung nicht widersprechen.

**Beta-2 bleibt unverändert.** 721 + 166 = 887 Trainingsfamilien, 621 Repositories, 4.104 Detection-Datensätze, davon 897 Abstention. Tier A/B/C im Export 106/329/452. SHA-256 `d6ac478a53ad28b5ecda5319f2e60673f09c8b18d33073ac0d49963e6ec03ec0`.

Die separate Tier-A-Datei enthält 151 bearbeitete und 15 unbearbeitete Familien. 16 Fälle sind als verifiziert erfasst, 64 ohne Regressionstest, 66 unvollständig, 5 strittig. Die vier zusätzlichen Fälle sind unbelegt. Die lokalen Tests prüfen Vitest-JSON und Go-Vendoring mit kontrollierten Eingaben. Sie ersetzen weder einen isolierten Upstream-Lauf noch die Zuordnung einer Assertion zur konkreten Sicherheitseigenschaft. Docker und ursprüngliche private Testausgaben fehlten. Die zehn statisch geprüften Negativbeispiele bleiben eigenschaftsbezogen. Korrigierte Zwillinge erhöhen die Zahl unabhängiger Negativbeispiele nicht.

## Power und Rechte

Der ursprüngliche Pool enthält 3.554 Kandidaten in 1.916 Repositories. Transitive Alias- und Fixgruppen ergeben 3.543 Vertreter. Nach weiteren Ausschlüssen bleiben 3.212 Kandidaten in 1.863 Repositories vor der Rechteprüfung. Davon sind 204 Kandidaten gesperrt und 172 bereits durch bestehende Rechte abgedeckt. Der Pilot mit 59 von 226 Fällen stammt aus der früheren Auswahl. Seine Übertragbarkeit ist ungewiss.

| Evaluationsrechte | Kalibrierungsnegative | Bestätigungsfamilien / angenommene Negative | Belegte Repositories | Effektive Familien | MDE, 80 % | 5.–95. Perzentil der MDE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Aktuell | 13,1 | 30,7 | 17,7 | 26,6 | 0,12341 | 0,10735–0,14533 |
| Zusätzlich sauber | 169,6 | 395,6 | 341,1 | 378,8 | 0,03245 | 0,02951–0,03576 |
| Zusätzlich sauber und Copyleft | 195,0 | 454,6 | 391,3 | 435,5 | 0,03026 | 0,02753–0,03330 |
| Alle mit Lizenzdatei | 230,6 | 538,5 | 445,0 | 509,7 | 0,02797 | 0,02549–0,03075 |
| Alle außer gesperrten | 244,9 | 571,8 | 476,5 | 542,4 | 0,02711 | 0,02470–0,02979 |

Die Werte sind Mittel aus 2.000 Simulationen bei ICC 0,10. Die letzten zwei Zeilen sind Sensitivitätsanalysen und keine Empfehlung zur Rechtefreigabe. Selbst das Szenario mit sauberen und Copyleft-Repositories verfehlt im Mittel die Mindestzahl 200 und das MDE-Ziel 0,03. Erst ein echter Build kann die Gates erfüllen. Verfahren und Annahmen stehen in [Dataset § 5b](GARDEN_V81_DATASET.md#5b-keyed-cohort-v2).

## Reparatur und Grenzen

Der versionierte Index `data/garden/v81/repair_v1.json` bindet 594 von 734 historischen Patch-Paaren. 64 wurden wegen Auswertungs- oder Reservierungsüberschneidung ausgeschlossen, 76 wegen fehlender Beta-2-Trainingszugehörigkeit. Die bestehende Governance prüft beide Seiten. Die private Materialisierung prüft zusätzlich die tatsächliche gerenderte Ausgabe und alle Hashes. Hier fehlt das private v6-Arbeitsverzeichnis. Der Metadatenindex ist reproduziert, die Ausgabe der echten Patches ist ungeprüft.

D4 hat eine vorab definierte Auswertung, aber keinen einsatzfähigen gemeinsamen Trainer, keinen geprüften Tokenplan und keine D4-Checkpoints. 594 Beispiele entsprächen bei einmaliger Verwendung in 6.736 Plätzen 8,82 % der Beispiele. Weder ihr Anteil an überwachten Tokens noch ihr Einfluss auf Gradienten ist damit bestimmt. Vor einer Entscheidung wären beide Aufgaben getrennt auszuzählen und die Laufzeit aus echten Sequenzlängen neu zu kalkulieren.

Bei 1,861 USD/h aus der bisherigen Projektkalkulation kosten zwei Stunden Smoke höchstens rund 3,72 USD an GPU-Zeit. Für G1 sind etwa 1–2 Stunden vorgesehen. Der historische Beta-2-Kontrollplan mit 3,51 Stunden und 6,53 USD ist nur ein Vergleichswert. Die tatsächliche AWS-Abrechnung und D4-Kosten sind offen.

## Lokale Prüfung

Python 3.12, Linux. Der vollständige Lauf ergab 2.289 bestandene und 94 übersprungene Tests, die fokussierte Suite 507 bestandene und 3 übersprungene Tests. Beide meldeten eine Warnung zum Pytest-Plugin. Unter anderem fehlten PyTorch und private Arbeitsverzeichnisse. Der Screening-Test für den Nulleffekt nutzt jetzt identische gepaarte Daten. Die Entscheidungsschwellen blieben unverändert. Die Projektion ließ sich bytegleich reproduzieren. Der CI-Status ist separat am PR-Commit zu prüfen.

[Übergabe und Ausführungsreihenfolge](HANDOFF_V2_13.md) · [Masterplan](MASTERPLAN_V2_13.md)
