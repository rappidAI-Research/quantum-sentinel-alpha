# Garden V8.1 · D4-Prüfprotokoll

**Entwurf, keine Freigabe.** Basis ist `1c68503a227fc18dd04403ea1e0d15540cc5f6e7`. Maßgeblich sind [Masterplan 2.13](MASTERPLAN_V2_13.md), [Strategie](GARDEN_V81_STRATEGY.md) und der [Nachtrag vom 12. Dezember](GARDEN_V81_PREREGISTRATION.md#exploratory-d4-repair-retention). Der Nachtrag ersetzt für das Screening den früheren Vergleich zweier Adapter. D1, A3 und Bestätigung bleiben separat.

## Befunde

Der vollständige Diagnoseexport hat SHA-256 `e3d8d2b86c43daa47dbb96111d3c742ba7d6522123a22f98c60715da83354a2c`. Er enthält Aggregate. Alle 14 A/B-Ergebnisse (Scores und Generierung) entsprechen dem eingefrorenen ESS-Bericht. Alle 28 Arm-Bedingungen erfüllen die AUC-Zerlegung. 96 Arm- und 63 Kontextkontraste stimmen mit den Differenzen überein. Die 644 zugeordneten Patch-Ausgänge stimmen bei Format, Anwendung und Syntax mit den zwei prüfsummengeprüften Q-Berichten überein. Ohne private Einzelzeilen lassen sich weder Paarung noch Intervalle unabhängig reproduzieren. AWS-Replay und GPU-Qualifikationen sind übernommene Angaben, keine hier gemessenen Ergebnisse.

| Arm | AUC B | Recall bei 10 % FPR, historisch | anwendbar / 92 | Syntax / 92 |
|---|---:|---:|---:|---:|
| E2 200 | 0,7663 | 37,5 % | 54 | 53 |
| Q1 200 | 0,7593 | 50,0 % | 62 | 60 |
| Q1 346 | 0,7840 | 52,5 % | 65 | 64 |
| Control 200 | 0,7317 | 40,0 % | 43 | 42 |
| Control final | 0,7426 | 40,0 % | 34 | 34 |
| Primary 200 | 0,6955 | 37,5 % | 33 | 32 |
| Primary final | 0,7192 | 35,0 % | 32 | 32 |

ESS umfasst je Bedingung 40 Familien mit 40 positiven, 40 negativen und 18 Enthaltungsfällen. Die AUC vergleicht die Logprobabilitätsdifferenz finding minus no_finding über 1.560 familienfremde Paare mit halbem Gewicht bei Gleichstand. Die 40 familieninternen Paare ergänzen sie zur ROC-AUC über 1.600 Paare. Der historische Recall interpoliert dagegen die ROC der Marge gegen die stärkere Alternative einschließlich abstain. Er misst keinen vorab kalibrierten Betriebspunkt. C verbessert die AUC gegenüber B in zwei, D in fünf von sieben Armen. Die Sichtbarkeit der entscheidenden Änderung in D ist ungeprüft.

Control minus Q1 346 auf B ergibt −0,0413 AUC (95 % −0,1362 bis +0,0596) und −0,125 Recall (−0,3125 bis +0,2750). Für Primary gegen Q1 346 fehlt der direkte gepaarte Kontrast. Die historischen ESS-Intervalle verwenden 2.000 Familienziehungen, Seed 20261208. Die Routine nummeriert gezogene Kopien neu, sodass dieselbe Ursprungsfamilie mehrfach gezogen untereinander verglichen werden kann. Das unterscheidet sich von § 5 der Präregistrierung. Keine Intervalle nachträglich ersetzt.

Die frühere Matrix enthielt 308 Validierungszeilen und 98 ESS-Zeilen. ESS verwendet dieselben IDs in A–D. Die erste Bedingung lieferte Metadaten, spätere überschrieben die Armwerte. Sämtliche davon abhängigen Strata und Fehlerzuordnungen sind zu verwerfen. Erwartet werden 700 Zeilen je Arm, davon 392 ESS. Die 700 Beobachtungen sind nicht unabhängig. „Calibration“ in der Fehlerzuordnung zählt falsch entschiedene, korrekt geordnete Paare und beziffert keinen erreichbaren Gewinn.

## Daten und Vergleich

Der geprüfte Index enthält 594 unterschiedliche Beispielhashes aus 734 Kandidaten. 64 entfielen wegen Evaluation oder Reservierung, 76 wegen fehlender Beta-2-Trainingsrepositories. Die Prüfung umfasst Freigaben, Paar- und Revisionskonsistenz und beide Reservierungspools. Beta-2 meldet 887 Familien aus 621 Repositories, 4.104 Detektions- und 4.104 semantische Datensätze. Die zehn erfassten Defektzähler der neuen Daten sind null. Daraus folgt keine vollständige inhaltliche Prüfung. Die Zahl der Patch-IDs ist keine Zahl unabhängiger Familien. Private Renderings, konkrete Exposition, Tokenlängen und Maskierung bleiben ungeprüft.

Q1 nutzte 2.024 Detektions- und 734 Reparaturbeispiele über 346 Schritte. Beide V8-Arme liefen 842 Schritte ohne Reparaturbeispiele. Control wiederholte minimale Detektionsziele, Primary kombinierte Begründungen, semantische Aufgaben, Gewichtung und Paarvergleich. Gleiche Foundation und ähnliche Optimierung isolieren keinen dieser Unterschiede. Der Rückgang rechtfertigt die Frage nach Reparaturerhalt. Ein einzelner gemeinsamer D4-Kandidat gegenüber historischen Referenzen kann keine kausale Wirkung der Mischung belegen.

## Vor jeder Entscheidung

1. Owner und unabhängiger Prüfer dokumentieren Datum, Signaturen, Commit, Kandidaten-ID, Konfigurations-, Runtime-, Foundation- und Datenhashes. Beta-2-Manifest `d6ac478a53ad28b5ecda5319f2e60673f09c8b18d33073ac0d49963e6ec03ec0`, Reparaturindex `d29cfe91a072850c1e5917f3c522feb4cc58288a63a19522c19d4e4c5a78331e`. Private Exporthashes, Zuordnung der 92 IDs, Prüfprogramme, Isolationsumgebung und Referenznachweise fehlen. Keine leeren Felder als Zustimmung werten.
2. Separat über eine begrenzte Qualifikation entscheiden. Laufzeit-, Kosten- und Speichergrenzen, Abbruchbedingungen und Nachweis eines identischen Resume vorab festhalten. Erst nach geprüfter Qualifikation separat über Training entscheiden. Die allgemeinen historischen Planwerte von rund sieben Stunden und 13 USD sind keine D4-Messung oder Kostengrenze. § 3 einschließlich aller Abbruchbedingungen bleibt bestehen.
3. Vor Einsicht in Screening-Ergebnisse die disjunkte Kalibrierungsrolle, Scoredefinition, Gleichstandsregel und je Arm den signierten Cutoff binden. Das v1-Kalibrierungsmanifest `54416de1264d6123b72d32b94aaaa16166d58f155c094e1c2e475998ba754c87` beschreibt B mit 22 positiven, 22 negativen und 11 Enthaltungsfällen aus 12 Repositories. Davon sind 20 Familien temporal und zwei repository-disjunkt. Die Eignung für D4 erfordert eine unabhängige Überschneidungsprüfung. Bei 10 % Ziel erlauben 22 Negative höchstens zwei Fehlalarme (9,09 %). Ein Fall entspricht 4,55 Punkten. Striktes Überschreiten gemäß v81_metrics lässt Gleichstände am Grenzwert aus. Keine Scores vorhanden, keine Schwelle angepasst. Je Set Nenner, Bindungen und Unsicherheit ausweisen.
4. Q1 346, Control final und genau einen Kandidaten auf denselben 92 Fällen prüfen. Mindestens 61 Anwendungen, mindestens zehn zusätzliche Nettoerfolge bei Funktion **und** Eigenschaft gegenüber Control, einseitiger exakter gepaarter Vorzeichentest p ≤ 0,05, höchstens vier kombinierte Erfolge hinter Q1. Auf v8-Validierung und ESS B jeweils gegenüber beiden Referenzen höchstens 0,03 AUC-Verlust und je 0,05 Verlust bei Recall, strengem Recall und Enthaltungsrecall. FPR jeweils höchstens 12 %. Alle Bedingungen gemeinsam. Ein positives Ergebnis erlaubt nur die Prüfung eines neuen Bestätigungsvorschlags.

## CPU-Prüfungen auf dem Archivhost

Im geprüften Checkout mit der vorhandenen Python-Umgebung ausführen. Die letzten beiden Aufrufe benötigen die jeweiligen privaten Archive. Keine Generierung, kein Rebuild.

```bash
set -euo pipefail
umask 077
python -m sentinel.eval.v81_diagnostics "${DIAGNOSTICS_JSON:?}"
python -m sentinel.garden.v81.repair verify
python -m sentinel.eval.v81_cases historical
python -m sentinel.eval.v81_evidence "${D4_ARCHIVE:?}" --manifest-sha256 "${REVIEWED_SHA256:?}"
```

Der strikte Export schreibt neue v2-Matrizen. Er prüft beide veröffentlichten Stufen, Armpläne, Checkpoint-Fingerprints, Positionen, IDs, SHA-256 jedes Records und identische Fallreihenfolge. Der Abgleich mit der unabhängigen privaten ID-Liste bleibt erforderlich. Legacy-Dateien zählen nicht als verifizierte Checkpoints.

Das Nachweisarchiv enthält manifest.json mit cases (ID auf suite, environment und receipts) und retention_sha256 für retention.json im Format von v81_repair. Receipts ordnet original, corrected und die drei Armnamen auf SHA-256 der jeweiligen Datei HASH.json ab. Jede enthält case, role, suite, environment, artifact, log, applies, syntax, functional und property. Suite, Umgebung, Artefakt und Log werden als SHA-256 angegeben. HASH.log enthält das jeweilige Protokoll. Die beiden Voraussetzungen sind boolesch. Tests müssen pass oder fail melden, bei gescheiterter Voraussetzung ausschließlich blocked. Die Eigenschaft muss am Original scheitern und an der funktionierenden Korrektur bestehen. Fehlende, mehrdeutige oder manipulierte Nachweise blockieren. Der Prüfer muss den Manifestdigest unabhängig erhalten und Inhalte, Testabdeckung, Artefakte, Cutoffs und Isolation verifizieren. Der Leser führt keine Tests an fremdem Code aus. Ohne diese Belege ist das Screening offen.

## Nur lesender AWS-Ablauf für die Archivprüfung

Diese Prüfung benötigt keine GPU und lädt keine Gewichte. Sie setzt einen bereits vorbereiteten Checkout auf dem Archivhost voraus. Die Befehle ändern keine Studienartefakte. Die beiden neuen Ausgaben enthalten ausschließlich Zähler, Prüfsummen und Statusangaben. Private Quelltexte, Einzel-IDs, Modellantworten und Fehlerprotokolle verbleiben auf dem Host.

1. Den freigegebenen Prüfcommit mit dem lokalen Checkout vergleichen. Die Variable REVIEW_SHA kommt aus dem unabhängig geprüften GitHub-Commit. Die vorhandene virtuelle Umgebung verwenden.
2. Im selben Terminal den Metadaten- und Exportabgleich und die historische Prüfung ausführen. Die Umleitungen erzeugen nur neue Berichte im privaten temporären Verzeichnis. Ein Fehler im ersten Bericht hindert die unabhängige zweite Prüfung nicht. Bei Fehlern keine Ergebnisse als vollständig weitergeben.

```bash
set -euo pipefail
umask 077
test "$(git rev-parse HEAD)" = "${REVIEW_SHA:?}"
test -z "$(git status --porcelain --untracked-files=no)"
export CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
py="$PWD/.venv/bin/python"
test -x "$py"
reports="$(mktemp -d)"
printf '%s\n' "$reports"
status=0
"$py" -B -m sentinel.eval.v81_archive >"$reports/inventory.json" || status=1
"$py" -B -m sentinel.eval.v81_cases historical --read-only >"$reports/history.json" || status=1
test "$status" = 0
sha256sum "$reports/inventory.json" "$reports/history.json"
```

3. Nur bei vollständigem Archiv die beiden Berichte prüfen. Erwartet werden 700 Beobachtungen pro Arm sowie siebenmal 92 Patch-Ergebnisse. Der Inventarbericht prüft die gespeicherten Dateien direkt gegen eingefrorene SHA-256-Werte, ohne einen Export zu erzeugen. Das Budget betrifft nur die historische gemeinsame Smoke-Grenze von zwei Stunden. Auch ein sauberer Bericht qualifiziert keinen neuen Trainingslauf.
4. Die historische Gegenprüfung von Funktion und Eigenschaft erfordert die unabhängige Freigabe des Nachweisarchivs. Der Aufruf von `v81_evidence` oben prüft zusätzlich die Anwendungs- und Syntaxwerte pro Fall gegen die beiden historischen Checkpoints. Bei fehlenden privaten Testprotokollen diesen Schritt als offen dokumentieren. Getrennte Freigaben für D4-Qualifikation und Training bleiben ausstehend.

### Erwartete Dateien relativ zum Checkout

| Inhalt | Pfad |
|---|---|
| Beta-2, eingefrorene Splits | `runs/garden_v81/export/{train,validation}.jsonl` |
| Reparaturexport | `runs/garden_v81/repair_v1/patches.jsonl` |
| Kalibrierung | `runs/garden_v81/cohorts/calibration/labels.jsonl`, `runs/garden_v81/cohorts/calibration/inputs/B_context.jsonl` |
| Bestehende v1-Kalibrierungsergebnisse, sofern vorhanden | `runs/garden_v8/eval/c_calibration/<arm>/{run.json,B_context.jsonl}` |
| ESS-Eingaben und Labels | `runs/ess/pilot_v1/inputs/<condition>.jsonl`, `data/ess/pilot_v1/labels.jsonl` |
| Validierung | `runs/garden_v8/eval/inputs/<condition>.jsonl`, `runs/garden_v8/eval/labels.jsonl` |
| Historische Modellantworten | `runs/garden_v8/eval/{ess,v8_validation}/<arm>/{run.json,<condition>.jsonl}` |
| Q-Stufen | `runs/q/eval/{v8,v8-step200}/shareable.json`, darunter je Stufenverzeichnis `arm-plans/<arm>.json` und `<arm>/patch.checkpoint/{manifest.json,cases.jsonl}` |
| Laufzeit und Kosten | `runs/garden_v81/runtime_reference.json`, `runs/garden_v81/smoke/ledgers/combined/budget.json` |
| Vorhandene Qualifikationen | `runs/garden_v81/smoke/{d1_qwen_v81_control_s1234,d2_ornith_v81_control_s1234}/smoke_report.json`, `runs/garden_v81/smoke/eval_repro/report.json` |
| Kontrollierter Ornith-Versuch | `runs/garden_v81/smoke/d2_ornith_v81_control_s1234/resume-check/<attempt>/diagnostic_report.json` |
| Testnachweise | `$D4_ARCHIVE/{manifest.json,retention.json,<sha256>.json,<sha256>.log}`. Kein festes Hostverzeichnis dokumentiert. |

Die Armnamen stehen in `sentinel.eval.q.STAGES`. Bedingungen sind A_isolated und B_context, für ESS zusätzlich C_context_facts und D_oracle_context. Ein vorhandener Dateipfad allein belegt weder die Gültigkeit noch die Freigabe.

### Isolierte Funktionstests und Grenzen

`v81_fixture.assess` prüft ausschließlich freigegebene, eigenständige Python-Fixtures mit zwei getrennten booleschen Prüfungen. Der vorab zu prüfende Digest bindet die vollständigen Quellen, beide Prüfungen und die Sandbox-Richtlinie. Die Ausführung verwendet den bestehenden ContainerExecutor ohne lokalen Ersatz. Eine negative Aussage erfordert einen vollständig abgeschlossenen Gegencheck. Ein Timeout, Importfehler oder mehrdeutiges Ergebnis bricht die Prüfung ab. Die CI-Fixture prüft, ob die öffentliche Ansicht eines synthetischen Datensatzes ein privates Feld ausblendet und den öffentlichen Namen bewahrt. Sie zählt nicht zu den 92 historischen Fällen. Für reale Projekte fehlen zugeschnittene, freigegebene Testumgebungen und Nachweise. Die Funktion erstellt keine eigenständig gültige Screening-Freigabe.

Die 594 Reparaturdatensätze sind zugelassene Kandidaten. Aus der Anzahl folgt kein Mischungsverhältnis. Die tatsächliche Größe der privaten Dateien meldet der Inventarbericht in Bytes. Für D4 fehlen gemessener Durchsatz, Speichermaximum, Checkpointgrößen und tatsächlicher Speicherbedarf. Die historische Kostenschätzung darf dafür nicht als bestätigtes Budget verwendet werden.

## Diagnose widersprüchlicher Labels im eingefrorenen Export

Der AWS-Bericht zum Stand `68e32a2` bestätigt beide Datei-Hashes, meldet jedoch widersprüchliche Entscheidungen für identische Eingaben. Die bisherigen Werte von null im V8-Audit und in `quality_defects_new` beziehen sich auf getrennte Prüfungen. In `v81/build.py` werden die Ergänzungen vor dem Zusammenführen einzeln geprüft. Die nachfolgende Strukturprüfung erfasst keine widersprüchlichen Entscheidungen über die Grenze der beiden Bestände hinweg. Der anschließende AWS-Abgleich bestätigt den Konflikt zwischen den beiden Beständen.

Auf dem Archivhost genügt nach dem geprüften Update für die kurze Anzeige:

```bash
CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  .venv/bin/python -B -m sentinel.eval.v81_archive --summary
```

Der gleiche Aufruf ohne `--summary` erzeugt das vollständige JSON auf stdout. Bei einem Konflikt steht der Befund unter `blocked[].diagnostics.label_audit`. Die Prüfung endet bei jeder Sperre mit Status 1. Sie schreibt weder Datensätze noch Ausnahmelisten. Keine neue Modellbewertung erforderlich.

- Die primäre Gruppierung vergleicht alle Nachrichten vor der Antwort exakt nach kanonischer JSON-Serialisierung. Gleiche Entscheidungen bei wiederholtem Prompt zählen als Wiederholungen. Andere Begründungen bei gleicher Entscheidung gelten hier nicht als Labelkonflikt.
- Der zusätzliche Zähler `user_content_conflict_groups` verwendet dieselbe zweite Nachricht wie die historische Qualitätsprüfung. Er dient nur dem Vergleich. Unterschiedliche Systemnachrichten können hier zusammenfallen.
- `by_split` prüft Training und Validierung getrennt. `cross_split` betrachtet nur Prompts, die in beiden vorkommen. `overall` zählt jede Gruppe einmal. Die drei Teilberichte dürfen nicht addiert werden.
- `conflict_rows` umfasst alle Zeilen in widersprüchlichen Gruppen, auch wiederholte Mehrheitslabels. `affected_families` zählt verschiedene Familien. `single_family_conflicts` zählt Gruppen mit genau einer Familie.
- `mixed` bedeutet, dass eine Gruppe sowohl alte als auch neue Familien enthält. Ein Widerspruch lässt allein keinen Schluss darüber zu, welches Label fachlich korrekt ist. Ohne unabhängige Prüfung keine Änderung eingefrorener Daten und keine Freigabe.

### Archivbefund vom 13. Dezember 2026

Quelle ist die vom Owner bereitgestellte Terminalausgabe der Archivprüfung v2 aus Commit `f96f229a1fe67f10f518c96a53d41d5649b1b201` mit dem Checkout `68e32a2`. Die folgenden Werte sind auf dem Archivhost ermittelte Aggregate. Der lokale Regressionstest bildet ihre Struktur mit synthetischen Beispielen nach. Er rekonstruiert keine privaten Inhalte.

| Bereich | Widersprüchliche Prompts | Betroffene Zeilen | Verschiedene Familien |
|---|---:|---:|---:|
| Training | 3 | 6 | 4 |
| Validierung | 0 | 0 | 0 |
| Zwischen den Splits | 0 | 0 | 0 |

Alle drei Gruppen umfassen genau zwei Zeilen aus unterschiedlichen Familien, je eine aus V8 und eine aus den Ergänzungen. Zweimal stehen sich `finding` und `no_finding` gegenüber, einmal `finding` und `abstain`. Auch die historische Gruppierung nach Nutzernachricht zählt drei Konflikte im gemeinsamen Trainingsbestand. Die sechs Zeilen entsprechen rund 0,146 % der 4.104 Detektionszeilen. Dieser Anteil beziffert weder die Fehlerquote aller Labels noch einen Effekt auf die Modellgüte. Null Konflikte zwischen Splits schließen gleich beschriftete Wiederholungen nicht aus.

**Entscheidung:** Die Sperre bleibt bestehen. Ein unabhängiger Abgleich der zugrunde liegenden Annotationen ist erforderlich. Aus den Summen lässt sich keine richtige Seite ableiten. Kein Datensatz wurde entfernt, umetikettiert oder neu aufgebaut. Der historische Archivabgleich (700 Zeilen je Arm und 644 Patch-Ergebnisse), die Metadaten und das historische Smoke-Budget bestanden laut AWS-Ausgaben. Der private Reparaturexport sowie die beiden Kalibrierungsdateien fehlen an den dokumentierten Pfaden. Die historischen Patch-Aggregate belegen keine funktionale oder sicherheitsbezogene Reparatur.
