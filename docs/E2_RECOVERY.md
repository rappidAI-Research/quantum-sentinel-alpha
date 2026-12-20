# E2-Rekonstruktion und abgeschlossener Vergleich vom 19.12.2026

Ausgangspunkt ist `7f0ce9d1c25428068745be9466860b172afad450`. Die gelieferte Datei
`Garden-V82-Detection-Repair-vs-E2-Results(1).json` meldet den Abschluss der Zweierauswertung
auf `f5ee0257f9378f5e556b6558b464f22201f9dc0d`. Beide Git-Stände haben identische Blobs für
`q.py`, `metrics.py`, DR-Manifest und DR-Konfiguration. Der kanonische SHA-256 des Ergebnisses
wurde unabhängig nachgerechnet und stimmt mit `5eef93c4dcb818f42b8c8228a6d89d0e0c1653afc0867207864542e7eae870e9` überein.
Der Planhash `54ee29fa…` stimmt innerhalb der Datei überein. Für seine Prüfung gegen den Plan
selbst wird das private Original benötigt. Keine Trainings- oder Freigabeänderung.

## Was rekonstruiert ist

- **Byteidentisch in Git.** Der TO1-Merge `56e91c3e8c5455ce7614bb508ab0576d8da6d603`
  und der Ausgangsstand haben für alle sechs Einträge in `sentinel/eval/e2_recovery.py::TO1`
  dieselben Git-Blob-IDs. Dazu gehören die E2-, Garden- und Foundation-Konfiguration,
  V6-Manifest, Freigabeszenarien und Analyse. Der Merge ist ein Vergleichspunkt.
  Den tatsächlich ausgeführten Commit muss das private `run.json` belegen.
- **Funktional reproduziert laut Q.** Identische Laufzeit beider Arme, beide Adapter laut Bericht
  verifiziert, Ornith-Revision `489cb97981b8654bcfcf30ce1f94ed1b62e07b53`.
  Die fünf gemeldeten Differenzen zum Archiv sind auf vier Dezimalstellen null.
  Maximale absolute Logprob-Abweichung auf Validation 0,2362 und auf Development 0,1816.
  Die Übereinstimmung der Kennzahlen beweist keine identische Entscheidung je Fall.
- **Privat offen.** Lokale V6-Exporte, Tokenizer-Dateien, Step 200, Trainingszustand, Scores,
  Kalibrierung, Vorhersagen, Q-Plan und Einzelfälle standen hier nicht zur Verfügung.
  Der kanonische Datenhash `51ab4c9d…` bindet die gerenderten Beispiele. Er beweist keine
  identische JSONL-Formatierung. Die lokalen SHA256SUMS und Checkpoint-Summen können
  gemeinsam mit den Daten geändert worden sein. Das Werkzeug prüft zusätzlich die unabhängigen
  Git-Pins und die über den Q-Plan gebundene Adapter- und Auswertungsidentität.
  Für einen historischen Bytebeweis aller Rohdateien und des Optimizers bleiben unabhängige
  Originalprüfsummen nötig. Eine fehlende Datei wird nicht regeneriert.

## Quantitativer Befund

| Größe | E2 V6 | DR v4 aus r5 |
|---|---:|---:|
| Training gesamt | 2.758 | 2.706 |
| Detection / Patch | 2.024 / 734 | 1.965 / 741 |
| Finding / No finding / Abstain | 1.047 / 755 / 222 | 761 / 765 / 439 |
| Anteil Abstain an Detection | 10,97 % | 22,34 % |
| Repositories im Training (Repository-Schlüssel) | 610 | 330 |
| Entwicklungsfälle korrekt | 144/239 | 114/239 |
| Treffer / strikte Treffer | 47 / 16 von 113 | 19 / 7 von 113 |
| Fehlalarme / korrekte Negative | 15 / 78 von 99 | 7 / 74 von 99 |
| Unnötige Enthaltungen | 17/212 | 48/212 |
| Korrekte Enthaltungen | 19/27 | 21/27 |
| Ungültige Antworten | 0/239 | 1/239 |
| ROC-AUC Validation / Development | 0,7201 / 0,7290 | 0,6863 / 0,6743 |
| Statisch anwendbar / exakt | 54 / 4 von 92 | 59 / 3 von 92 |
| Coding | 10/16 | 12/16 |

Die 30 verlorenen korrekten Entscheidungen ergeben sich aus 28 weniger Treffern, vier
weniger korrekten Negativen und zwei zusätzlichen korrekten Enthaltungen. Der Rückgang
der Fehlalarmrate darf daher nicht als Gewinn bei korrekt erkannten Negativen gelten.
Aus den Randzahlen folgen 11 Enthaltungen unter den 113 Positiven bei E2 und 30–31 bei DR.
Die genaue Zuordnung der einen ungültigen Antwort und Wechsel je Fall benötigen die Einzelfälle.

**Korrektur der Bezugsgröße.** Die 666 Repositories im V6-Freigabeszenario umfassen
Training und Validierung. Die getrennte Zählung der kleingeschriebenen
`provenance.repository_key` im eingefrorenen Manifest ergibt folgende Werte.

| V6-Split | Repositories | Detection | Eindeutige Code-Hashes (roh / normalisiert) | Vollständige Reparaturpaare |
|---|---:|---:|---:|---:|
| Training | 610 | 2.024 | 2.024 / 2.024 | 734 |
| Validierung | 56 | 146 | 146 / 146 | 58 |
| Development | 63 | 239 | 239 / 239 | 92 |

Die drei Gruppen haben keine gemeinsamen Repository-Schlüssel, Datensatz-IDs,
Code-Hashes, normalisierten Hashes, Advisory-IDs einschließlich Aliassen oder
Fix-Revisionen. Die öffentliche Prüfung vergleicht Manifestangaben. Sie belegt
weder die Richtigkeit jedes Labels noch die Abwesenheit semantischer Dubletten.
Bei 114 der 848 ursprünglichen Trainingsfälle vom Typ `vulnerable` ist der korrigierte
Partner abgelehnt. Diese Fälle haben bereits im Original kein Reparaturziel.
Alle 734 vorhandenen Reparaturziele haben einen Partner. Es wurde kein Datensatz geändert.

Die V6-Zahl 848 zählt eindeutige Schwachstellen laut `approval_scenarios.json` (0_current).
199 weitere Findings sind CodeQL-Testfälle. Die 428 DR-Detection-Familien verwenden eine
andere Definition. Mehrere Darstellungen derselben Familie zählen nicht als unabhängige Belege.
Bei 408 DR-Trainingsfamilien für Reparaturen gibt es 333 mit zwei Darstellungen und 75 mit einer.
Von 741 Zeilen decken 137 den ganzen ausführungsgeprüften Fix ab (69 Familien), 76 einen Teil,
489 beruhen auf statischer Evidenz, 31 auf geprüftem Funktionsbezug, sechs auf einer
Eigentümerprüfung und zwei haben ausstehende Prüfung. Die letzten beiden zählen zu **einer**
Familie. Keine nachträgliche Freigabe. Die 57 Repair-Zeilen mit ursprünglichem Registertier C
sind von der späteren Evidenz auf Familienebene zu unterscheiden. Kein Beweis der Wirksamkeit
eines vom Modell erzeugten Patches. Der statische Vergleich meldet zweimal `security_verified=false`.

## Qualität und Ursachen

- Für 2.132 Detection-Zeilen stimmen die SHA-256-Einträge mit r5 überein. Für 745 aufgenommene
  Reparaturen (741 + 4) stimmen Auswahl, Rechtebelege und Fix-Referenzen überein.
  Beide Freigabedateien ergeben den erwarteten gemeinsamen Hash. Von 835 geprüften
  Reparaturkandidaten sind 90 ausgeschlossen. Keine gemeinsamen Repository-Namen,
  Familien oder Fix-SHAs zwischen den aufgenommenen Reparatur-Splits. Die Prüfung deckt
  weder Near-Duplikate im privaten Code noch eine erneute juristische Einzelfallprüfung ab.
  r5 dokumentiert 4.583 ausgeschlossene Datensätze inklusive semantischer Varianten,
  darunter 20 mit familienübergreifender Code-Dublette, 126 mit fast identischem Code
  und Labelkonflikt und 300 ohne Stützung durch den Ausführungstest. Gründe überlappen.
- E2 verwendet einen Hinweis aus dem Advisory, DR eine aus dem Code abgeleitete Begründung.
  V6-Post-Fix-Negative beziehen sich auf den jeweiligen Fix. Daraus folgt keine allgemeine
  Fehlerfreiheit des Ausschnitts. Der Evidenztyp ist keine unabhängige Labelprüfung.
  Die AP-2-Stichprobe für Tier B zeigt 17/30 Übereinstimmungen (Wilson 95 % 39,2–72,6 %).
  Die selektive Stichprobe erlaubt keine Hochrechnung auf den gesamten Bestand.
- Die Konfigurationen und der Code teilen Foundation, Kontextgrenze 4096, Prompt-Maskierung,
  EOT, gewichtete Entscheidung, Patch-Gewicht 1, Batch-Reihenfolge und QLoRA-Grundparameter.
  Der modulare SFT-Loop und der historische Trainer sind verschiedene Implementierungen.
  E2 ist ein ausgewählter Zwischenstand (200/346), DR ein fester Endpunkt (340/340).
  Die Kalibrierung erfolgt je Arm separat auf 58 Negativen mit Obergrenze 0,15.
  E2-Bias −0,1249, DR 0. Der AUC-Verlust auf Development beträgt −0,0547
  (gepaartes 95-%-Intervall −0,0914 bis −0,0159), auf Validation −0,0337
  (−0,0749 bis +0,0094). Eine reine Änderung der Entscheidungsschwelle erklärt die
  Rangfolgedifferenz nicht. Development wurde mehrfach benutzt. Keine konfirmatorische Aussage.
- **Hypothesen.** Mehr Enthaltungslabels, weniger unabhängige Kontexte, unterschiedliche
  Evidenztexte und die Checkpoint-Auswahl sind miteinander vermischt. Weder diese Faktoren
  noch ein Tokenizer- oder Implementierungsfehler sind als Ursache isoliert. Die gefundenen
  Auswertungsdefekte belegen keine Verfälschung dieses Laufs.
- **Korrekturen.** Q prüft Fallreihenfolge, endliche Differenzen und vollständige Metriken.
  AP-1 verwirft doppelte und beidseitig fehlende Fälle. Patch-Exec 2 trennt unvollständige
  Berichte, übersprungene Kontrollen und Infrastrukturfehler von Assertion-Fehlern.
  JUnit-Metadaten dürfen Fehler nicht verdecken. Mehrdeutige Resultate verhindern ein
  positives Urteil. Tests verwenden ein eigenes temporäres Verzeichnis. Keine Neuwertung
  des Pilotarchivs oder der 92 statischen Fälle.

## AP-1 bis AP-3 und Quellen

Der Zweiervergleich ist abgeschlossen. Einzelfalldiagnostik und Validation-Sweep sind im
Anhang nicht enthalten. Die blinde Prüfung der 120 Familien durch zwei Personen und die
Rechteentscheidung bleiben offen. Der Pilot überprüfte 47/159 Familien, davon 29/36
Referenzen reproduziert. Drei Installationsprobleme, drei unstrukturierte Berichte und
ein Erfassungsfehler sind ungeklärte Ausführungen. Eine Negativkontrolle wartet auf Review.

Der PatchEval-Rückstand umfasst 43 Familien, davon zehn mit Überschneidungen und vier
nur für Validation. Für Go vulndb bleiben 96/483 Kandidaten in 49 Repositories mit
offener Rechteprüfung. Die übrigen 387 sind reserviert, zeitlich ausgeschlossen, überlappend
oder nicht verfügbar. Kein Import. Als zusätzliche Quelle für **Regressionstests** kommt die
[Go-Testsuite](https://go.dev/doc/contribute) infrage. Das Paket und die übergreifende
Testsuite müssen getrennt belegbar sein. Bei [CPython](https://docs.python.org/3/license.html)
gelten für eingebundene Komponenten teilweise eigene Lizenzen. Beide sind Quellenoptionen,
keine freigegebenen Datensätze. Vor Aufnahme bleiben Fix, Elternrevision, unveränderte
Kontrollen, Testbezug, Lizenzdateien und Überschneidungen pro Fall zu prüfen.

**Empfehlung.** E2 Step 200 calibrated bleibt die historische Vergleichsbasis. DR v4 dient
als abgeschlossener Vergleich. Für Reparaturen sind fallgebundene Regressionsergebnisse
getrennt von Anwendbarkeit auszuweisen. Kein Export v5 und keine Änderung der Referenz.

## Ergänzende Prüfungen seit b95c49c

Ein lokal vorhandener Snapshot bestand den SHA-256-Abgleich aller sechs von
`verify_tokenizer_directory` geprüften Dateien gegen die Ornith-Revision. Die nativen
Stop-IDs sind 248046 und 248044. Die drei Entscheidungs-IDs stimmen mit dem DSO1-Audit
überein. Der Abgleich mit den privaten Score-Dateien bleibt offen. Der lokale
Prüflauf endete wie erwartet mit Exit 1 wegen fehlender privater Daten und Checkpoints.

Für AP-3 weist der neue Prüfvertrag abgebrochene Prozesse, gemischte Fehler,
fehlende Kontrollen und mehrdeutige Testergebnisse als unvollständig aus.
Der Pilot prüft positive Referenzurteile erneut gegen die gespeicherten Testberichte.
Neue Berichte bewahren die Zieltestauswahl und die Prüfung auf veraltete Build-Artefakte.
Bei älteren Berichten fehlen diese Eingaben teilweise. Ein erneuter Abgleich eines
alten Berichts kann dann nur die protokollierten Testergebnisse bestätigen.
Die neue Zusammenfassung liegt unter `runs/garden_v82/execution_v3_pilot/summary.json`.
Die veröffentlichten Pilotzahlen wurden weder überschrieben noch neu gemessen.

## Archivprüfung auf AWS und einem zweiten Host

Im aktualisierten Repository auf dem vorbereiteten Host mit vorhandenen privaten Dateien
und gepinntem lokalem Hugging-Face-Cache ausführen. Kein Checkout-Wechsel im Prüfwerkzeug.
Der erste Befehl prüft nur Git-Dateien. Der zweite liest zusätzlich die privaten Daten.
Bei externem Tokenizer-Snapshot kann `--tokenizer-dir /absoluter/Snapshot` ergänzt werden.
Die Ausgabe enthält Summen und Zähler. Exit 1 bedeutet mindestens eine ungeklärte Prüfung.
`verified` gilt immer nur für den bezeichneten Prüfschritt. Die Prüfsumme der Einzelfalldatei
ist nicht unabhängig hinterlegt. Die Fallprüfung bescheinigt nur Abdeckung und Planreferenz.

```bash
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1
.venv/bin/python -B -m sentinel.eval.e2_recovery --public-only
.venv/bin/python -B -m sentinel.eval.e2_recovery
```

Die Regressionstests laufen separat auf CPU.

```bash
.venv/bin/python -B -m pytest -q -p no:cacheprovider tests/test_e2_recovery.py tests/test_patch_exec.py tests/test_q_diagnostics.py tests/test_garden_v8_regress_v5.py tests/test_garden_v82_execution_v3.py
```

### Transfervergleich ohne spätere Garden-Versionen

Auf dem Quellhost im Repository ausführen. Der Befehl liest nur das E2-Archiv und
die zugehörigen Git-Dateien. Die Shell legt eine neue private Prüfdatei an.

```bash
set -eu
umask 077
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUDA_VISIBLE_DEVICES=""
receipt=$(mktemp)
echo "$receipt"
.venv/bin/python -B -m sentinel.eval.e2_recovery --e2-only > "$receipt"
.venv/bin/python -B -c 'import json,sys; print(json.load(open(sys.argv[1]))["archive"]["evidence"]["sha256"])' "$receipt"
```

Den ausgegebenen SHA-256-Wert getrennt vom Archiv aufbewahren. Am Ziel denselben
Git-Stand, dieselbe Python-Umgebung, den lokalen Tokenizer-Snapshot und die bereits
übertragenen Originaldateien in ihrer ursprünglichen Struktur verwenden. Benötigt werden
die V6-Exporte einschließlich Development, der TO1-Run mit Step 200 und das TO1-Archiv
mit Scores, Kalibrierung und generierten Antworten. Es werden keine Gewichte geladen.

```bash
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUDA_VISIBLE_DEVICES=""
read -r -p "E2-SHA-256 vom Quellhost eingeben: " source_digest
.venv/bin/python -B -m sentinel.eval.e2_recovery --e2-only --expect-e2-sha256 "$source_digest"
```

Nur Exit 0 mit `archive.evidence.source_compared=true` bestätigt den Vergleich.
Der Digest bindet die geprüften V6-Exporte, Checkpoint-Prüfsummen, Run-Datei,
Tokenizer-Nachweise und historische Auswertung. Er ersetzt weder die Sicherung
noch einen unabhängigen Herkunftsnachweis aus der Zeit des Trainings.

## Interne Reparaturerweiterung vom 19.12.2026

`data/garden/quality_repairs/` bindet sechs für internes Training freigegebene
Upstream-Fixes an die unveränderte V6-Basis. Keine Weiterverteilung der Quellen,
Patches oder privaten Exporte. Die Freigabe gilt nur für die sechs Revisionen.
Zwei geprüfte Kandidaten wurden wegen Benchmark-Überschneidung bzw. fehlender
Lizenzdatei verworfen. Keine Ersetzung historischer Beispiele.

| Training | V6 | V8.2 DR | V6 mit Erweiterung |
|---|---:|---:|---:|
| Beispiele | 2.758 | 2.706 | 2.764 |
| Reparaturen | 734 | 741 | 740 |
| Repository-Schlüssel | 610 | 330 | 614 |
| Sprachen | 4 | 4 | 5 |

Die Zahlen der Erweiterung folgen aus dem geprüften Manifest und sechs lokal
materialisierten Patches. Der vollständige private V6-Export fehlte auf dem Prüfhost.
C kommt hinzu. Die übrigen neuen Fälle betreffen Python, JavaScript und Go.
Die Beispiele verwenden das E2-Patchformat mit einem eigenen Prompt für
dokumentierte Softwarefehler. Keine erfundenen Sicherheitslabels oder CWE-IDs.
Die 2.024 ursprünglichen Detection-Beispiele und die Validierung bleiben unverändert.

Tier A bezieht sich hier auf den jeweiligen Fix. Zehn gezielte Prüfungen schlugen
am Elternstand fehl und bestanden nach der Änderung. 14 Kontrollen bestanden
auf beiden Ständen. Geprüft wurden isolierte Funktionsaufrufe und kompilierte
Testprogramme, keine vollständigen Upstream-Testsuiten. Jeder Diff reproduzierte
den korrigierten Ausschnitt. Die sechs Beispiele benötigen 425 bis 1.987 Tokens
inklusive Prompt und Antwort. Keine neue Modellmessung.

Für den Wiederaufbau Python 3.11+, die Projektabhängigkeiten einschließlich
Tokenizer, Node 24+, Go, Git und einen C99-Compiler verwenden. Nur der erste
Befehl benötigt Netzwerk. Die Tests auf einem isolierten CPU-Host ausführen.
Die Ausgabe muss neu sein. Die private Erweiterung bleibt unter `artifacts/`.

```bash
set -eu
umask 077
root=artifacts/garden/quality_repairs
mkdir -p "$root/internal"
python -m sentinel.garden.quality_repairs "$root/cache" --fetch
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m sentinel.garden.quality_repairs "$root/cache" --tokenizer-dir "$SENTINEL_FOUNDATION_DIR" --output "$root/internal/train.patch.chat.jsonl"
python -m pytest -q tests/test_quality_repairs.py tests/test_e2_recovery.py
```

Der lokale SHA-256 der sechs Zeilen ist
`b2a44fb3b45ea8d3a2cdef0cefc8c3a344a7d2741722160f3f76484b7fdfcafe`.
Bei vorhandenem privatem E2-Export liefert
`sentinel.garden.quality_repairs.load_extended(Path(...))` aus dieser Datei
ein neues `TrainingData` mit eigener Identität. Der CLI-Schalter `--with-base`
erzeugt bei einem erneuten Aufbau ein gemeinsames Trainings-JSONL ohne Validierung.
Die historische E2-Konfiguration lädt weiterhin nur V6. Für die Erweiterung
kein historisches Ausgabeverzeichnis oder früheres Resume verwenden.

## Interner Trainingszusatz mit 540 Tier-B-Korrekturen

Aus 4.799 extrahierten Paaren aus sieben freigegebenen MIT-Testsammlungen
bleiben 540 über 162 Regeldateien verteilt (maximal acht je Datei).
4.259 wurden ausgeschlossen oder wegen der Obergrenzen nicht ausgewählt.
Die Ausschlussgründe, Fundstellen und Prüfsummen stehen in
`data/garden/regression_pairs/manifest.json`. Die Regelwerkzeuge reproduzieren
446 Ziele. Bei 94 Ruby-Paaren wurden der veröffentlichte Erwartungswert und die
Syntax geprüft. Alle Diffs sind auf den zugehörigen Ausschnitt anwendbar.
Die Fälle sind kurze Codequalitätsaufgaben ohne neue Sicherheitslabels.

| Trainingsstand | Beispiele | Repository-Schlüssel | Korrekturen |
|---|---:|---:|---:|
| V8.2 DR | 2.706 | 330 | 741 |
| V6 E2 | 2.758 | 610 | 734 |
| V6 plus sechs Tier-A-Fixes | 2.764 | 614 | 740 |
| Mit Tier B laut Manifest | 3.304 | 621 | 1.280 |

Die 540 zusätzlichen Zeilen entsprechen +19,54 % gegenüber 2.764.
Der Korrekturanteil steigt von 26,77 % auf 38,74 %. Die 2.024
Detection-Zeilen und die Validierung bleiben unverändert. Kein Austausch
historischer Zeilen. Der Mengenzuwachs belegt keine Modellverbesserung.

### CPU-Reproduktion

Getestet mit Python 3.12, Node 24, Go 1.24, C-Compiler und lokalem
Ornith-Tokenizer in `SENTINEL_FOUNDATION_DIR`. In der Projektumgebung mit
installierten Basisabhängigkeiten und Transformers gilt für einen Neuaufbau

```bash
export PYTHON=.venv/bin/python
"$PYTHON" -m pip install Jinja2 pyupgrade==3.20.0 sqlfluff==3.4.0 tree-sitter-ruby==0.23.1
npm install --prefix artifacts/garden/rule-tools --ignore-scripts --no-audit --no-fund --save-exact \
  typescript@5.9.3 eslint@9.39.5 postcss@8.5.23 stylelint@16.20.0 \
  @typescript-eslint/eslint-plugin@8.70.0 @typescript-eslint/parser@8.70.0 eslint-plugin-react@7.37.5
export NODE_PATH="$PWD/artifacts/garden/rule-tools/node_modules"
scripts/garden_quality_cpu.sh fetch
scripts/garden_quality_cpu.sh build
scripts/garden_quality_cpu.sh verify
```

Nur `fetch` benötigt nach der Installation Netzwerkzugriff. In einer isolierten
CPU-Umgebung erzeugt `build` die beiden fehlenden privaten JSONL-Dateien unter
`artifacts/garden` und prüft vorhandene Dateien ohne Überschreiben.
`verify` benötigt nur die fertigen Ergänzungen, Projektabhängigkeiten und
den Tokenizer. Die Prüfung umfasst Masken, Padding und vollständige Zielsequenzen.

Mit privatem V6-Export prüft `scripts/garden_quality_cpu.sh full` zusätzlich
beide vollständigen Splits. Ein optionaler neuer Ausgabepfad nach `full`
schreibt ausschließlich die 3.304 Trainingszeilen. Für die Python-Pipeline
liefert `sentinel.garden.regression_pairs.load_extended(six_path, regression_path)`
die gebundenen Trainings- und Validierungsdaten. Die V6-Konfiguration lädt
weiterhin die historische Referenz. Ausschließlich interne Nutzung.

## Erweiterter Reparaturbestand vom 20.12.2026

Ausgangspunkt ist `598335d` mit 3.304 Beispielen laut Manifest. Der erweiterte
Import prüft mindestens 20 % Zuwachs gegen genau diesen Gesamtbestand. Alle
bisherigen Zeilen bleiben erhalten. Die ersten 540 Regressionen sind bytegleich
mit der ersten Ausgabe. Die sechs Tier-A-Fixes bleiben eine getrennte Datei.

| Merkmal | Bisher | Erweitert |
|---|---:|---:|
| Gesamt laut Manifest | 3.304 | 3.985 |
| Korrekturen einschließlich V6 | 1.280 | 1.961 |
| Fälle aus den sieben Testsuiten | 540 | 1.221 |
| Abgedeckte Regeln | 162 | 185 |
| Maximaler Anteil einer Regel an diesen Fällen | 8/540 | 24/1.221 |
| Überwachte Tokens der sieben Testsuiten | 32.860 | 70.889 |

Von 5.630 extrahierten Paaren wurden 4.409 ausgeschlossen. Die Aufschlüsselung
und die einzelnen Fundstellen stehen in `data/garden/regression_pairs/expanded.json`.
Kein neuer Rechteumfang. Gleiche 621 Repository-Schlüssel und sieben
Regressionsformate. Zusätzlich 235 TypeScript-, 224 JavaScript-, 124 Ruby-,
49 Python-, 25 CSS-, 18 JSX- und 6 SQL-Fälle. 557 neue Zieltexte wurden mit den
Regelwerkzeugen reproduziert. Für 124 neue Ruby-Paare liegen die veröffentlichten
Erwartungswerte und Syntaxprüfungen vor. Es gab keinen RuboCop-Lauf.

Die Obergrenze steigt von 8 auf 24 Beispiele pro Regel, knapp 2 % des erweiterten
Regressionsbestands. Vorhandene Beispiele zählen mit. Neue Fälle durchlaufen
zusätzlich einen Vergleich der Codeform ohne Kommentare. Der Ähnlichkeitstest
verwendet weiterhin 0,88. Diese Prüfungen schließen semantische Dubletten nicht
vollständig aus. Die Korrekturen machen jetzt 49,21 % statt 38,74 % des gesamten
Manifests aus. Das ist eine Änderung der Aufgabenverteilung. Eine bessere
Modellleistung ist nicht belegt.

### Offline verwenden

Mit den oben genannten Abhängigkeiten, gesetztem `PYTHON` und
`SENTINEL_FOUNDATION_DIR` sowie den beiden Dateien aus dem internen Paket

```bash
scripts/garden_quality_cpu.sh --expanded verify
```

Der Befehl überprüft 1.227 Zusatzzeilen. Die neue Datei
`artifacts/garden/regression_pairs/expanded.patch.chat.jsonl` enthält bereits die
ersten 540 Paare. Die alte Regressionsdatei darf nicht zusätzlich angehängt werden.
Für einen Neuaufbau nach `fetch` erzeugt `scripts/garden_quality_cpu.sh --expanded build`
zunächst die alte Datei und prüft dann den erweiterten Bestand. Für eine
vollständige Prüfung mit vorhandenem privatem V6-Export steht
`scripts/garden_quality_cpu.sh --expanded full` bereit. Ohne diesen Export
bricht die Gesamtprüfung ab. Die Prüfung der Zusatzzeilen ist davon unabhängig.
Ohne `--expanded` bleibt die erste Ausgabe aktiv. Referenzdaten, Trainer,
Validierung und Evaluation wurden nicht geändert.

## Kuratierte Alternative für den E2-Import

Das Profil `--curated` wählt aus denselben sieben freigegebenen Testsammlungen
neu aus. Die Varianten ohne Schalter und mit `--expanded` bleiben reproduzierbar.
**Genau eine Variante laden.** Die kuratierte Datei ersetzt den bisherigen
Regressionsimport vollständig. Sie hat keinen unveränderten 540er-Präfix.
Alle sechs einzeln getesteten Fixes und die V6-Referenz bleiben unverändert.

| Merkmal | Expanded | Curated |
|---|---:|---:|
| Regressionen | 1.221 | 1.231 |
| Regeldateien | 185 | 188 |
| JavaScript / TypeScript / JSX | 318 / 323 / 47 | 367 / 225 / 55 |
| Ruby / Python / CSS / SQL | 218 / 144 / 116 / 55 | 232 / 164 / 143 / 45 |
| Durch Regelwerkzeug reproduziert | 1.003 | 999 |
| Direkte Überlappungen der Codeform ohne Kommentare nach bisheriger Heuristik | 5 | 0 |
| Beispiele inklusive V6 laut Manifest | 3.985 | 3.995 |

967 Regressionen bleiben bytegleich. 254 entfallen, 264 kommen hinzu.
Nicht alle Abwahlen sind Fehler. Die Auswahl berücksichtigt auch Nähe zu
anderen Fällen und die Obergrenze von 24 pro Regel. Gegenüber dem früheren
Stand von 3.304 wächst der Gesamtumfang um 691 Beispiele (20,91 %).
Die 621 Trainings-Repositories und 2.024 Detection-Beispiele ändern sich
gegenüber Expanded nicht. Der Anteil der 1.971 Reparaturen steigt auf 49,34 %.
Die 1.231 Regelaufgaben sind 30,81 % des gesamten Trainingsbestands.
Sie betreffen Codequalität. Sie liefern keine zusätzlichen Sicherheitslabels
und belegen keine Verbesserung der Erkennungsleistung.

### Zusätzliche Prüfungen beim Neuaufbau

- TypeScript 5.9.3 prüft beide Seiten isoliert mit `strict` und ES2022.
  Fehlende Namen und externe Module führen ebenfalls zum Ausschluss.
  In Expanded erzeugten fünf zuvor fehlerfreie Ausschnitte nach der Korrektur
  Diagnosen. Alle 225 hier gewählten Paare bestehen beide Prüfungen.
- SQLite kompiliert beide Abfragen über `EXPLAIN` gegen leere Testtabellen.
  Ein Platzhalter registriert die Signatur von DATE_TRUNC. Weder Ergebnisse
  noch Gleichwertigkeit auf realen Daten werden damit geprüft.
- Für 48 JavaScript-Beispiele zu Klammern und Deklarationen vergleicht Espree
  die Syntaxbäume nach Normalisierung der Deklarationsgruppen. JSDoc-Typangaben
  und das Entfernen von async durch die Regel require-await sind ausgeschlossen.
- Die Auswahl prüft den gesamten Bestand auf exakte, umgekehrte und
  strukturell ähnliche Paare. Pro Format gilt ein beidseitiger Vergleich
  ab 0,88 auf kommentargefilterten Strukturen mit Sprachschlüsselwörtern
  und CSS-Eigenschaften. Strukturgleichheit ist eine Heuristik.
- 39 kompakte Fälle haben auf mindestens einer Seite 20 bis 24 Zeichen.
  Beide Seiten müssen mindestens sieben lexikalische Tokens enthalten.
  Diese Fälle ergänzen sonst fehlende Regeln oder durchlaufen die
  TypeScript-, Python- oder JSX-Prüfung. Das alte Profil bleibt bei 25 Zeichen.
- Bei 232 Ruby-Paaren stützen sich die Ziele auf die veröffentlichten
  Erwartungswerte und den Syntaxparser. Es gab keinen RuboCop-Lauf.

### Reproduktion und Verwendung

Für einen Neuaufbau zusätzlich zu den oben genannten Versionen Espree 10.4.0
in derselben npm-Installation fixieren. Getestet mit SQLite 3.55.0.
Die existierende Node-Installation über NODE_PATH verfügbar machen.
In der vorbereiteten Projektumgebung mit lokalem Ornith-Tokenizer gilt

```bash
scripts/garden_quality_cpu.sh --curated verify
```

Dieser Befehl prüft die beiden privaten Dateien, die Freigaben, die
festgelegten Prüfsummen, die Reihenfolge und die E2-Tokenisierung von 1.237
Zusatzbeispielen. Für einen unabhängigen Neuaufbau aus dem verifizierten Cache
in einem frischen Ausgabeverzeichnis gilt nach dem üblichen Fetch

```bash
scripts/garden_quality_cpu.sh --curated build
```

Vorhandene Dateien werden geprüft und bleiben unangetastet. Ein erneuter
Regellauf findet beim Erzeugen der fehlenden kuratierten Datei statt.
`data/garden/regression_pairs/curated.json` bindet die geordneten IDs,
Fundstellen, Tokenisierung, Verteilung und Ausschlussgründe. Die Reihenfolge
der Fundstellen im internen Paket entspricht der privaten Regressionsdatei.

Für den vollständigen Abgleich mit dem privaten V6-Export und einen neuen
Ausgabepfad für den Trainingssplit gilt

```bash
scripts/garden_quality_cpu.sh --curated full artifacts/garden/e2-curated-train.jsonl
```

In Python entspricht dies `regression_pairs.load_extended(six_path, regression_path, curated=True)`
mit `artifacts/garden/regression_pairs/curated.patch.chat.jsonl`.
Ohne privaten Export ist die Gesamtzahl nur aus dem Manifest ableitbar.
Die historische E2-Konfiguration lädt weiterhin V6. Keine Weiterverteilung.
