# Quantum Sentinel Alpha — Ergebnisbericht v2.3: Sentinel Garden V8.2, Datenqualität und Zuverlässigkeit

Stand: 16.12.2026. Ausgangsstand `e2cd223`. Technische Details: [GARDEN_V82.md](GARDEN_V82.md).

**Urteil.**
- **Garden V8.2 ist umgesetzt, reproduzierbar und auf CPU verifiziert.** Für jeden der 8.824 exportierten Records ist nachvollziehbar, worauf sein Label beruht und wie weit es geprüft ist.
- **Die Qualitätsevidenz des Datensatzes ist für den größten Teil der Daten schwach.**
  - Kein Label wurde von einer unabhängigen Person geprüft.
  - Nur 10,4 % der Trainings-Detection-Labels sind durch Ausführung belegt.
  - 51,6 % beruhen allein auf der Fix-Historie bzw. Konstruktion.
- **V8.2 hat Probleme gefunden, die bisher unsichtbar waren** (§ 3):
  - Label-Konflikte auf identischem Code über Familiengrenzen;
  - 24 Trainingsfamilien, deren Verifier das Label nicht stützt.
- **Über Modellqualität sagt dieser Bericht nichts.** Datenengineering allein belegt keine bessere Modellleistung. Kein GPU-Job wurde gestartet, kein geschütztes Evaluationsmaterial gelesen, keine V8.1-Datei verändert.

## 1. Was V8.2 ist

V8.2 ist eine Integritätsschicht über dem eingefrorenen Beta-2-Export (`d6ac478a…`). Es entstehen keine neuen Trainingszeilen. `python -m sentinel.garden.v82 build` leitet aus dem manifest-geprüften Export und den committeten Registern deterministisch ab:
- ein Ledger pro Record mit Identität, Label-Herkunft, Evidenz nach Art, Review-Status und Problemcodes;
- einen Audit-Bericht;
- eine Buchhaltung;
- die Ausschlussnachweise;
- den Versionsvergleich;
- ein Manifest aller Ein- und Ausgaben.

`verify` reproduziert alle Ausgaben bytegleich; geprüft mit drei verschiedenen Hash-Seeds.

**Evidenzarten, strikt getrennt.** Kein automatisches Urteil wird je als menschliche Prüfung ausgewiesen.

| Evidenzart | Bedeutung |
| --- | --- |
| Mechanische Validierung | Hashes, striktes JSON, Schema, Identität, Label/Variante/Targets, Twin-Paarung |
| Automatische Bewertung | Tier-B-Katalogabgleich; die KI-gestützte Stichprobe von Garden v8 |
| Ausführungsevidenz | PoC oder Regressionstest scheitert vor dem Fix und besteht danach |
| Unabhängige menschliche Review | Nur über eine committete, an den SHA-256 des Records gebundene Attestierung. Existiert nicht |

**Review-Status.** Für jeden Record gilt der erste zutreffende:

| Status | Bedeutung |
| --- | --- |
| quarantiniert | durch eine vom Owner freigegebene Quarantäne ausgeschlossen |
| strittig | widersprüchliche Annotationen ohne freigegebene Auflösung |
| ungeklärt | Evidenz stellt das Label in Frage, ohne es zu widerlegen |
| unabhängig geprüft | eine Attestierung bestätigt das Label (bisher 0) |
| maschinell verifiziert | Detection-Label mit Ausführungsevidenz |
| automatisch erzeugt | alles Übrige |

## 2. Integritätsprüfung (privater Beta-2-Export, lokal)

**Mechanisch einwandfrei.** Keine Prüfung schlägt fehl; eine Prüfung steht auf Warnung (abgekürzter Commit, siehe Provenienz):
- 8.824 Zeilen entsprechen 8.824 Manifesteinträgen, 0 Hash-Abweichungen.
- Record-IDs eindeutig über beide Splits.
- 0 Vertragsverletzungen.
- Alle 955 Familien registriert und konsistent mit ihrem Register.
- Jeder Semantik-Record hat seinen Detection-Twin.
- Train und Validierung teilen 0 Familien, Repositories, Advisory-Aliase, Fix-Commits, Prompts, identische Code-Texte und Code-Paare mit Jaccard ≥ 0,7.

**Rechte:**
- Alle 955 Familien liegen in Repositories, die der Owner für Training freigegeben hat (676 Repositories).
- Lizenzen nach Familien: MIT 499, Apache-2.0 336, BSD 80, AGPL-3.0 19, Sonstige 21.
- Jede Freigabe lautet `not_redistributed`: Daten und Ableitungen sind nur für dieses Projekt.
- Die Bindung der Lizenzdatei an die verwendete Revision prüfte die Intake beim Bau. V8.2 kann sie ohne die Quellbäume nicht erneut prüfen.

**Provenienz:**
- 789 v8-Familien verzeichnen ihren Fix-Commit exakt.
- Bei den 166 v8.1-Familien steht der tatsächlich verwendete Commit nur im privaten Register unter `runs/`; committet sind nur die Kandidaten-Commits des Advisories.
- Eine Familie (`gv8-pe-cve-2021-39163`) hat einen abgekürzten Commit; ihr Inhalt ist per Datei-SHA-256 gepinnt. Das Audit meldet das als Warnung, nicht als bestanden.
- Zwei Familien stammen aus demselben Fix-Commit (`mde/ejs`, zwei CVEs).

**Reproduzierbarkeit historischer Exporte:**
- Beta-2 und Beta-1 wurden bytegleich neu gebaut.
- Der v8-Export stimmt mit seinem Manifest überein.
- Garden v6 ist hier nicht prüfbar (Arbeitsverzeichnis nicht materialisiert).

## 3. Neue Befunde

1. **Identischer Code mit widersprüchlichen Labels über Familiengrenzen:** 5 Code-Texte in 11 Familien-Varianten.
   - Beispiel: Der korrigierte Code von CVE-2022-1986 ist wortgleich der verwundbare von CVE-2022-2024 im selben Repository.
   - Die bisherige Widerspruchsprüfung vergleicht den ganzen Prompt; Dateiname oder Kontext unterscheiden sich, daher sah sie das nicht.
   - Ursache: Die Labels gelten pro Advisory-Eigenschaft, der Detection-Prompt fragt nach jeder Schwachstelle.
   - Status „ungeklärt“, soweit nicht bereits quarantäniert.
2. **Ausführung stützt das Label nicht:** 25 Familien (24 Training, 1 Validierung).
   - In 15 scheitert der Original-Fix am Test (das stellt das `no_finding` des korrigierten Zwillings in Frage).
   - In 10 besteht der verwundbare Stand den Test.
   - Sie standen als Tier B/C normal im Training, weil der Tier das Verifier-Ergebnis nicht liest.
   - 118 Trainings-Detection-Records sind betroffen; Status „ungeklärt“.
3. **Ausführungsevidenz neuer als der Export:** 16 v8.1-Familien sind seit dem Einfrieren verifiziert, der Export führt sie weiter als B/C. Das Ledger zählt die Evidenz und markiert die Abweichung.
4. **Die KI-gestützte Review betraf einen anderen Export:** Die Stichprobe von 120 Familien las einen Zwischenexport, danach folgten korpusweite Reparaturen. Sie gilt als automatische Bewertung einer früheren Version, nie als Review dieser Records.
5. **Duplikate und Abhängigkeit:**
   - 26 exakte Duplikatgruppen;
   - 8 weitere identische Code-Texte mit gleichem Label;
   - 32 Near-Duplicate-Paare;
   - 887 Trainingsfamilien bilden 870 unabhängige Cluster.

## 4. Datensatz-Buchhaltung (Training)

| Ebene | Anzahl |
| --- | ---: |
| Physische Records (Detection + Semantik) | 8.208 |
| davon abgeleitete Semantik-Analysen | 4.104 |
| Detection-Records | 4.104 |
| zugrunde liegende Code-Fälle (Familie, Variante) | 2.227 |
| unterschiedliche Code-Texte | 2.215 |
| Cluster nach Identität und Near-Duplicates | 2.201 |
| Familien | 887 |
| Familien-Cluster | 870 |
| Repositories (gröbste unabhängige Einheit) | 621 |
| quarantiniert | 6 |
| unabhängig menschlich geprüfte Annotationen | 0 |

Nur etwa jeder vierte Trainings-Record ist ein eigener Code-Fall, jeder neunte eine unabhängige Familie und jeder dreizehnte ein unabhängiges Repository.

**Stärkste Evidenz der 4.104 Trainings-Detection-Records:**
- unabhängige menschliche Review: 0;
- Ausführung: 428 (10,4 %);
- nur Katalogabgleich: 1.428 (34,8 %);
- nur Fix-Historie bzw. Konstruktion: 2.118 (51,6 %);
- quarantiniert oder ungeklärt: 130 (3,2 %).

## 5. Quarantäne und Ausschlüsse

- **Bestehende Quarantänen:** Quarantäne v1 (freigegeben) und die Multi-Task-Erweiterung (vorgeschlagen) wurden aus dem Export neu berechnet. Jede Gruppe ist ein Widerspruch auf identischer Eingabe, und beide Dateien sind an diese Train-Datei gebunden.
- **Nie im Export:**
  - 71 v8-Familien mit offenen Rechten;
  - 16 vom Owner gesperrte Repositories;
  - alle Intake-Ablehnungen nach Stufe;
  - 15 statisch geminte Negative.
- **V8.2-Vorschlag (nicht freigegeben, ohne Trainingswirkung):**
  - **Regel:** alle strittigen und ungeklärten Records samt Zwilling.
  - **Umfang:** 268 Records (254 Train, 14 Validierung) aus 32 bzw. 4 Familien.
  - **Wirkung bei Freigabe:** 3.974 Trainings-Detection-Records bleiben.
  - **Voraussetzung:** eine Owner-Entscheidung und eine gepinnte Ausschlussdatei.

## 6. Veraltete Q1-Präregistrierung (ausdrücklich untersucht)

**Befund.** Der Q-Evaluator schrieb in jeden Stage-Report dieselbe Q1-Präregistrierung, also primärer Endpunkt „Q1 Step 200“, Vergleich `qwen_q1_step200 minus ornith_e2_step200` und die Q1-Verbesserungsregel. Das galt auch für die Garden-v8- und beide SFT-Stufen.

**Was daraus folgt:**
- Die Reports der beiden SFT-Läufe sahen aus, als hätten sie eine präregistrierte Entscheidungsregel. Die hatten sie nie.
- Für die SFT-Stufen wurde nie eine Verbesserungsregel berechnet.
- Die Aussage „keine Überlegenheit gegenüber E2 belegt“ bleibt richtig. Sie beruht aber auf explorativen Vergleichen, nicht auf einer präregistrierten Regel.
- Grundlage dieser Feststellung ist der Code. Die Ergebnisdateien des Owners liegen nicht im Repository und wurden nicht eingesehen.

**Korrektur:**
- Reports nennen jetzt, was sie tatsächlich regelt:
  - Q-Stufen: die Q1-Präregistrierung;
  - v8-Stufen: Verweis auf die Garden-v8-Präregistrierung;
  - SFT-Stufen: `preregistration: null` und ein Analyseplan ohne Entscheidungsregel.
- Eingefrorene Pläne bleiben bytegleich, also auch die Identität bereits gelaufener Evaluationen.
- Der aggregierte Export benennt archivierte Reports, die den veralteten Text noch tragen.

## 7. Zuverlässigkeitskorrekturen

Jeder Defekt wurde vor der Korrektur nachgewiesen und hat einen Regressionstest.

| # | Defekt | Korrektur |
| --- | --- | --- |
| 1 | Veraltete Q1-Präregistrierung in v8- und SFT-Reports (§ 6) | Stufenspezifische Angabe; Hinweis im Export |
| 2 | Mehrdeutiges JSON in Trainingsdaten akzeptiert: Bei `{"decision": "no", "decision": "yes"}` mit Label „yes“ bestand die Label-Prüfung, trainiert wurde aber „no“ an der Entscheidungsposition (mit dem alten Parser nachgewiesen) | Strikter JSON-Leser für Records, Antworten, Manifest und Ausschlussdateien |
| 3 | Der v8.1-Manifestbau hätte bei einer Record-ID in beiden Splits stillschweigend einen Eintrag verloren | Wird abgelehnt |
| 4 | Beschädigter Checkpoint: Traceback statt Anleitung, Rückfall auf den intakten früheren Checkpoint unbekannt | Klare Meldung mit Weg; Wiederaufnahme vom früheren Checkpoint getestet |
| 5 | Findings auf Abstain-Fällen und Über-Abstention fehlten in den SFT-Metriken (anders als in QuickEval) | Beide Raten ergänzt, gleich dem kanonischen Scorer |

**Ohne Defekt geprüft:**
- Nenner von Recall, FPR und Präzision (identisch mit QuickEval);
- gemeldete Filterzählungen;
- Budget-Buchhaltung;
- Export-Determinismus.

**Identitäten unverändert:**
- beide SFT-Readiness-Records;
- Datenbindungen;
- die Beta-1- und Beta-2-Exporte;
- archivierte Pläne.

## 7a. Verifikation (CPU)

**Neue und erweiterte Tests:**
- `tests/test_garden_v82.py` (33 Tests, harmlose synthetische Fixtures):
  - jeder Review-Status;
  - jede Prüfung scheitert an ihrem eigenen injizierten Defekt;
  - Attestierungen (nur unabhängig, menschlich und an den SHA-256 gebunden);
  - die KI-Review zählt nie als menschliche Prüfung;
  - Quarantäne-Neuberechnung;
  - Determinismus in einem zweiten Prozess mit anderem Hash-Seed;
  - `verify` erkennt Manipulation;
  - kein Personenname in den Ausgaben;
  - strikter JSON-Leser;
  - Schutz des Manifests.
- Erweitert:
  - `tests/test_sft_reliability.py`: strikte Daten und Metriken;
  - `tests/test_sft_training.py`: beschädigter Checkpoint und Wiederaufnahme;
  - `tests/test_q.py`: Präregistrierung pro Stufe und Hinweis für archivierte Reports.

**Ergebnisse:**
- SFT-, Q- und V8.2-Suites: 149 bestanden, 2 übersprungen (die zwei Tokenizer-Tests laufen im inference-cpu-Job); ohne Torch 122 bestanden, 22 übersprungen.
- Gesamtsuite lokal: 2.634 bestanden, 31 übersprungen, 1 fehlgeschlagen.
  - Der Fehlschlag `test_garden_v7_review_audit::test_historical_review_package_stays_exactly_reproducible` tritt auch auf einem sauberen Checkout des Ausgangsstands auf, in dieser Umgebung (Python 3.13). In der CI (Python 3.12) war er grün.
  - Die beiden Review-Korrekturen kamen nach diesem Lauf; die betroffenen Suites liefen danach erneut grün.
- Python 3.11 kompiliert alle geänderten Dateien.

**Reproduzierbarkeit:**
- V8.2 `verify` bytegleich unter vier Hash-Seeds.
- Beta-1 und Beta-2 bytegleich neu gebaut.
- Beide SFT-Readiness-Records unverändert.

**Unabhängige Code-Review** (code-review, high): 2 Befunde, beide behoben und mit Test.
- Die Commit-Prüfung meldete „bestanden“ trotz abgekürztem Commit. Sie meldet jetzt eine Warnung bzw. einen Fehler.
- Der strikte JSON-Leser akzeptierte Überlauf-Literale wie `1e400`.

## 8. Vergleich Garden v6, V8.1 und V8.2

| | Garden v6 (E2-Training) | V8.1 Beta-2 | V8.2 (gleiche Zeilen) |
| --- | --- | --- | --- |
| Trainings-Detection-Records | 2.024 (+734 Patch) | 4.104 (+4.104 Semantik) | 4.104 mit Review-Status |
| Unabhängige Einheiten | 1.068 Gruppen, 610 Repositories | 887 Familien, 621 Repositories | 870 Familien-Cluster, 2.201 Code-Cluster |
| Ausführungsevidenz | pro Record keine | Tier A pro Familie | 10,4 % der Labels; 118 Records, die Ausführung *nicht* stützt |
| Unabhängige menschliche Review | nicht durchgeführt | nicht durchgeführt | nicht durchgeführt; Attestierungsformat definiert |
| Widerspruchsprüfung | exakte Eingabe | exakte Eingabe | zusätzlich identischer Code: 5 neue Konflikte |
| Reproduzierbarkeit | hier nicht prüfbar | bytegleicher Neubau | bytegleich, alle Ein- und Ausgaben gehasht |

## 9. Einordnung

**Verifizierte Verbesserungen (Engineering, nicht Modellqualität):**
- Nachvollziehbarkeit pro Record;
- neue Konflikt- und Verifier-Befunde;
- ehrliche Buchhaltung;
- neu geprüfte Quarantänen;
- fünf Korrekturen;
- reproduzierbare Ausgaben.

**Verbleibende Grenzen:**
- keine menschliche Label-Review;
- Ausführungsevidenz für nur 10 % der Labels;
- generierte Semantik-Analysen ungeprüft;
- Near-Duplicate-Suche nur auf dem Code-Abschnitt und probabilistisch, mit exakter Bestätigung.

**Unverifizierte Annahmen:**
- Lizenzbindung an der verwendeten Revision;
- Disjunktheit zu den geschützten Kohorten (nach Konstruktion, nicht gelesen);
- Rechte am Analysetext.

**Fehlende Evidenz:**
- menschliche Review jeder Art von Label;
- Ausführung für 765 der 887 Trainingsfamilien.

**Unabhängig zu prüfen:**
- ob die 11 Konflikt-Einheiten und die 25 nicht gestützten Familien aus dem Training gehören;
- ob korrigierte Zwillinge gültige `no_finding`-Beispiele für einen Prompt sind, der nach jeder Schwachstelle fragt;
- die Abstain-Konstruktion.

**Hinweis zu den Ergebnissen:** Dass Detection-only und Multi-Task E2 nicht übertrafen, lässt sich nicht allein auf die Datenqualität zurückführen. Die Befunde passen dazu, sind aber kein Nachweis einer Ursache.

## 10. Offene Entscheidungen (Blocker)

1. V8.2-Ausschlussvorschlag (268 Records) freigeben oder verwerfen.
2. Multi-Task-Quarantäne-Erweiterung (weiterhin Vorschlag).
3. Unabhängige menschliche Review einer Stichprobe: Format und Bindung sind fertig (GARDEN_V82.md § 12). Prüfen muss eine Person außerhalb der Implementierung.
4. Ob die Ausführungsevidenz der 16 neuen Tier-A-Familien in einen neuen Export einfließen soll; das wäre eine neue Exportversion.
