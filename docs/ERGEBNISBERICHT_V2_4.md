# Quantum Sentinel Alpha — Ergebnisbericht v2.4: Kuratierter Garden-V8.2-Export

Stand: 16.12.2026. Ausgangsstand `956db9c`. Technische Details: [GARDEN_V82.md § 13](GARDEN_V82.md).

**Auftrag (Owner, 16.12.2026).**
- Freigegeben: der V8.2-Ausschlussvorschlag, die Multi-Task-Quarantäne und die Einarbeitung neuer Ausführungsevidenz. Festgehalten in `data/garden/v82/owner_decision_2026-12-16.json`.
- Ziel: die Qualität der Trainingsdaten und der Pipeline massiv erhöhen, auch wenn dadurch weniger Beispiele bleiben.

**Ergebnis.**
- Ein neuer, kuratierter Trainingsexport. Er enthält nur noch Records mit Ausführungs- oder Mechanismus-Evidenz, ohne bekannte Label-Konflikte, Verifier-Widersprüche, Duplikate oder unspezifische CWE-Ziele.
- Der Anteil der Records, deren Familien-Fix durch Testausführung belegt ist (Tier A), steigt von 12 % auf 31,5 %; der Anteil ohne jede Zusatzevidenz fällt von 51 % auf 0 %.
- *Korrektur (Final-Pass, [Ergebnisbericht v2.5](ERGEBNISBERICHT_V2_5.md)):* Diese Ausführungsevidenz belegt den Fix einer Familie, nicht das einzelne Record. Die frühere Formulierung „ausführungsverifizierte Labels“ ging darüber hinaus.
- Beide SFT-Kandidaten sind auf CPU bereit. Kein GPU-Job wurde gestartet.

## 1. Vorher und nachher (Training)

| | Beta-2 | Kuratiert V8.2 |
| --- | ---: | ---: |
| Detection-Records | 4.104 | **1.864** |
| davon finding / no_finding / abstain | 1.603 / 1.604 / 897 | 722 / 726 / 416 |
| Familien-Fix ausführungsverifiziert (Tier A) | 12,3 % | **31,5 %** |
| nur Mechanismus-Evidenz (Tier B) | 36,9 % | 68,5 % |
| ohne Zusatzevidenz (Tier C) | 50,8 % | **0 %** |
| exakte Duplikate | 20 | **0** |
| Records in Code-Label-Konflikten | 126 | **0** |
| Records, deren Ausführung dem Label widerspricht | 300 | **0** |
| strittig, ungeklärt oder quarantiniert | 274 | **0** |
| Findings mit Pillar-CWE (z. B. CWE-284) | 68 | **0** |
| Familien / Repositories | 887 / 621 | 407 / 313 |
| Semantik-Records (Multi-Task) | 4.104 | 1.846 |

**Validierung:** 153 statt 308 Detection-Records, nach denselben Regeln.

**Unverändert:**
- kein Label, Ziel- oder Nachrichtentext wurde geändert;
- keine Zeile neu erfunden;
- V8.1 unangetastet.

Geändert wurden nur zwei Metadatenfelder, beide gezählt: `tier` auf A bei neuer Ausführungsevidenz (224 Records) und `pair_id` bei entferntem Partner (2).

## 2. Die Regeln und warum

1. **Keine Zusatzevidenz (Tier C) raus:** 472 Familien. Bei Tier C stützt sich das Label nur auf das Advisory und die Lokalisierung im Fix, ohne Ausführung und ohne erkennbaren Mechanismus.
2. **Ausführung widerspricht dem Label:** 31 Familien. 6 davon fanden sich erst jetzt: 4 im veralteten v8-Register, 2 durch die Neuausführung.
3. **Nahezu identischer Code mit anderem Label in einer anderen Familie:** 26 Familien. Typischer Fall: Ein „korrigierter“ Stand wird von einem späteren Advisory als verwundbar gemeldet.
4. **Pillar-CWE als Trainingsziel:** 41 Familien. Kategorien wie „Improper Access Control“ sind als Ziel nahezu informationslos.
5. **Freigegebener V8.2-Vorschlag:** strittige, ungeklärte und quarantinierte Records (36 Familien).
6. **Duplikate:** pro Cluster bleibt eine Einheit, bevorzugt die mit der stärksten Evidenz.
7. **Leere Semantik-Analysen** (69) und **Semantik ohne Detection-Zwilling**.

Jeder ausgeschlossene Record steht mit allen Gründen in `data/garden/v82/selection.json`.

## 3. Neue Ausführungsevidenz

- **Veraltetes Register:** 162 Familien standen im v8-Register als „nicht ausgeführt“, obwohl seit 09.12. Ergebnisse vorliegen. Eingearbeitet ergibt das +5 verifiziert und +4 Widersprüche.
- **Neuausführung:** 113 priorisierte unvollständige Familien wurden mit dem aktuellen Runner neu ausgeführt, im unveränderten, isolierten Verifier (kein Netz, keine Capabilities, User-Namespaces). Ergebnis:
  - 11 neu verifiziert (Go 8, npm 3);
  - 3 per Vitest-Assertions verifiziert; festgehalten, aber laut bestehender Regel erst nach Prüfung gegen die Eigenschaft hochstufbar;
  - 2 widersprechen dem Label;
  - 97 bleiben unvollständig (meist nicht unterstützte Test-Runner und Go-Build-Fehler).
- **Gesamtstand:** 154 verifizierte Familien (vorher 135), 31 mit widersprechender Ausführung (vorher 25).
- **Nicht neu ausgeführt:** 212 Familien, meist PyPI mit fehlenden Binär-Wheels; ein Befehl erledigt das auf einem geeigneten Host.
- **Absicherung:** `collect` nimmt committete Evidenz nie zurück.

## 4. Pipeline

- **`sentinel.garden.v82.curate`:**
  - baut deterministisch und prüft den v8-Record-Vertrag selbst;
  - ersetzt ein committetes Manifest nicht stillschweigend;
  - `verify` und `materialize` arbeiten bytegenau;
  - auf dem GPU-Host: `bash scripts/garden_v8_aws.sh v82-curate`.
- **`sentinel.garden.v82.execution`:** eine Quelle der Wahrheit für Ausführungsevidenz, monoton und mit Wiederholung unfertiger Neuläufe.
- **SFT-Governance:**
  - Der kuratierte Export ist ein eigener governed Datensatz (`GARDEN_V82_TRAIN_APPROVED`).
  - Vor jedem Training rekonstruiert ein frisches Audit den Export und vergleicht die Zeilen.
  - Umgeschriebene Zeilen zählen als Garden-Inhalt; Kopien unter fremdem Manifest werden abgelehnt.
- **Kandidaten:**
  - `configs/sft/ornith15_9b_v82_detection_s1234.yaml`: 234 Schritte, etwa 1,0 GPU-h;
  - `configs/sft/ornith15_9b_v82_multitask_s1234.yaml`: 464 Schritte, etwa 2,1 GPU-h.
  - Das Rezept entspricht den Beta-2-Kandidaten. Beide bestehen `preflight --cpu`.
- **Vergleich:** Q-Stufen `sft-ornith-v82` und `sft-ornith-v82-multitask`. Sie vergleichen jeweils E2, den Beta-2-Kandidaten und den kuratierten Kandidaten in einer Laufzeit.

## 5. Verifikation

- Neue Tests `tests/test_garden_v82_curate.py`:
  - jede Regel an ihrem Defekt;
  - Hochstufung;
  - Duplikatauswahl;
  - Lebenszyklus;
  - die Identitäten, die das SFT-Gate prüft, gleich denen des SFT-Datensatzes;
  - das Gate selbst;
  - alle acht Review-Befunde.
- Q-Stufentest um die V8.2-Stufe erweitert.
- Unabhängige Code-Review (high): 8 Befunde, alle behoben und mit Regressionstest; ein Befund ist als bewusste Entscheidung dokumentiert.
- Der kuratierte Export und das V8.2-Ledger reproduzieren bytegleich; die SFT-Prüfung findet 0 Widersprüche, 0 Duplikate, 0 Leakage.
- Alle vier SFT-Readiness-Records reproduzieren: die zwei neuen und die zwei Beta-2-Records, Letztere unverändert.
- Testergebnisse:
  - SFT-, Q- und V8.2-Suites: 168 bestanden, 2 übersprungen; ohne Torch 141 bestanden.
  - Gesamtsuite lokal: 2.655 bestanden, 31 übersprungen, 1 fehlgeschlagen. Der Fehlschlag ist der bekannte Altfall `test_garden_v7_review_audit`, der von der lokalen Python-Version abhängt und in der CI grün ist.

## 6. Ehrliche Einordnung

- **Mehr Evidenz heißt nicht korrekte Labels.**
  - Kein Label wurde von einer unabhängigen Person geprüft.
  - Tier B ist Katalogabgleich, kein Beweis.
  - Die Semantik-Analysen bleiben generiert.
  - Korrigierte Zwillinge bleiben eigenschaftsbezogen.
- **Weniger Daten hat einen Preis:** halb so viele Schritte, weniger Breite (407 statt 887 Familien). Ob das Modell profitiert, entscheidet erst die Q-Stufe. Plausibel sind höhere Präzision und weniger Labelrauschen, aber auch geringerer Recall. Behauptet wird nichts davon.

## 7. Offene Entscheidungen

1. GPU-Training eines oder beider kuratierter Kandidaten. Zur Laufzeit zu setzen: `SENTINEL_SFT_TRAIN_APPROVED=1`, `GARDEN_V82_TRAIN_APPROVED=1` und `SENTINEL_SFT_DATA_BINDING=<Bindung aus data/sft/...>`.
2. Danach die vergleichende Evaluation (`SENTINEL_SFT_EVAL_APPROVED=1`).
3. Eine unabhängige menschliche Stichprobenprüfung. Sie ist der größte verbleibende Hebel für Labelqualität und lässt sich nicht automatisieren.
