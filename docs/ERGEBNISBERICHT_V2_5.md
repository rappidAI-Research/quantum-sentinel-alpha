# Quantum Sentinel Alpha — Ergebnisbericht v2.5: Garden V8.2, finaler Qualitäts- und Evidenz-Pass

Stand: 16.12.2026. Ausgangsstand `246451c`. Technische Details: [GARDEN_V82.md § 14](GARDEN_V82.md).

## 1. Kurzfassung

- **Baseline:** Der kuratierte V8.2-Export ist unverändert und reproduziert byte-genau. Das gilt auch für beide SFT-Konfigurationen und ihre Readiness-Records.
- **Keine zusätzlichen Records:**
  - Es gibt keine Verifikation auf Record-Ebene.
  - Unabhängige Evidenz, die übersehen worden wäre, existiert nicht.
  - Die Ausführungsevidenz belegt jeweils den Fix einer Familie, nicht das einzelne Record.
- **Ein Pipeline-Defekt** ist behoben und mit einem Regressionstest abgesichert. Außerdem werden zwei Eingabedateien jetzt strikt gelesen (Härtung ohne Wirkung auf die Daten).
- **Kandidat r2:**
  - Inhalt: dieselben 4.013 Records, aber ohne die Übertragung der Familienevidenz ins Record-Feld `tier`.
  - Wirkung: korrigiert eine Überbehauptung in den Metadaten und einen Widerspruch in 112 Records.
  - Die Trainingstokens sind byte-identisch zur Baseline.
  - Übernahme: Owner-Entscheidung.
- **Dokumentation:** Die Formulierung „ausführungsverifizierte Labels“ in v2.4, STATUS und GARDEN_V82 ist auf Familien-/Fix-Ebene korrigiert.
- Kein GPU-Job, keine bezahlte Infrastruktur, keine Veröffentlichung. PR #27 bleibt offen.

## 2. Vorher und nachher

| | Baseline (`garden-v82-curation-1`) | Kandidat r2 (`garden-v82-curation-2`) |
| --- | ---: | ---: |
| Trainings-Records (Detection + Semantik) | 3.710 (1.864 + 1.846) | 3.710, dieselben IDs |
| Validierungs-Records | 303 | 303, dieselben IDs |
| Familien / Repositories (Train) | 407 / 313 | 407 / 313 |
| Record-Tier A / B / C (Train-Detection) | 588 / 1.276 / 0 | 482 / 1.336 / 46 |
| Fix der Familie ausführungsverifiziert (Train-Detection) | 588 | 588 |
| Direkt auf Record-Ebene verifiziert | 0 | 0 |
| Duplikate, Konflikte, Widersprüche | 0 | 0 |
| Ausschlussgründe, Verteilung | — | identisch |
| Zeilen byte-identisch zu V8.1 | 3.787 von 4.013 | 4.011 von 4.013 |
| Records, deren Text „Tier B/C“ sagt, während das Record „A“ sagt | 112 | **0** |
| Trainingstokens (`encoding_sha256`), Schritte, Label-Token | Readiness | **identisch** |

Die 46 Tier-C-Records in r2 bleiben drin, weil der Fix ihrer Familie inzwischen durch Testausführung belegt ist. `selection.json` vermerkt das auf Familienebene.

## 3. Neue Evidenz

Es gibt keine neue Evidenz. Geprüft wurde die vorhandene, getrennt nach Ebene (Train-Detection):

| Ebene | Records |
| --- | ---: |
| Direkte Verifikation auf Record-Ebene | 0 |
| Fix der Familie durch Testausführung belegt | 588 (davon 140 `abstain`) |
| Fix belegt über passende Vitest-Assertions, Prüfung gegen die Eigenschaft offen | 5 |
| Nur statische Mechanismus-Evidenz (Tier B) | 1.271 |
| Unbelegte Annahme: `abstain` beruht auf der Konstruktion (unveränderter Aufrufer) | alle 416 `abstain` |

**Indirekte Stütze** in den 141 behaltenen Familien mit verifiziertem Ergebnis (eine davon mit offener Prüfung). Nähe ist ein Indiz und bindet den Test nicht an das Record.

| Art | Familien |
| --- | ---: |
| PatchEval-PoC für genau diese CVE | 39 |
| Upstream-Test im Verzeichnis der Zieldatei | 63 |
| … davon nennt der Test die Zielfunktion | 30 |
| Upstream-Test in einem anderen Verzeichnis | 39 |
| … davon nennt der Test die Zielfunktion | 3 |

**Zuordnungen geprüft:**
- Familie, Repository und Fix-Commit stimmen bei allen Outcome-Dateien mit dem Register überein: 0 Abweichungen.
- Der geteilte Commit `mde/ejs 49264e0` überträgt keine Evidenz. Die PatchEval-Familie ist durch ihre eigene CVE belegt; die andere Familie ist unvollständig, Tier C und ausgeschlossen.
- `tier_a.json` ist gegenüber den Outcome-Dateien in 16 Familien veraltet (8 davon behalten). Die Datei ist kein Kurationsinput; `execution.json` trägt bereits den neuesten Stand. Sie bleibt als historischer Record unverändert.

## 4. Zusätzlich zulässige Records

**0.** Das ist ein zulässiges Ergebnis.

Kein Record wird hochgestuft, nur weil seine Familie verifiziert ist. Folgendes ist keine unabhängige Evidenz:
- der KI-Review (automatisierte Bewertung);
- der V6-Human-Review (nie durchgeführt);
- die eigenschaftsbezogenen Hard Negatives (bewusst ausgeschlossen);
- die Vitest-Treffer (Prüfung offen).

## 5. Grenzen der Annotationen

- Alle Analysen sind generiert, keine ist verifiziert. Kein Label ist unabhängig von Menschen geprüft.
- **Mechanisch geprüft:**
  - 5.229 von 5.229 zitierten Codezeilen stehen im Code des Records.
  - 19.494 Zeilenverweise liegen alle im gültigen Bereich.
  - 0 Strukturfehler.
- Fehlend: 21 leere Analysen, ausgeschlossen. Nicht belegte Inhalte waren mechanisch nicht nachweisbar; inhaltliche Richtigkeit ist damit nicht gezeigt.
- In der Baseline nennen 112 Semantik-Records im Text „Evidenz-Tier B/C“, während das Record A sagt. In r2 gibt es diesen Widerspruch nicht.
- Ein korrigierter Zwilling bleibt `no_finding` für die Eigenschaft seines Advisories, während der Prompt nach jeder Schwäche fragt. Sichtbare Konflikte (identischer oder fast identischer Code) sind entfernt, andere nicht.

## 6. Behobene Pipeline-Defekte

1. **Quarantäne an der falschen Datei.**
   - Defekt: Das V8.2-Ledger wandte Quarantäne-Zeilennummern unabhängig davon an, an welche Trainingsdatei sie gebunden sind.
   - Folge: Auf dem kuratierten Export (andere Zeilennummern) wurden 3 Records fälschlich als quarantiniert und 3 als strittig markiert. Das committete Ledger war nicht betroffen.
   - Behebung: Es gelten nur Quarantänen, deren `train_sha256` zur geprüften Datei passt.
   - Test: `test_a_quarantine_bound_to_another_train_file_marks_nothing`.
2. **Härtung: Kurationsinputs strikt gelesen.**
   - Betrifft: `execution.json` und die CWE-Hierarchie.
   - Verhalten: Doppelte Schlüssel und NaN werden abgelehnt (`CurationError`).
   - Vorher: Ein doppelter Schlüssel behielt still seinen letzten Wert. Die committeten Dateien betraf das nicht.
   - Test: `test_curation_inputs_must_be_strict_json`.

**Ohne Defekt geprüft:**
- Datenbilanz: 8.824 = 4.013 behalten + 4.811 ausgeschlossen, jeder Ausschluss mit Grund, keine Split-Wechsel, alle Zeilen-Hashes korrekt.
- Split-Trennung: 0 Familien und 0 Repositories in beiden Splits.
- Byte-genaue Rekonstruktion.
- Tokenisierung: 0 Überlängen.
- Readiness, Governance-Gate.

Das Gate verwaltet jetzt beide kuratierten Profile mit derselben Freigabe und einem eigenen Audit je Profil.

## 7. Test- und Reproduzierbarkeitsergebnisse

| Prüfung | Ergebnis |
| --- | --- |
| Gesamte Testsuite (lokal) | 2.661 bestanden, 31 übersprungen (Tokenizer-Dateien des CI-Jobs `inference-cpu`, Docker, nicht materialisierte Altdaten), 1 fehlgeschlagen: `test_historical_review_package_stays_exactly_reproducible`. Vorbestehend: Er schlägt lokal auch auf dem unveränderten `246451c` in einem sauberen Checkout fehl und betrifft den V7-Review, nicht V8.2 |
| Relevante Suiten ohne torch (simuliert) | 95 bestanden |
| Kompilierung unter Python 3.11 | ok |
| `python -m sentinel.garden.v82 verify` (Ledger) | byte-genau reproduziert (6 Dateien) |
| `curate verify` (Baseline) / `curate verify --profile r2` | beide byte-genau |
| Readiness beider V8.2-Konfigurationen neu berechnet | identisch mit den committeten Records |
| r2 gegen die Baseline: `encoding_sha256`, Schritte, Label-Token (Detection und Multi-Task) | identisch |
| CPU-Preflight beider Konfigurationen (nach dem Commit) | Daten, Governance, Git, Tokenizer, Readiness, Budget ok; Ergebnis `blocked` nur wegen der fehlenden Owner-Freigaben |
| Zweiter unabhängiger Code-Review (Stufe high) | keine wichtigen Befunde |
| CI auf `07f6352` | `test` (gesamte Suite, dort auch der lokal fehlschlagende V7-Test) und `inference-cpu`: beide grün |

**Nicht durchgeführt:**
- GPU-Checks und Training (nicht freigegeben).
- Neue Verifier-Läufe. Docker ist auf diesem Host aus; neue Ausführungen waren auch nicht Teil des Auftrags.

## 8. Verworfene Änderungen und warum

- **Hochstufen von Records, deren Familie verifiziert ist:** Das widerspricht der Regel des Auftrags und ist keine Record-Evidenz.
- **Asymmetrische Auflösung der Fast-Duplikat-Konflikte (Jaccard ≥ 0,7):** Welche Seite recht hat, entscheidet nur ein Review pro Paar. Die Fälle bleiben mit Gründen ausgeschlossen.
- **Eigene r2-Trainingsarme (Konfigurationen, Q-Stufen):** Bei identischen Tokens wären sie Kopien der Baseline-Arme.
- **Änderung der Baseline oder der Konfigurationen:** Der Auftrag verlangt ihren Erhalt; r2 bleibt ein getrennter Kandidat.
- **`tier_a.json` nachziehen:** Die Datei ist ein historischer Record ohne Wirkung auf die Kuration.

## 9. Risiken

- **Evidenzstärke:** 68 % der Train-Detection-Records stützen sich nur auf statische Mechanismus-Evidenz. Die Ausführungsevidenz belegt Fixes, nicht einzelne Records.
- **Verteilungsverschiebung:**
  - Go steigt von 32 % auf 37 %, JavaScript fällt von 21 % auf 18 %.
  - Der PatchEval-Anteil verdoppelt sich (4 % → 8 %).
  - 127 statt 166 CWEs.
  - Die Validierung ist klein (153 Detection-Records, 33 Familien).
- **Nutzen offen:** Ob die Kuration das Modell verbessert, ist ungemessen. Der Vergleich gegen E2 Step 200 (Referenz) ist explorativ auf der wiederverwendeten Entwicklungskohorte.
- **Metadaten:** Wer `tier` in der Baseline liest, überschätzt die Record-Evidenz. r2 oder `selection.json` vermeiden das.

## 10. Bereitschaft

- **Daten:** Die Baseline ist unverändert, reproduzierbar und für Training vorbereitet. r2 ist als metadatenkorrekter Kandidat bereit und gleichwertig fürs Training.
- **Pipeline:** Tests grün, Reproduktion byte-genau, keine offenen Befunde aus dem unabhängigen Review.
- **Training:** Nicht gestartet. Es braucht die Freigaben `SENTINEL_SFT_TRAIN_APPROVED=1`, `GARDEN_V82_TRAIN_APPROVED=1` und `SENTINEL_SFT_DATA_BINDING`, gesetzt zur Laufzeit durch den Owner.
- **Offene Owner-Entscheidung:** r2 als Referenz-Record übernehmen (keine Trainingswirkung) oder bei der Baseline bleiben.
