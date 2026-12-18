# Quantum Sentinel Alpha — Ergebnisbericht v2.6: Garden-Datenerweiterung (Kandidat X1)

Stand: 17.12.2026. Ausgangsstand `12a1fbc`. Technische Details: [GARDEN_X1.md](GARDEN_X1.md). Quellenregister: `data/garden/x1/sources.json`.

## 1. Kurzfassung

- **Recherche:**
  - 26 Quellen neu oder erneut geprüft, zusätzlich zu den 36 Quellen von [GARDEN_V8_SOURCES.md](GARDEN_V8_SOURCES.md).
  - Lizenzen an fest gepinnten Commits direkt aus der LICENSE-Datei gelesen.
- **Übernommen:** zwei Quellen.
  - **SVEN** (ETH Zürich, CCS 2023): Python-Paare, die die Autoren einzeln von Hand geprüft haben.
  - **Go-Schwachstellendatenbank:** geprüfte Funktionsangaben des Go-Security-Teams.
- **Neu erworben:**
  - 312 SVEN-Paare (624 Detection-Records) im Review-Bereich.
  - Neue Stütz-Evidenz für 47 Go-Familien des kuratierten V8.2-Exports.
- **Freigabe:** **Kein einziger neuer Record ist trainingsfreigegeben.**
  - Jeder hat mindestens den Blocker „Quelle nicht vom Owner freigegeben“.
  - 305 der 312 Paare haben zusätzlich einen Rechte-Blocker.
- **Bestand:** Garden V8.2 (Baseline, r2, Ledger, Konfigurationen) ist unverändert und reproduziert byte-genau.
- Kein Training, keine bezahlte Infrastruktur, keine Veröffentlichung. PR #27 bleibt offen.

## 2. Recherchierte Quellen

| Entscheidung | Quellen |
| --- | --- |
| Übernommen | Go vulndb (geprüfte Symbole), SVEN (Python) |
| Zurückgestellt / nächster Kandidat | SafeCoder, CodeQL-Hilfebeispiele, SAP Project KB, Pysa-Tests, JsVul (erneut prüfen) |
| Abgelehnt | PySecDB, PyVul, CrossVul, VUDENC, VulnCode-DB, MITRE-CWE-Beispiele, OWASP Cheat Sheets, Sonar RSPEC, eslint-plugin-security, DVNA/DVPWA, BaxBench, CyberSecEval, SecLLMHolmes, CyberNative DPO |
| Nur Evaluation | Juice-Shop-Coding-Challenges, SecurityEval, CWEval, OpenSSF CVE Benchmark (unverändert) |
| Blockiert | GitHubs kuratierte `vulnerable_functions`: nur über die REST-API, die hier gesperrt ist |

**Gründe der Ablehnungen:**
- **PySecDB:** nur für nicht-kommerzielle Forschung, Zugang auf Anfrage, keine Weitergabe.
- **PyVul:** keine Lizenz.
- **CrossVul:** automatische Labels (etwa 51 % korrekt laut späterem Audit), Lizenz nicht bestätigt.
- **VUDENC:** Labels per Stichwortsuche in Commit-Nachrichten. SVEN nutzt den von Hand geprüften Teil davon.
- **MITRE-CWE-Beispiele:** zu wenige und meist Fragmente (Python 36 / 16, JavaScript 12 / 10, Go 5 / 2).
- **OWASP Cheat Sheets:** Share-Alike-Lizenz, Fließtext.
- **Sonar RSPEC:** Nutzungsbedingungen hier nicht erreichbar.
- **eslint-plugin-security:** nur API-Muster-Tests.
- **DVNA / DVPWA:** einzelne Apps mit Angriffsanleitungen.
- **BaxBench:** exploit-basiert.
- **CyberSecEval:** Llama-Lizenz.
- **SecLLMHolmes:** GPL-3.0.
- **CyberNative:** LLM-generiert.

**Grundsätzlich ausgeschlossen:** Exploit-Sammlungen (SecBench.js, CVE-Genie, CVE-Bench, BountyBench) und offensives Material.

## 3. Neu erworbene Records

**SVEN, 380 Python-Paare.** Vom Startbestand gehen ab:

| Grund | Paare |
| --- | ---: |
| Holdout-Repository (nie abgerufen) | 33 |
| Upstream nicht erreichbar | 11 |
| Repository oder Commit für Evaluation reserviert (v8-Evaluationsfamilien, ESS-Pilot, v8.1-Kohortenpools, Reservierung) | 10 |
| Funktion weicht im Upstream von SVENs Kopie ab | 5 |
| Funktionslänge außerhalb 3–150 Zeilen | 3 |
| Duplikat innerhalb von SVEN | 3 |
| Fast-Duplikat innerhalb von SVEN | 3 |

**Es bleiben 312 Paare = 624 Records** (Training 576, Validierung 48) aus 107 Repositories:
- Kein Repository liegt in beiden Splits.
- Kein Fast-Duplikat eines V8.2-Records.
- Format: v8-Exportvertrag, nur die Funktion. Die verwundbare Version ist `finding` mit SVENs CWE und den Zeilen, die der Fix ersetzt; die korrigierte Version ist `no_finding`.
- Den Code liest X1 aus dem Upstream-Commit neu; er muss mit SVENs Kopie übereinstimmen.

**„Zulässig“ im engeren Sinn:**
- 7 Paare stammen aus vom Owner freigegebenen Repositories mit passender Lizenzbindung. 2 davon sind zugleich Garden-v6-Kandidaten.
- Sie wären nach Freigabe der Quelle SVEN trainierbar. Alle übrigen brauchen zusätzlich eine Repository-Freigabe.

**Go vulndb:** keine neuen Records. Neue Evidenz für bestehende Records (Abschnitt 4).

**Kandidatenpool (gemessen, nicht gebaut):** geprüfte vulndb-Berichte mit Symbolen aus freigegebenen Train-Repositories:
- 107 Garden-v6-Kandidaten, die nie Familien wurden;
- 37 Fälle, die für Garden neu sind.

## 4. Evidenzstärke und Grenzen der Annotationen

| Evidenz | Ebene | Umfang |
| --- | --- | --- |
| SVEN: manuelle Kuratierung durch die Autoren, hier bis zum Upstream-Commit nachverfolgt | Record (Funktionspaar), Dritte | 312 Paare. Von einer Person **hier nicht** nachgeprüft; keine Übereinstimmungsrate zwischen Annotatoren berichtet |
| Go vulndb: geprüfte Symbole nennen die Zielfunktion | Familie, stützend | 47 Familien / 86 `finding`-Records; dazu 7 Familien mit abweichenden Symbolen (zur Prüfung, kein Widerspruch) |
| Ausführung | — | keine neue |
| Generierte Annotationen | — | keine erzeugt. Die Evidenzsätze sind Gardens Lokalisierungsvorlagen |

**Tiers:** Die Garden-Definitionen bleiben. SVEN-Records sind Tier C, weil weder Ausführung noch Mechanismus-Evidenz berechnet wurde. Ihre tatsächliche Evidenzebene steht getrennt im Review-Record.

**Warum vulndb nur stützt und nicht verifiziert:** Das Go-Werkzeug `vulnreport symbols` kann die vom Fix geänderten Funktionen vorschlagen. Das ist dieselbe Regel, mit der Garden lokalisiert. Unabhängig ist nur die menschliche Prüfung.

**Grenzen aus Stichproben:**
- Viele Repositories sind Übungs- oder Hobbyprojekte; 140 Paare haben gar keine Lizenzdatei.
- Mindestens ein Repository ist ein offensives Werkzeug (eine Funktion baut einen Backdoor-Befehl).
- Manche Labels sind diskutabel, z. B. `"... %i" % ID`: Die Integer-Formatierung verhindert eine Injection.

## 5. Lizenzstatus (SVEN, am Fix-Commit erkannt, keine Freigabe)

| Status | Paare |
| --- | ---: |
| Keine Lizenzdatei | 140 |
| Permissiv (Apache-2.0, MIT, BSD) | 131 |
| AGPL-3.0 | 28 |
| LGPL | 2 |
| Unklar | 1 |
| Freigegeben, aber Lizenzdatei am Commit weicht ab | 3 |
| Freigegeben mit passender Bindung | 7 |

**Lizenzen der Quellen selbst:**
- SVEN: MIT. Die Lizenz deckt die Zusammenstellung, nicht den Upstream-Code.
- vulndb: Daten CC-BY-4.0 (Namensnennung nötig).

## 6. Mögliche Duplikate und Kontamination

- **Gegen Garden:**
  - Kein Review-Paar teilt einen Fix-Commit mit einer Garden-Familie (Präfix-Abgleich, auch bei abgekürzten Hashes).
  - 7 Review-Paare sind Garden-v6-Kandidaten und als Blocker markiert.
  - 0 Fast-Duplikate (Jaccard ≥ 0,85) eines V8.2-Records.
- **Innerhalb von SVEN:** 3 exakte und 3 Fast-Duplikate ausgeschlossen.
- **Evaluation:**
  - Keine Kohorte, kein Holdout und keine versiegelte Datei wurde gelesen.
  - Holdout-Repositories werden nie abgerufen; Validierungs-Repositories bleiben Validierung.
  - Repositories und Commits, die für Evaluation reserviert sind, sind ausgeschlossen (10 Paare): v8-Evaluationsfamilien, ESS-Pilot, beide v8.1-Kohortenpools, Reservierung.
  - Diese Kennungen werden nur zum Ausschließen gelesen, wie bei der bestehenden v8.1-Aufnahme. Committet werden nur Zählungen.
- **Pretraining-Kontamination:** SVEN ist seit 2023 öffentlich; Foundation-Modelle könnten die Paare kennen. Das ist nicht messbar und wird nicht als Qualität gezählt.

## 7. Bestand gegen neu (Training, Python-Findings, gemessen)

| CWE | Kuratiert V8.2 | X1-Review (Train) |
| --- | ---: | ---: |
| CWE-89 SQL-Injection | 0 | 150 |
| CWE-78 OS-Command-Injection | 4 | 89 |
| CWE-79 XSS | 0 | 22 |
| CWE-22 Path Traversal | 35 | 27 |

Messbar ist: X1 schließt eine echte Abdeckungslücke für Python, insbesondere bei SQL-Injection.

Nicht messbar ist bisher, ob das Modell davon profitiert. Das ist eine Erwartung, kein Ergebnis.

## 8. Pipeline-Verbesserungen

Neues kleines Modul `sentinel/garden/x1`. Es nutzt vorhandene Bausteine statt eines Neubaus:
- Git-Quelle und Lizenzerkennung;
- Funktionsextraktion, Kommentar-Blanking, Shingles;
- Prompt- und Zielformat;
- Split-Politik und Vertragsprüfung.

Eigenschaften:
- gepinnte Quellen;
- deterministischer Build;
- `verify` vergleicht byte-genau;
- jede Ausschlussentscheidung mit Grund.

**Gate:** Das Review-Manifest zählt als Garden-Inhalt. Training darauf wird verweigert, solange es nicht governed und freigegeben ist.

**Defekte gefunden und behoben**, alle mit Regressionstest:
1. *(eigene Tests)* Ein Fix, der nur eine Kommentarzeile einfügt, galt als Code-Änderung.
2. *(unabhängiger Review)* Für Evaluation reservierte Repositories und Commits gelangten in den Review-Bereich, weil die v8.1-Kohortenpools nicht abgefragt wurden. Betroffen waren 10 Paare; sie sind jetzt ausgeschlossen.
3. *(unabhängiger Review)* Abgekürzte Fix-Hashes in Garden-Registern wurden nicht erkannt.
4. *(unabhängiger Review)* Eine Sperre durch den Owner ging verloren; das Paar erschien als offener Rechtefall.
5. *(unabhängiger Review)* Der vulndb-Abgleich war nicht exakt:
   - Methode und Funktion gleichen Namens wurden verwechselt.
   - Zurückgezogene Berichte zählten als Evidenz.
   - CVEs der Go-CNA wurden nicht indiziert.

   Keine aktuelle Familie war betroffen.
6. *(unabhängiger Review)* `verify` prüfte den privaten Review-Bereich nicht mit.
7. *(unabhängiger Review)* Ein abgebrochenes `acquire` ließ sich nicht wiederholen.

## 9. Verifikation und Tests

| Prüfung | Ergebnis |
| --- | --- |
| `python -m sentinel.garden.x1 verify` | byte-genau reproduziert |
| V8.2 Baseline / r2 / Ledger `verify` | byte-genau, unverändert |
| `tests/test_garden_x1.py` | 15 bestanden |
| Gesamte Testsuite (lokal) | 2.676 bestanden, 31 übersprungen. 1 fehlgeschlagen: der vorbestehende V7-Test `test_historical_review_package_stays_exactly_reproducible`, wie in v2.5; in CI grün |
| Zusätzlich | torch-freie Simulation (X1 + V8.2-Kuration) 39 bestanden; Python 3.11 kompiliert; unabhängiger Code-Review: 8 Befunde, alle behoben (Abschnitt 8) |
| CI auf `8d02179` | `test` (gesamte Suite) und `inference-cpu`: beide grün |

## 10. Verbleibende Blocker

1. **Owner:** SVEN als Quelle freigeben oder ablehnen, inklusive der Frage nach Hobby- und Offensiv-Repositories.
2. **Owner:** pro Repository entscheiden.
   - Für 140 Paare ohne Lizenzdatei gibt es keine Freigabe; die Standardregel ist Ablehnung.
   - Für die 30 AGPL-Paare bräuchte es eine schriftliche Begründung.
3. **Unabhängige menschliche Stichprobe** der SVEN-Labels. Empfehlung: 10 % stratifiziert nach CWE.
4. **Engineering:** symbolgeführte Lokalisierung, um den vulndb-Pool (107 + 37 Fälle) zu bauen.
5. GitHubs `vulnerable_functions` von einem Host mit API-Zugang prüfen.

## 11. Bereitschaft

- **Garden V8.2:** unverändert trainingsbereit, wie in v2.5 beschrieben.
- **X1:**
  - Review-bereit, nicht trainingsbereit.
  - Die Daten sind vertragskonform, reproduzierbar und rückverfolgbar.
  - Ohne Owner-Entscheidungen (Quelle, Repositories, Stichprobe) wird kein Record trainierbar.
  - Realistisch zuerst trainierbar wären die 7 Paare aus freigegebenen Repositories, nach Freigabe der Quelle.
