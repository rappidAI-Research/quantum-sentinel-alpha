# Quantum Sentinel Alpha — Ergebnisbericht v2.11: AP-1 bis AP-3

Stand: 18.12.2026. Ausgangsstand `d1e2086`. Technische Details: [GARDEN_V82_AP123.md](GARDEN_V82_AP123.md).

## 1. Kurzfassung

- **Alle drei Arbeitspakete sind umgesetzt und getestet.** Der laufende AWS-Kandidat ist unberührt, ebenso jede gesperrte Datei (`git diff d1e2086..HEAD` ist für sie leer).
- **Nicht gemacht, gemäß Stopp-Punkt:** kein GPU-Lauf, kein Export v5, keine Änderung an `sentinel/sft/dataset.py`.
- **Die wichtigsten neuen Erkenntnisse:**
  1. Die 26 „sauberen“ PatchEval-Familien sind sauber in Bezug auf Evaluationsdaten, rechtlich aber nicht ohne Weiteres freigebbar. Am Fix-Commit sind nur 11 permissiv lizenziert, 9 sind AGPL, 5 haben gar keine Lizenzdatei.
  2. Die 10 gesperrten PatchEval-Familien treffen die Kohorten nicht über CVE oder Commit, sondern nur über das Repository. Dieselbe Regel würde 64 bestehende Trainingsfamilien betreffen; die strengere Regel gilt deshalb nur für neue Daten.
  3. Der neue 3-Zustands-Harness reproduziert die meisten bisherigen Tier-A-Fälle und hat bisher 0 falsche Beförderungen. Er deckt aber auch Lücken des alten Harness auf (Abschnitt 4).

## 2. AP-1: Faire Auswertung des laufenden Kandidaten gegen E2

| Was | Wofür |
| --- | --- |
| Q-Stufe `sft-ornith-v82-detection-repair-vs-e2` | Kandidat gegen E2 Step 200, ohne die semantischen Vergleichsarme; die 4-Arm-Stufe bleibt unverändert |
| `python -m sentinel.sft sweep-validation` | Kurve über alle Checkpoints, **nur** auf Validation (andere Splits werden abgelehnt); reine Beobachtung, keine Checkpoint-Auswahl |
| `python -m sentinel.eval.q_diagnostics` | Repository-Cluster-Bootstrap; McNemar und DeLong als i.i.d.-Gegenprobe; 5-Wege-Fehlerdiagnose; automatische Einstufung nach den festen Schwellen |

Die Stufe prüft vor dem Lauf nur lesend, ob der Adapter zum Binding `4395655…` und zur Config `6f1855f0…` gehört.

**Auf dem AWS-Host, nach Trainingsende:**

```bash
SENTINEL_SFT_EVAL_APPROVED=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv/bin/python -m sentinel.eval.q eval --stage sft-ornith-v82-detection-repair-vs-e2
```

```bash
SENTINEL_SFT_EVAL_APPROVED=1 HF_HUB_OFFLINE=1 .venv/bin/python -m sentinel.sft sweep-validation configs/sft/ornith15_9b_v82_detection_repair_s1234.yaml
```

```bash
.venv/bin/python -m sentinel.eval.q_diagnostics runs/q/eval/sft-ornith-v82-detection-repair-vs-e2/q_results.json --train-selection data/garden/v82/r5/selection.json --validation-sweep runs/sft/qsa-sft-ornith15-9b-v82-detection-repair-s1234/validation_sweep.json --tier-b-audit data/garden/v82/tier_b_audit_v2.json --out runs/q/eval/sft-ornith-v82-detection-repair-vs-e2/diagnostics.json
```

## 3. AP-2: Tier-B-Audit v2 und blinde Stichprobe

**Tier-B-Audit v2** (gegen `execution_v2.json`; v1 bleibt byte-genau erhalten):

| | Übereinstimmung mit Ausführung | 95 %-Intervall |
| --- | ---: | --- |
| Tier B | 17/30 | 39–73 % |
| Tier C | 16/34 | 32–63 % |

- Die 3 von dir akzeptierten Vitest-Fälle und die noch offenen sind getrennt ausgewiesen.
- **Wichtig:** Nur 30 der 349 Tier-B-Familien (8,6 %) können überhaupt Gold sein. Die Ausführungsstichprobe ist also nicht zufällig.

**Blinde Stichprobe:** 120 der 280 Trainingsfamilien mit rein statischer Evidenz (1.271 der 1.965 Detection-Zeilen).
- Geschichtet nach Herkunft × Sprache, mit festem Seed.
- Darunter 66 Familien ohne Regressionstest und 54 mit unfertigem Lauf.
- Alle 428 Trainingsfamilien haben **0 Treffer** in den 16 Evaluations- und Kohorten-Buckets.

| Datei | Wo | Inhalt |
| --- | --- | --- |
| Blindpaket | `runs/garden_v82/human_audit/audit_blind_packet.jsonl` (privat, nicht committet) | Code ohne Tier, Mechanismus oder Labels |
| Schlüssel | `runs/garden_v82/human_audit/audit_key_private.json` (privat) | ordnet jedes Item seiner Familie zu |
| Manifest | `data/garden/v82/human_audit/sample_manifest.json` (committet) | nur Zahlen und Hashes, reproduzierbar |

**Auswertung**, sobald zwei unabhängige Reviewer fertig sind:

```bash
.venv/bin/python -m sentinel.garden.v82.human_audit score --reviewer-a A.jsonl --reviewer-b B.jsonl --key runs/garden_v82/human_audit/audit_key_private.json --out runs/garden_v82/human_audit/score.json
```

Sie liefert Cohen-κ, die gewichtete Labelkorrektheit (Horvitz-Thompson) und Intervalle je Stratum. Der Probelauf mit zwei synthetischen Test-Reviews lief fehlerfrei; seine Zahlen sind bedeutungslos und nicht committet.

## 4. AP-3: Rechte, vulndb, Harness Revision 5, ausführbare Repair-Evaluation

**Rechte-Backlog** (`data/garden/v82/rights_backlog_v1.json`, Vorlage zum Unterschreiben daneben):

| Gruppe | Familien | Bewertung |
| --- | ---: | --- |
| Lizenz-SHA-Repin (celery, mathjs, notebook) | 3 | einfach: Repo bereits freigegeben |
| Neues Repo, Owner-Prüfung | 26 (23 Repos) | 11 permissiv, **9 AGPL, 1 LGPL, 5 ohne Lizenzdatei** |
| Nur Validierung | 4 | nie Training |
| Gesperrt + C1-Lock | 10 | Repository-Überschneidung mit temporaler Kohorte (7) oder Quarantäne (3) |
| Sekundär: Tier-B-Repins | 11 | 7 entscheidbar, 4 gesperrt |

Die Approval-Dateien sind nur gelesen. Ohne deine Unterschrift ändert sich nichts.

**vulndb-Kandidaten** (`data/garden/x1/vulndb_candidates.json`): 483 noch nicht gebaute REVIEWED-Reports mit Symbolen und Fix-Commit.

| Route | Anzahl |
| --- | ---: |
| Trainingskandidat, Rechte offen | 96 (davon 74 in bereits freigegebenen Repos) |
| Fix nach dem Cutoff → nur Eval/Quarantäne | 74 |
| Holdout-/Validierungs-Bucket (nie geholt) | 117 |
| Gesperrt | 59 |
| Wartet auf deine Reservierungs-Entscheidung | 136 |
| Commit nicht abrufbar | 1 |

Abweichung vom Auftrag bei `GO-2026-7125` (spicedb): Der Fix liegt vor dem Cutoff, nach dem Commit-Datum am 19.06.2026 (der Auftrag nennt den 29.06.). Das Repo steht aber in der vorgeschlagenen v2-Reservierung. Die ist noch nicht übernommen, also entscheidest du.

**Harness Revision 5** (`garden-v8-regress-runners-5`):
- **Drei Zustände:** Base (Parent pur), Base+Tests (Parent plus Fix-Tests), Gold+Tests (Fix plus dieselben Tests).
- **Bewertung:** aus maschinenlesbaren Berichten (JUnit, `go test -json`, Jest-, Vitest-, Mocha-JSON), nie aus einem Output-Tail.
- **Nie Tier A:** Import-, Syntax- oder API-Fehler, 0 gesammelte Tests, übersprungene Ziel-Tests, veraltete Build-Artefakte, unlesbare Berichte.
- **Profile:**
  - Python 3.9–3.12, per Digest gepinnt und nach `requires-python` gewählt;
  - Go-Toolchain offline;
  - CGO explizit statt stillem Skip;
  - npm/pnpm/yarn nach Lockfile;
  - isolierte Build-Phase für veraltete `dist/`-Einstiegspunkte.

**Pilot** (`data/garden/v82/execution_v3_pilot.json`): siehe Abschnitt 5.

**Ausführbare Repair-Evaluation** (`sentinel/eval/patch_exec.py`):
- zwei getrennte Modi; im End-to-End-Modus ist die Hauptmetrik `resolved / N_admitted`;
- Anti-Tampering vor jeder Ausführung;
- acht Status-Codes;
- getestet auf einem Fixture-Set in Go, Python, JavaScript und TypeScript.

## 5. Pilot Revision 5

In der verfügbaren Zeit liefen 47 von 159 Familien. Der Lauf ist fortsetzbar; fertige Familien werden übersprungen.

| | Gelaufen | Ergebnis |
| --- | ---: | --- |
| Referenzen (in v2 verifiziert) | 36 von 117 | **29 reproduziert** (Go 13/15, npm 12/17, PyPI 4/4), 7 nicht reproduziert |
| Negativkontrollen (in v2 abgewiesen) | 11 von 42 | 10 zurückgehalten, 1 befördert mit offener Prüfung, **0 falsche Beförderungen** |

**Die 7 nicht reproduzierten Referenzen:**
- 3× Installation gescheitert, bei npm; darunter die von der Netzwerk-Policy blockierte Git-Abhängigkeit.
- 3× kein strukturierter Bericht: die Runner `tape` und `node --test` sowie ein Go-Fall.
- 1× Collection-Fehler auf dem Fix (Go).

Revision 5 wertet sie als „incomplete“, nie als Widerspruch zum Label.

**Die beförderte Negativkontrolle** ist algoliasearch-helper (CVE-2021-23433, Prototype Pollution).
- Der Test des Fixes, „does not pollute the prototype“, scheitert vorher an einer Assertion und läuft nachher durch.
- Alle anderen Tests sind in allen drei Zuständen grün.
- v2 hatte den Fall nur wegen seiner Output-Tail-Heuristik abgewiesen.

Er steht als „Prüfung offen“ in der Liste und gelangt in keine Daten.

**Einordnung:** Der strengere Vertrag reproduziert gut vier Fünftel der bisherigen Tier-A-Fälle, die er prüfen konnte. Er befördert nichts, was nicht an einer Assertion scheitert. Die Ausfälle liegen an Infrastruktur oder fehlenden Reportern, nicht an der Logik.

## 5a. Prüfungen

| Prüfung | Ergebnis |
| --- | --- |
| Gesamte Suite (lokal) | 2.760 bestanden, 31 übersprungen; ausgenommen der vorbestehende V7-Test (lokal rot, in CI grün) |
| AP-1-Suiten (`test_q`, `test_q_diagnostics`, `test_sft_*`) | grün |
| AP-2 (`tier_b_audit` v1/v2 `verify`, Stichproben-Manifest `--verify`) | byte-genau reproduzierbar |
| AP-3 (`rights_backlog verify`, `vulndb_candidates verify`, Revision-5- und `patch_exec`-Tests) | grün bzw. reproduzierbar |
| Gesperrte Dateien seit `d1e2086` | unverändert |

## 6. Was nicht erreicht ist, ehrlich

- **Python-sdist-Builds in Phase 2:** nicht implementiert. Pakete ohne Binary-Wheel bleiben `wheel_download_failed`.
- **pnpm/yarn-Builds:** nicht implementiert. Git-Abhängigkeiten über `codeload.github.com` sind in dieser Umgebung blockiert.
- **Pilot-Abdeckung:** Er umfasst nicht alle 159 Familien. Wie viele gelaufen sind, steht in Abschnitt 5. Ein Pilot über alle braucht etwa 6–7 Stunden. Fortsetzen geht mit `python -m sentinel.garden.v82.execution_v3 run`; schon gelaufene Familien werden übersprungen.
- **PatchEval-Familien (41):** Sie laufen in PatchEvals eigenen Images und liegen außerhalb dieses Harness.

## 7. Verbindlicher Stopp-Punkt (deine Entscheidungen)

Bevor ein neuer GPU-Lauf, ein Export v5 oder Gewichte in `dataset.py` kommen, brauchst du alle vier Grundlagen:
1. 2-Arm-Q-Evaluation, Diagnose und Sweep des laufenden Kandidaten (Befehle in Abschnitt 2).
2. Blindes Tier-B-Audit mit zwei unabhängigen Reviewern.
3. Unterschriebene Rechte-Entscheidung zu Backlog und vulndb-Kandidaten, plus die gemessene Pilot-Ausbeute.
4. Eine präregistrierte Einzel-Hypothese für das nächste Experiment.
