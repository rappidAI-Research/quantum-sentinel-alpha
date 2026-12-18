# Quantum Sentinel Alpha — Ergebnisbericht v1.8

> Historischer Stand. Die Projektion und Ausführungsempfehlungen wurden durch [Ergebnisbericht v1.9](ERGEBNISBERICHT_V1_9.md) und [Übergabe v2.13](HANDOFF_V2_13.md) ersetzt.

Stand: 2026-12-12. Nachfolger von Ergebnisbericht v1.7, der unverändert bleibt.

**Geltungsbereich.** Diese Runde lief nur auf CPU, plus Docker-Sandbox für die Upstream-Tests. Kein Modell wurde trainiert oder evaluiert, der geschützte Holdout wurde nicht gelesen und die Bestätigungskohorte nicht materialisiert. `Garden-V8-Final-Results.json` lag weiterhin nicht vor, und die Einzelfall-Artefakte liegen nur auf AWS.

## 1. C1/C2-Kohorten (docs/GARDEN_V81_DATASET.md § 5)

| | C1 Kalibrierung | C1 Bestätigung | C2 Kalibrierung | C2 Bestätigung |
| --- | ---: | ---: | ---: | ---: |
| Pool-Advisories | 87 | 176 | 214 | 529 |
| Repository ohne Owner-Freigabe (nie abgerufen) | 85 | 166 | 136 | 307 |
| Repository vom Owner gesperrt | 0 | 0 | 12 | 47 |
| Fix vor dem Cutoff (C2-Regel) | – | – | 18 | 41 |
| **Gebaute Familien** | **2** | **2** | **20** | **60** |

**Was gespeichert wird:**
- Die Bestätigungsseite ist nur gezählt und per SHA-256 festgeschrieben.
- Es gibt keine Datei mit Bestätigungsinhalten, keinen Cache und keine Quellbäume.
- Keine Kennung eines Bestätigungsmitglieds ist committet. Das ist am echten Build geprüft.

**Prüfbefund:** Drei GHSA-Advisories stehen unter zwei Ökosystemen mit verschiedenen Rollen im Pool. Die Deduplizierung pro Advisory behält jeweils genau eine Familie.

## 2. Power (A2, Repository-Cluster)

| Bestätigungskohorte | Familien | MDE (ICC 0) | MDE (ICC 0,1) |
| --- | ---: | ---: | ---: |
| gebaut | 62 | 0,080 | 0,093 |
| hochgerechnet: zusätzlich alle sauberen Repositories des Kohorten-Pakets | ca. 122 | 0,057 | 0,064 |
| hochgerechnet: zusätzlich alle Repositories mit Lizenzdatei | ca. 170 | 0,048 | 0,056 |

Der vorregistrierte Zielwert +0,03 braucht etwa 550–600 Familien. **H1 ist nach der Regel in § 5 der Preregistrierung „underpowered“**, und der Studienplan bleibt ungefroren.

## 3. Tier A der neuen Beta-2-Familien (docs/GARDEN_V81_DATASET.md § 3d)

| Ökosystem | Familien | verifiziert | kein Regressionstest im Fix | unvollständig | strittig |
| --- | ---: | ---: | ---: | ---: | ---: |
| Go | 76 | 14 | 38 | 22 | 2 |
| npm | 36 | 2 | 5 | 28 | 1 |
| PyPI | 54 | 0 | 21 | 31 | 2 |

**Ergebnis:** 16 Tier-A-Familien und damit 16 ausführungsverifizierte Negative (die korrigierten Zwillinge). Das liegt im Rahmen der historischen v8-Ausbeute. Der Export bleibt unverändert: Kein v8.1-Rezept liest den Tier, ein Einbau würde nur Metadaten ändern.

## 4. Kohorten-Rechte

`data/garden/v81/rights/COHORT_REVIEW_PACKAGE.md` umfasst 247 Repositories ohne Entscheidung mit 694 Advisories:

| Gruppe | Repositories | Advisories |
| --- | ---: | ---: |
| sauber | 186 | 378 |
| Copyleft | 28 | 151 |
| Lizenzdatei ändert sich zwischen Fix-Commits | 15 | 185 |
| nicht erkannte Lizenz | 12 | 41 |
| ohne Lizenzdatei | 10 | 42 |

Es ist keine Entscheidung eingetragen.

## 5. Infrastruktur (CPU-verifiziert, GPU-Validierung offen)

- **Smoke-Modus:**
  - 2 Schritte pro Foundation, mit eigener Freigabe, eigenem Verzeichnis und eigener Bindung;
  - Kill per SIGKILL und Wiederaufnahme, Adapter-Vergleich, Dtype-Protokoll;
  - Reproduktion von 10 ESS-Scores.
- **Evaluation:**
  - Kalibrierung und Bestätigung als Fallmengen;
  - die Bestätigung nur für die Arme des eingefrorenen Plans, geprüft gegen den gebundenen Build;
  - D1-Bericht mit Repository-Cluster-Intervall.
- **Training:** D1-Arme starten nur unter dem eingefrorenen Studienplan. Das prüfen der Preflight (kritisch) und das Trainings-Kommando.
- **Audit-Funde, behoben:**
  - Der Preflight-Kohortencheck las eine nie erzeugte Datei.
  - Der Governance-Gate hätte unbekannte Entscheidungswerte als Freigabe behandelt.
  - Der Kohorten-Build hätte committete Dateien vor seinen Prüfungen geschrieben.
  - Dem Tier-A-Lauf fehlte die Cache-Hygiene (14-GB-Modulcache).

## 6. Bewertung

Die Infrastruktur ist bereit, die Messbarkeit nicht. Mit den versiegelten öffentlichen Pools lässt sich der vorregistrierte Dateneffekt von +0,03 nicht unabhängig bestätigen, auch nicht bei voller Rechtefreigabe. Das ist ein belastbares Ergebnis dieser Runde: Es verhindert einen GPU-Lauf, dessen Ausgang praktisch feststeht.
