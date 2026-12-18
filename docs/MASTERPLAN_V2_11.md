# Quantum Sentinel Alpha — Gesamtmasterplan v2.11

Stand: 2026-12-12. Nachfolger von Masterplan v2.10, der unverändert bleibt.

## Änderungen gegenüber v2.10

- **Korrektur:** v2.10 § 2 sagte „Docker fehlt in der Arbeitsumgebung“. Das war falsch. Docker ist vorhanden, der Daemon lief nur nicht. Die Tier-A-Untersuchung ist inzwischen gelaufen (§ 2).
- **A2 ist in Kraft** (Owner-Freigabe): höchstens 12 Familien pro Repository und Kohorte; das primäre D1-Intervall ist der Repository-Cluster-Bootstrap.
- **Neue Messung:** Die C1/C2-Bestätigungskohorte ist mit den versiegelten Pools zu klein für D1 (§ 3).
- **Die Reihenfolge der Stufen ändert sich** (§ 4).

## 1. Mission (unverändert)

Eine erhebliche, messbare und generalisierbare Verbesserung von Quantum Sentinel Alpha als Security-Sprachmodell für Python, JavaScript, TypeScript und Go. Infrastruktur oder kosmetische Metrikgewinne zählen nicht als Erfolg.

## 2. Was seit v2.10 gemessen ist

1. **Kohorten-Build (A2).** Gebaut werden nur Repositories mit Owner-Freigabe. Ergebnis:
   - 62 Bestätigungsfamilien: C1 2, C2 60 aus 24 Repositories;
   - 22 Kalibrierungsfamilien.
2. **Power** mit den echten Clustergrößen. Die nachweisbare Mindestdifferenz (MDE) liegt heute bei 0,080, bei einer Korrelation von 0,1 innerhalb eines Repositories bei 0,093. Selbst wenn alle Kohorten-Repositories mit Lizenzdatei freigegeben würden, wären es nur etwa 170 Familien (MDE etwa 0,05–0,056). Für +0,03 wären 550–600 Familien nötig.
3. **Ausbeute der Kohorten:** 37 %. Sie liegt unter der Trainings-Intake, vor allem weil C2 einen Fix-Commit nach dem Cutoff verlangt.
4. **Tier A für die 166 neuen Beta-2-Familien:** 16 sind ausführungsverifiziert (Go 14, npm 2, PyPI 0). Das ergibt 16 ausführungsverifizierte Negative. Der Export bleibt unverändert, weil die v8.1-Rezepte den Tier nicht lesen.
5. **Infrastruktur:**
   - Smoke-Modus für beide Foundations;
   - Evaluations-Einstieg für die Kohorten;
   - D1-Auswertung mit A2;
   - D1-Arme trainieren nur unter einem eingefrorenen Studienplan.

## 3. Strategische Konsequenz

**D1 ist wie vorregistriert nicht durchführbar.** Die Preregistrierung erklärt H1 unter 280 gebauten Familien für „underpowered“ (§ 5). Das trifft zu. Der Studienplan bleibt deshalb ungefroren, und es wird keine GPU für D1 eingesetzt.

Mit 23 % mehr Trainingsfamilien ist ein Effekt von ≥ 0,05 Cross-pair AUC unwahrscheinlich. Ein jetzt gestartetes D1 würde fast sicher „inconclusive“ enden und die einmal nutzbare Bestätigungskohorte verbrauchen.

## 4. Stufen (neu geordnet)

| Stufe | Inhalt | Ressourcen | Freigabe |
| --- | --- | --- | --- |
| G0, erledigt | Beta-2, Kohorten-Builder, Kohorten-Build auf freigegebenen Repositories, Tier-A-Untersuchung | CPU | freigegeben |
| R | Rechte-Entscheidung zu `COHORT_REVIEW_PACKAGE.md` (Evaluationsnutzung) | – | **Owner** |
| G1 | ESS-C/D-Diagnose, 7 Arme | ≤ 2 GPU-h, ≤ 4 USD | freigegeben |
| S | GPU-Smoke-Test: Qwen und Ornith, plus Reproduktion der Evaluation | ca. 1,5 GPU-h, ca. 3 USD | **Owner** |
| C2v2 | neue, versionierte Bestätigungskohorte aus einem späteren OSV-Snapshot (wachsende Post-Cutoff-Pools) | CPU | **Owner**, vor jedem D1-Training |
| G2 | D1, erst bei ≥ 300 Familien oder nach einer neuen Owner-Entscheidung zur Power | ca. 10,5 GPU-h + ca. 2 h Evaluation, ca. 23 USD | freigegeben unter Vorbedingungen, **nicht erfüllt** |
| G3/G4 | D2/D3/D4 | je ca. 3,5 GPU-h | nach D1 |

## 5. Regeln (ergänzt)

- Alle Regeln aus v2.10 gelten weiter.
- **Evaluationsfreigaben** (`approved_for_evaluation`) erlauben nie Training. Der Governance-Gate behandelt jede Entscheidung außer `approved_for_training` als Ausschluss.
- **Die Bestätigungskohorte wird nie vor dem Training geschrieben.** Committet sind nur Zählungen und eine SHA-256-Prüfsumme. Die Materialisierung verlangt eine vollständig identische Neuberechnung.
- **Ein D1-Arm trainiert nur unter einem eingefrorenen Studienplan.** Der Plan bindet Konfiguration, Export, Kohorten-Build, Commitment und Pläne.

## 6. Realistische Erwartung

- **Trainingsdaten:** Beta-2 mit 887 Familien ist der Stand. Weitere Hebel sind klein: 16 abgekürzte Commit-SHAs und die Tier-A-Lücken bei PyPI und npm.
- **Messbarkeit** ist jetzt der Engpass, nicht die Infrastruktur. Mit den öffentlichen Post-Cutoff-Pools wächst die Kohorte nur mit der Zeit. Ein unabhängiger Nachweis von +0,03 braucht etwa das Dreifache der heute erreichbaren Familien.
- **Absolute Ziele** (Accuracy ≥ 70 % usw.) bleiben Forschungsziele ohne Evidenz.
