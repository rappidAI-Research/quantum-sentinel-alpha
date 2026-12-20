# Quantum Sentinel Alpha — Gesamtmasterplan v2.12

> Historischer Stand. Die Projektion und Ausführungsempfehlungen wurden durch [Ergebnisbericht v1.9](ERGEBNISBERICHT_V1_9.md) und [Übergabe v2.13](HANDOFF_V2_13.md) ersetzt.

Stand: 2026-12-12. Nachfolger von Masterplan v2.11, der unverändert bleibt.

## Änderungen gegenüber v2.11

- **Endergebnisse integriert.** `Garden-V8-Final-Results.json` ist verifiziert: Prüfsumme korrekt, 14/14 Angaben bestätigt. Die Datei liegt als `data/garden/v8/results/q_v8.json` im Repository.
- **Lösung für den Evaluations-Engpass.** Es gibt jetzt eine schlüsselbasierte Bestätigungskohorte v2. Ihre Hochrechnung reicht für die Ziel-Power, sofern Rechte und Reservierung entschieden werden.
- **Neue Strategie.** Sie folgt aus den echten Modellergebnissen: D2 und D3 entfallen, D1 ist nicht vordringlich, Reparatur und Kontext haben Vorrang.

## 1. Mission (unverändert)

Eine erhebliche, messbare und generalisierbare Verbesserung von Quantum Sentinel Alpha als Security-Sprachmodell für Python, JavaScript, TypeScript und Go.

## 2. Was die Endergebnisse zeigen (docs/GARDEN_V81_STRATEGY.md)

1. **Die Erkennung stagniert.** Alle Arme liegen bei 0,713–0,722 Cross-pair AUC auf der Validierung, und kein Kontrast schließt 0 aus. Weder Daten (v6 → v8) noch Zielfunktion (control → primary) noch Foundation (Ornith → Qwen) haben die Trennschärfe bewegt.
2. **Die Foundation-Frage ist beantwortet.** E2 (Ornith) und Q1@200 (Qwen) wurden mit gleichen Daten, gleicher Zielfunktion und gleich vielen Schritten trainiert. Ergebnis: 0,728 vs. 0,727 auf der Entwicklung, 0,719 vs. 0,719 auf der Validierung.
3. **Die Reparatur ist gemessen eingebrochen.** Die v8-Arme wenden 0,35–0,37 der Patches an, E2 und Q1 dagegen 0,59–0,71. Insgesamt ist Q1@346 heute das beste Modell.
4. **Die schwachen CWE-Familien sind nicht datenarm.** ReDoS hat einen Recall von 0,17 bei 15 % Trainingsanteil, authn/authz 0,18. Trainingsanteil und Recall korrelieren mit −0,16.

## 3. Evaluations-Engpass: gelöst bis auf Owner-Entscheidungen

- **v1 (C1/C2):** höchstens etwa 230–260 Familien, bei jeder Rechte-Entscheidung.
- **v2:** Garden-v6-Kandidaten, die kein D1-Arm je gesehen hat, aus 1.916 Repositories, ohne geschützten Holdout. Gemessene Ausbeute 26 %.

| Rechte-Szenario (nur Evaluation) | Bestätigungsfamilien | MDE (ICC 0,1) |
| --- | ---: | ---: |
| heutige Freigaben | 41 | 0,098 |
| + saubere Repositories | 408 | 0,031 |
| + saubere und Copyleft | 476 | **0,028** |
| + alle mit Lizenzdatei | **579** | **0,026** |

- **Vertraulichkeit:** v2 nutzt einen Owner-Schlüssel und echte Zugriffstrennung. v1 sichert nur die Integrität.
- **Gates:** Das Einfrieren des Studienplans verlangt jetzt zusätzlich eine MDE ≤ 0,03 bei ICC 0,1, Repository-Clustering, Mindestzahlen an Negativen und Sprachvielfalt.

## 4. Experimentelle Reihenfolge (die kleinste informative)

| Schritt | Inhalt | GPU | Freigabe |
| --- | --- | --- | --- |
| 1 | GPU-Smoke-Test, beide Foundations, plus Reproduktion der Evaluation | ≤ 2 h gesamt, ≤ ca. 3,7 USD | **Owner** |
| 2 | G1: ESS-C/D-Diagnose (Kontext vs. Verständnis) | ≤ 2 h | freigegeben |
| 3 | Ein explorativer Screening-Lauf, standardmäßig Reparatur-Erhalt; die Wahl hängt von G1 ab | ca. 3,5 h, ca. 6,5 USD | **Owner** |
| 4 | Bestätigungsstudie, nur wenn das Screening die vorab festgelegte Regel erfüllt, auf Kohorte v2 | ca. 10–12 h | **Owner**; dazu Rechte, Reservierung, Schlüssel |

**Gestrichen:**
- D2 (Foundation): schon gemessen;
- D3 (Zielfunktion ohne Kontext-Effekt aus G1);
- ein volles zweiseitiges D1 jetzt;
- eigenschaftsbezogene Negative als eigener Arm.

## 5. Regeln (ergänzt)

- Alle Regeln aus v2.11 gelten weiter.
- Kohorte v2:
  - Der Schlüssel liegt außerhalb des Repositorys, nur beim Owner und auf dem Evaluations-Host.
  - Agenten und CI sehen ihn nie.
  - Trainings-Hosts schließen den gesamten v2-Pool aus, sobald die Reservierung gilt.
- Screening-Ergebnisse sind Investitionsentscheidungen, nie Verbesserungsbehauptungen.

## 6. Realistische Erwartung

- **Einschätzung:** Eine messbare Verbesserung der Erkennung auf 9B ist mit Daten- oder Zielfunktions-Varianten unwahrscheinlich. Das zeigen sieben Arme ohne Unterschied.
- **Kontext (G1):** Ob mehr oder besserer Kontext hilft, ist die wichtigste offene Frage.
- **Reparatur:** Sie lässt sich mit hoher Wahrscheinlichkeit wieder auf Q1-Niveau bringen.
- **Absolute Ziele** bleiben Forschungsziele.
