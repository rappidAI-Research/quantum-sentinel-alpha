# Quantum Sentinel Alpha — Gesamtmasterplan v2.9

Stand: 2026-12-11. Nachfolger von Masterplan v2.8.

**Historie.** Die Version v2.8 bleibt die verbindliche historische Ausgangsbasis und wird hier nicht überschrieben. Sie lag dieser Überarbeitung nicht vor, weder im Repository noch hochgeladen. Deshalb baut v2.9 auf der Repository-Historie auf:
- `docs/STATUS.md`
- `docs/GARDEN_V8*.md`
- die Q-, ESS- und DSO-Dokumente
- die verifizierten Ergebnisdateien unter `data/garden/v8/results/`

## 1. Mission (unverändert)

Eine erhebliche, messbare und generalisierbare Verbesserung von Quantum Sentinel Alpha als Security-Sprachmodell für Python, JavaScript, TypeScript und Go. Infrastruktur oder kosmetische Metrikgewinne zählen nicht als Erfolg.

## 2. Was seit v2.8 feststeht (Belege: docs/GARDEN_V81_RCA.md)

1. **Garden v8 hat sein Erfolgskriterium nicht erreicht.** Primary − Control auf den eingefrorenen v8-Validierungsfamilien (B_context):
   - Cross-pair AUC +0.051 [−0.012; 0.115]
   - Recall bei 10 % FPR +0.030 [−0.121; 0.194]
2. **Kein Armvergleich ist belastbar.** Nach Holm-Korrektur überlebt in keiner Kohorte ein Kontrast. Die Rangfolge der sieben Arme ist zwischen v8-Validation und ESS unkorreliert (Spearman ≈ 0).
3. **Die Kohorten sind zu klein.** Die minimal nachweisbare Differenz liegt bei 0.077 (v8-Validation) bzw. 0.13 (ESS) Cross-pair AUC. Für +0.03 wären rund 440 Familien nötig.
4. **Matched-Pair-Metriken taugen nicht als Verständnisnachweis.** Längen- und Safeguard-Hinweise allein erreichen 0.75–0.81. Cross-pair AUC ist dagegen nicht durch Oberflächenmerkmale erklärbar (Baselines ≤ 0.63, Modelle 0.62–0.78).
5. **Struktur der v8-Daten:**
   - Keine unabhängigen Negativbeispiele, nur korrigierte Zwillinge.
   - 51 % Tier C.
   - Weniger unabhängige Familien als Garden v6 (721 vs. 848).
   - Stark templatisierte Evidenztexte.
   - Die semantischen Zusatzziele sind zu 100 % redundant zu den Detection-Labels.
6. **Normalisierung.** Die Per-Example-Normalisierung war keine v8-Neuerung: E2 und Q1 nutzten sie bereits.
7. **Kein Leakage zwischen Training und Evaluation** (Jaccard max. 0.255).

## 3. Strategische Konsequenz

Der Engpass ist zuerst die **Messbarkeit**, dann die **Menge unabhängiger, verifizierter Daten**. Weitere Ziel- oder Foundation-Varianten auf den bisherigen Kohorten würden erneut ohne Ergebnis bleiben.

v2.9 ändert die Reihenfolge deshalb gegenüber dem Auftrag: erst Messbarkeit und Daten, dann Training.

## 4. Arbeitsprogramm

| Stufe | Inhalt | Ressourcen | Freigabe |
| --- | --- | --- | --- |
| G0 (jetzt) | Case-Export auf AWS, Bau der neuen Kohorten C1 (repo-disjunkt) und C2 (zeitlich), Datenerweiterung (516 + 748 Advisories in genehmigten Repositories) | CPU, öffentliche Quellen | **freigegeben 2026-12-11**; Rechte: 179 von 188 Repositories gebunden |
| G1 | ESS-C/D-Diagnose (Kontext vs. Verständnis) für 7 Arme | ≤ ca. 2 GPU-h, ≤ ca. 4 USD | **freigegeben 2026-12-11** |
| G2 | D1 Dateneffekt: v8 vs. v8.1-β, Control-Rezept, je 2 Seeds, gematchte 842 Schritte | ca. 12 GPU-h, ca. 23 USD | **freigegeben 2026-12-11**, sobald G0 und die Vorbedingungen der Preregistrierung erfüllt sind |
| G3 | D2 Foundation-Effekt (Ornith vs. Qwen auf v8.1) | ca. 4–7 GPU-h | Owner, nach D1 |
| G4 | D3 Objective / D4 Repair (je eine Komponente) | ca. 7 GPU-h je | Owner, nur bei Evidenz |

Messkriterien und Analyseregeln stehen in `docs/GARDEN_V81_PREREGISTRATION.md` und sind vor jedem Training eingefroren.

## 5. Verbindliche Regeln (ergänzt)

- Die Bestätigungskohorte ist per SHA-256-Commitment eingefroren. Sie wird erst nach Abschluss aller G2-Trainings und nur mit `GARDEN_V81_UNSEAL_APPROVED=1` materialisiert.
- Jede primäre Metrik nutzt einen einzigen, schwellenfreien Score.
- Matched-Pair-Metriken sind nur Diagnose.
- Ein Gewinn mit nur einem Seed gilt nicht als Nachweis.
- Repair bleibt aus dem Detection-Adapter heraus, bis Detection geklärt ist.
- Weiterhin gelten:
  - kein Zugriff auf den geschützten Holdout,
  - keine Veränderung historischer Ergebnisse oder Kriterien,
  - keine GPU ohne separate Freigabe,
  - PR #27 bleibt offen.

## 6. Realistische Erwartung

- **Trainingsdaten:** Aus öffentlichen OSV-Daten (Go, npm, PyPI) sind ohne neue Quellentypen etwa 880–1.480 Trainingsfamilien erreichbar, nicht 1.500–2.500. Das sind 721 plus 30–60 % von 1.274 neuen Advisories. Nach der Owner-Entscheidung vom 2026-12-11 liegen 1.264 davon in genehmigten Repositories (516 bisher plus 748 neu gebunden).
- **Bestätigungskohorte:** Erwartet werden 210–420 Familien. Das folgt aus einer angenommenen, nicht gemessenen Build-Ausbeute von 30–60 %. Damit liegt die nachweisbare Mindestdifferenz bei 0.031–0.043 Cross-pair AUC.
- **Absolute Ziele:** Die Zielwerte (Accuracy ≥ 70 %, Precision ≥ 85 %, FPR ≤ 12 % usw.) bleiben Forschungsziele. Kein bisheriges Modell erreicht sie, und es gibt keine Evidenz, dass ein einzelner nächster Schritt sie erreicht.
