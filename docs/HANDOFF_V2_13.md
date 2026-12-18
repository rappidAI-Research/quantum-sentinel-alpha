# Quantum Sentinel Alpha – Übergabe v2.13

Stand 12. Dezember 2026. PR #27 bleibt offen. Der [Ergebnisbericht](ERGEBNISBERICHT_V1_9.md) dokumentiert die Grenzen. Diese Reihenfolge ersetzt die v8.1-Anleitung aus v2.12.

Für die Wiederherstellung nach dem fehlgeschlagenen AWS-Replay zuerst die [Hotfix-Anleitung](GARDEN_V81_REPRODUCIBILITY_HOTFIX.md) verwenden. Der dortige Replay rekonstruiert ausschließlich die eingefrorenen Akzeptanzen.

## 1. CPU auf dem vorbereiteten AWS-Host

Vorausgesetzt sind ein sauberer Checkout, die projektübliche Python-Umgebung, beide lokal gepinnten Foundation-Snapshots, der bestehende v8-Export samt Bäumen, die historischen ESS- und Q-Artefakte und ausreichend Host-Speicher. Für die Patch-Materialisierung ist zusätzlich der private, geprüfte v6-Export erforderlich. Der folgende Block verlangt den absoluten Tokenizer-Pfad in der Umgebung. Auf einem neuen Host zuerst die unabhängigen Prüfsummen mit dem geprüften PR-Commit vergleichen.

```bash
set -euo pipefail
umask 077
git fetch origin research/dso1-g1-preflight
git checkout --detach FETCH_HEAD
git rev-parse HEAD
test -z "$(git status --porcelain --untracked-files=no)"
export GARDEN_V8_PYTHON="$PWD/.venv/bin/python"
: "${ESS_TOKENIZER_JSON:?Pfad zur gepinnten tokenizer.json setzen}"
test -f "$ESS_TOKENIZER_JSON"
export ESS_TOKENIZER_JSON
bash scripts/garden_v8_aws.sh v81-repair-export verify
bash scripts/garden_v8_aws.sh v81-build
bash scripts/garden_v8_aws.sh v81-verify
bash scripts/garden_v8_aws.sh v81-preflight --smoke
```

Auf einem bereits materialisierten Host genügt bei unverändertem Stand `v81-verify`. Bei einem abweichenden Replay den Diff sichern und prüfen. Keine Prüfsummen ersetzen. Der optionale CPU-Schritt für die private Reparaturprüfung lautet `bash scripts/garden_v8_aws.sh v81-repair-export materialize`. Die Ausgabe unter `runs/` bleibt lokal.

## 2. Nur mit separater Smoke-Freigabe

Wenn Qwen bestanden hat und Ornith nur beim Optimizer-Vergleich durchgefallen ist, nutze die [gezielte Ornith-Resume-Prüfung](GARDEN_V81_ORNITH_RESUME_CHECK.md). Die bisherigen Reports und das gemeinsame Budget-Ledger bleiben erhalten.

Ist die kontrollierte Ornith-Prüfung bereits abgeschlossen, nutze die [GPU-Qualifikation und AWS-Fortsetzung](GARDEN_V81_GPU_QUALIFICATION.md). Die erfolgreichen Smoke-Stufen werden nicht neu gestartet.

Der Owner setzt `GARDEN_V81_SMOKE_APPROVED=1` erst nach seiner Entscheidung. Nur beim ersten erfolgreichen GPU-Preflight die Referenz einfrieren. Keine bestehende Referenz oder Budgetdatei löschen. Der isolierte Smoke-Pfad kann keine D1-Bestätigung freischalten.

```bash
set -euo pipefail
test "${GARDEN_V81_SMOKE_APPROVED:-}" = 1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
if test -f runs/garden_v81/runtime_reference.json; then
  bash scripts/garden_v8_aws.sh v81-preflight --smoke --gpu
else
  bash scripts/garden_v8_aws.sh v81-preflight --smoke --gpu --freeze-reference
fi
bash scripts/garden_v8_aws.sh v81-smoke --foundation qwen
bash scripts/garden_v8_aws.sh v81-smoke --foundation ornith
.venv/bin/python -m sentinel.train.v81_smoke eval-repro
```

Alle drei Stufen teilen das Arbeitsverzeichnis und den Zähler unter `runs/garden_v81/smoke/ledgers/combined/`. Nach einer Unterbrechung zuerst Berichte, Reservierung und verbleibende Zeit prüfen. Die kontrollierte Prozessunterbrechung prüft die Fortsetzung ab Schritt 1. Ein Abbruch des gesamten Ablaufs ist kein erfolgreicher Smoke.

## 3. Bereits genehmigte historische Kontextdiagnose G1

Erst nach bestandenem Smoke. Für jeden Arm maximal 0,285 Stunden, zusammen 1,995 Stunden. Diese Teilbudgets können bei langsamen Armen zu einem unvollständigen Ergebnis führen. Vorhandene A/B-Artefakte bleiben erhalten. Bei einem Fehler stoppen und den fehlenden Teil ausweisen.

```bash
set -euo pipefail
export GARDEN_V8_EVAL_APPROVED=1 ESS1_GPU_APPROVED=1
for arm in ornith_e2_step200 qwen_q1_step200 qwen_q1_step346 qwen_v8_primary qwen_v8_control qwen_v8_primary_step200 qwen_v8_control_step200; do
  bash scripts/garden_v8_aws.sh eval-cases --arm "$arm" --cases ess_cd --max-hours 0.285
done
bash scripts/garden_v8_aws.sh v81-report-cd
bash scripts/garden_v8_aws.sh v81-cases
unset GARDEN_V8_EVAL_APPROVED ESS1_GPU_APPROVED
```

Anschließend Vollständigkeit der sieben Arme sowie Fallmatrix und Patch-Taxonomie prüfen. Kein Training ist damit freigegeben. Der D1-Screen setzt einen D1-Checkpoint voraus und ist daher kein unabhängiger D4-Pfad.

## 4. Owner-Entscheidungen für v2

Nur der Owner entscheidet über das [Rechtepaket](../data/garden/v81/rights/COHORT_REVIEW_PACKAGE_V2.md), den Ausschluss von Lizenzgruppen, die Reservierung des gesamten ursprünglichen Pools und A3. Vor dem Versiegeln muss A3 auch die strengeren Repository-Ausschlüsse, die Aliasgruppen und die Bootstrap-Schichtung nach Repository-Quellprofil berücksichtigen. Keine automatische Übernahme von Copyleft oder unklaren Rechten.

Auf dem getrennten Evaluationshost sind der verifizierte Beta-2-Export und die historischen Evaluationsreferenzen erforderlich. Der Owner stellt seinen Schlüssel selbst außerhalb des Checkouts bereit. Die Text- und Pfadvariablen und die A3-Entscheidung müssen vorab gesetzt sein. Rechte und Reservierung werden einmalig erfasst. Nach einem Abbruch bereits vorhandene Belege verifizieren und beim nächsten fehlenden Schritt fortsetzen.

```bash
set -euo pipefail
umask 077
test "${GARDEN_V81_A3_APPROVED:-}" = 1
: "${GARDEN_V81_COHORT_KEY_FILE:?privater Pfad auf dem Evaluationshost}"
: "${ESS_TOKENIZER_JSON:?gepinntes Tokenizer-Artefakt}"
export GARDEN_V81_A3_APPROVED GARDEN_V81_COHORT_KEY_FILE ESS_TOKENIZER_JSON
.venv/bin/python -m sentinel.garden.v81.rights approve-cohorts --scope v2 --statement "${RIGHTS_STATEMENT:?Owner-Wortlaut}" --exclude-flags "${EXCLUDE_FLAGS:?ausgeschlossene Lizenzgruppen}"
.venv/bin/python -m sentinel.garden.v81.cohorts_v2 reserve --statement "${RESERVATION_STATEMENT:?Owner-Wortlaut}"
bash scripts/garden_v8_aws.sh v81-cohorts-v2 seal
bash scripts/garden_v8_aws.sh v81-cohorts-v2 build
.venv/bin/python -m sentinel.garden.v81.cohorts gates --require v2
unset GARDEN_V81_COHORT_KEY_FILE
```

Der Schlüssel wird weder an Agenten oder CI weitergegeben noch auf Trainingshosts kopiert. Nur aggregierte, geprüfte Belege aus dem Evaluationshost übertragen. Bei fehlenden Gates stoppen. Hier wird weder ein Bestätigungsplan eingefroren noch die Bestätigung geöffnet.
