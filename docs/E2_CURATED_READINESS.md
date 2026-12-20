# E2 Curated – dokumentierte Softwarekorrekturen

Der neue Einstieg `python -m sentinel.train.curated` verwendet ausschließlich
die 1.237 privaten Patch-Beispiele aus dem kuratierten Paket. Die historische
E2-YAML bleibt unverändert. `configs/train/e2_curated_patch.json` bindet diese
YAML per SHA-256 und überschreibt die Aufgabenauswahl, die Laufidentität und
die Aufbewahrung der Checkpoints. Der generische E2-Loader verlangt weiterhin
Detection. Deshalb wird das JSON nur über den neuen Einstieg geladen.

Es gibt keine neuen Labels, keinen V6-Import, keine Umsortierung der Quelldateien
und keinen neuen Validierungssplit. Alle Beispiele sind für Training bestimmt.
`validation_loss: null` ist beabsichtigt. Es gibt keine Aussage zu Generalisierung,
Sicherheitsleistung oder zur Wahl des besten Checkpoints. Die 3.995 Beispiele
des gemischten Manifests werden in diesem Lauf ausdrücklich nicht verwendet.
Die frühere E2-Step-200-Referenz ist kein Startadapter.

## CPU-Prüfung

Im Repository-Stamm mit Python 3.12 und einem bereits lokal vorhandenen
Ornith-Tokenizer der Revision `489cb97981b8654bcfcf30ce1f94ed1b62e07b53`.
Die ersten beiden Pfade an die lokale Ablage anpassen. Nur die beiden
JSONL-Dateien des aktuellen Pakets verwenden. Die Lizenzdateien aufbewahren.
Die Installationsbefehle benötigen einen Paketindex oder lokale Wheels.

```bash
set -eu
umask 077
export SENTINEL_FOUNDATION_DIR="$HOME/models/ornith-tokenizer"
archive="$HOME/Downloads/Garden-E2-1237-kuratiert-intern.zip"
python3.12 -m venv .venv-curated
. .venv-curated/bin/activate
export PYTHON="$VIRTUAL_ENV/bin/python"
python -m pip install -c constraints/train-cpu.txt -e '.[dev]' transformers Jinja2
python -m pip check
stage=$(mktemp -d)
unzip -q "$archive" -d "$stage"
(cd "$stage" && shasum -a 256 -c SHA256SUMS)
for file in artifacts/garden/quality_repairs/internal/train.patch.chat.jsonl artifacts/garden/regression_pairs/curated.patch.chat.jsonl
do
  mkdir -p "$(dirname "$file")"
  if [ ! -e "$file" ]; then cp -n "$stage/$file" "$file"; fi
  cmp "$stage/$file" "$file"
done
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
CUDA_VISIBLE_DEVICES="" scripts/garden_quality_cpu.sh --curated verify
python -m sentinel.train.curated check
python -m sentinel.foundation
python -m pytest -q tests/test_curated_readiness.py tests/test_curated_pairs.py tests/test_quality_repairs.py tests/test_regression_pairs.py tests/test_train_integrity.py
```

Der lokale Prüflauf verwendete Transformers 5.27.1. Die CPU-CI fixiert ihre
Versionen über `constraints/train-cpu.txt`. Bei Abweichungen entscheidet der
exakte Token-Hash. Der optionale Neuaufbau aus den sieben Quellarchiven ist
in [E2 Recovery](E2_RECOVERY.md) beschrieben. Zum direkten Vergleich bei
vollständig eingerichtetem Node-/Python-Cache ohne Überschreiben des Imports

```bash
export NODE_PATH="$PWD/artifacts/garden/rule-tools/node_modules"
python -m sentinel.garden.regression_pairs --curated --build "$stage/rebuilt.jsonl" --tokenizer-dir "$SENTINEL_FOUNDATION_DIR"
cmp "$stage/rebuilt.jsonl" artifacts/garden/regression_pairs/curated.patch.chat.jsonl
```

CPU-Integrationstest unter Linux mit den CI-Abhängigkeiten und einem zufällig
initialisierten Kleinmodell. Dafür werden keine privaten Trainingsdaten benötigt.

```bash
python -m pip install --index-url https://download.pytorch.org/whl/cpu -c constraints/train-cpu.txt torch
python -m pip install -c constraints/train-cpu.txt -e '.[dev,model]' peft safetensors
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 python -m pytest -q tests/test_train_smoke.py
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 python -m pytest -q
```

## Sollwerte und Grenzen

| Größe | Wert |
|---|---:|
| Tier A / Tier B | 6 / 1.231 |
| Repositories der Ergänzungen | 12 |
| Tokens je Epoche / davon überwacht | 216.112 / 70.312 |
| Längste Folge / Grenze | 1.987 / 4.096 |
| Epochen / Optimierungsschritte | 2 / 156 |
| Microbatch / Akkumulation | 1 / 16 |
| LoRA-Zielmodule / trainierbare Parameter laut Modulplan | 200 / 40.108.032 |

Trainingsbindung SHA-256
`73ad6c4e2d6997268900de549ffefb7f92e87c6a0dd4c4094bd367a3460bfd62`

Kodierung einschließlich Maskengrenzen SHA-256
`a3f2d4f2b962cc0b055172ab0bd66f3876f19ea5dc1a2807bc6efc201250469d`

Das Modell lernt nur die Antwort und das native Endezeichen. Die beiden
Prompt-Versionen heißen `quality-repair-v1` und `quality-regression-v1`.
Bei 232 Ruby-Fällen liegen Syntax und veröffentlichter Erwartungswert vor.
Ein bestandener Patch-Test beweist keine allgemeine Verhaltensgleichheit.

Der vollständige Modellcache braucht rund 18 GiB für die Gewichte. Pro
Checkpoint ergeben sich etwa 459 MiB für FP32-LoRA und zwei AdamW-Momente.
Die letzten drei Checkpoints bleiben erhalten. Für temporäres Schreiben und
den finalen Adapter mindestens 3 GiB zusätzlichen freien Platz einplanen,
zuzüglich Umgebung und Logs. NF4 mit BF16 und Gradient Checkpointing bleibt
aktiv. Die reine 4-Bit-Rechengröße der Gewichte ist keine VRAM-Prognose.
Nicht quantisierte Schichten, Aktivierungen und CUDA-Kernels kommen hinzu.
Der tatsächliche Spitzenbedarf und die Laufzeit sind ohne GPU-Lauf unbekannt.

## Auf einem bereits eingerichteten Trainingshost

Für den separaten GPU-Host gelten die vorhandenen E2-Abhängigkeiten mit
CUDA-PyTorch, PEFT, Accelerate, bitsandbytes, flash-linear-attention und
causal-conv1d. Das CPU-Wheel gehört ausschließlich zur CPU-Umgebung.
Die vollständige gepinnte Revision muss im Hugging-Face-Cache liegen.
Der Befehl runtime prüft Pakete, CUDA, BF16 und Cache ohne Optimierungsschritt.
Die tatsächliche Belegung und die aktiven Kernels werden erst nach dem Laden
des Modells geprüft.

```bash
python -m pip check
python -m sentinel.train.curated runtime
```

Nur für einen gesondert freigegebenen späteren Start in einer frischen
Ausgabe unter `runs/train/e2-curated-patch` gilt

```bash
E2_CURATED_TRAIN_APPROVED=1 python -m sentinel.train.curated train
```

Alle zehn Schritte und am Ende wird gespeichert. Nach einer Unterbrechung
zuerst die Prüfsummen, Herkunft, Schrittposition und Adapter-Metadaten prüfen.
Ohne eigenen vollständigen Checkpoint schlägt der erste Befehl erwartungsgemäß
fehl. Der zweite Befehl ist ausschließlich für eine freigegebene Wiederaufnahme.

```bash
python -m sentinel.train.curated checkpoint
E2_CURATED_TRAIN_APPROVED=1 python -m sentinel.train.curated resume
```

Nur selbst erzeugte, vertrauenswürdige Checkpoints verwenden. Der CPU-Check
deserialisiert keinen Optimizer. Das Laden des Zustands prüft der
Trainingsloop bei Resume. Historische Verzeichnisse bleiben getrennt.
