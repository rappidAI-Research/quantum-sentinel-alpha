---
license: apache-2.0
base_model: ornith-ai/Ornith-1.5-9B
base_model_relation: adapter
---

<!-- Release template. Publish as README.md of the model repository, together with LICENSE, NOTICE,
THIRD_PARTY_NOTICES.md, LICENSES/ and legal/ATTRIBUTION.md. For merged full weights set
base_model_relation to "finetune". Fill every TODO before publishing. -->

# Quantum Sentinel Alpha

Security-specialized fine-tune of [Ornith-1.5-9B](https://huggingface.co/ornith-ai/Ornith-1.5-9B)
(revision `489cb97981b8654bcfcf30ce1f94ed1b62e07b53`), which builds on
[Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B). It was not trained from scratch.
Not affiliated with or endorsed by Ornith, DeepReinforce, Alibaba Cloud or the Qwen team.

## Changes
QLoRA fine-tuning. TODO: released run, config file, date.

## Training data
Sentinel Garden. TODO: confirm the dataset version of the released run.
Contains data from the [GitHub Advisory Database](https://github.com/advisories) and
[MoreFixes](https://zenodo.org/records/20776007), both
[CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/) (selected and transformed; advisory summaries
used verbatim), [CodeQL query tests](https://github.com/github/codeql) (MIT, GitHub, Inc.) and permissively
licensed upstream repositories listed in `legal/ATTRIBUTION.md`.

## Evaluation
TODO: only results measured for the released weights.

## Limitations and intended use
TODO. The model can miss vulnerabilities and report false ones; findings need human review.

## License
Apache-2.0 for rappidAI Research's contribution. Upstream MIT, Apache-2.0 and CC-BY-4.0 terms and notices
remain in force, see `THIRD_PARTY_NOTICES.md`.
