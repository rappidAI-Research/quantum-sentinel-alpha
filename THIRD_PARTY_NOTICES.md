# Third-party notices

The Apache-2.0 license of this repository covers rappidAI Research's own work. It does not relicense anything listed here.

## Base model

| Model | License | Copyright | License text |
| --- | --- | --- | --- |
| [ornith-ai/Ornith-1.5-9B](https://huggingface.co/ornith-ai/Ornith-1.5-9B) @ `489cb97981b8654bcfcf30ce1f94ed1b62e07b53` | MIT | (c) 2026 deepreinforce.ai | `LICENSES/Ornith-MIT.txt` |
| [Qwen/Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B) @ `c202236235762e1c871ad0ccb60c8ee5ba337b9a` (upstream of Ornith) | Apache-2.0 | 2026 Alibaba Cloud | `LICENSES/Qwen3.5-9B-Apache-2.0.txt` |

Evidence for the Ornith license (checked 2026-12-21): the Hugging Face model card declares `license: mit`. The LICENSE file it links returns 404 there. `LICENSES/Ornith-MIT.txt` is the LICENSE file of the authors' [GitHub repository](https://github.com/ornith-ai/Ornith-1), whose README states that both Ornith generations are MIT licensed.

## Training data

| Source | License | Use |
| --- | --- | --- |
| [GitHub Advisory Database](https://github.com/github/advisory-database), accessed via [OSV](https://osv.dev/) | [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/) | advisory metadata; summaries used verbatim as evidence text |
| [MoreFixes](https://zenodo.org/records/20776007) (J. Akhondali et al., PROMISE 2024) | [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/) | index of CVE fix commits; metadata selected and transformed |
| NVD CVE records (contained in the MoreFixes dump) | US government work | CVE metadata |
| [CodeQL query tests](https://github.com/github/codeql) | MIT, (c) GitHub, Inc. | test cases and query messages |
| Upstream repositories | MIT, Apache-2.0, BSD, ISC, Unlicense | vulnerable and fixed functions |

Every training-approved upstream repository is listed with its license in [`legal/ATTRIBUTION.md`](legal/ATTRIBUTION.md).
