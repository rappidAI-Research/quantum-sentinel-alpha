# Quantum Sentinel Alpha distribution rights review

**Decision pending.** This evidence dossier calls for a named rights reviewer and an owner decision on the verified artifact.

## Foundation and weights

| Evidence | Reviewer decision or evidence to obtain |
| --- | --- |
| Ornith Model Card metadata says `license: mit` at revision `489cb97981b8654bcfcf30ce1f94ed1b62e07b53`. The linked `LICENSE` points to `main`. An HTTP request to the pinned `resolve/.../LICENSE` returned 404 on December 3, 2026, and the pinned root tree contains neither a license nor a notice. The card's SHA-256 is `7a03f9b2b2d7e12e740df3bb5af43c82837aad9dd9b945de7c0a67ac4ee5998f`. [Pinned card](https://huggingface.co/ornith-ai/Ornith-1.5-9B/blob/489cb97981b8654bcfcf30ce1f94ed1b62e07b53/README.md) · [Pinned files](https://huggingface.co/ornith-ai/Ornith-1.5-9B/tree/489cb97981b8654bcfcf30ce1f94ed1b62e07b53) | Obtain revision-specific authorization and the exact copyright/permission text for weights, tokenizer, and chat template, including permission to distribute the modified template and merged weights. Ask Ornith for exact upstream revisions and any notices covering the 9B variant. A model-card tag alone leaves the missing text and scope unresolved. |
| Qwen3.5-9B reference revision `c202236235762e1c871ad0ccb60c8ee5ba337b9a` supplies Apache-2.0 with SHA-256 `bbedc3fda3305820b977265f01b8619d87570a6739de3a5582c3464840f1e57a`. Its pinned root contains `LICENSE` and no `NOTICE`. The Ornith card describes Qwen/Gemma across the family. Local Foundation evidence confirms matching Qwen3.5-9B text tensor layout and tokenizer bytes, which does not establish exact weight lineage or exclude other obligations. [Qwen license](https://huggingface.co/Qwen/Qwen3.5-9B/blob/c202236235762e1c871ad0ccb60c8ee5ba337b9a/LICENSE) · [Qwen files](https://huggingface.co/Qwen/Qwen3.5-9B/tree/c202236235762e1c871ad0ccb60c8ee5ba337b9a) · [Foundation integration record](../../FOUNDATION.md) | Confirm which upstream terms apply. Review Apache-2.0 §4's license copy, modified-file notices, retained applicable source notices, and notice reproduction when upstream supplies one. Record how these are implemented for the tokenizer, changed chat template, weight shards, and derived config. |
| Adapter-only distribution would deliver the LoRA deltas and their config. Users would obtain their own Foundation and tokenizer. Merged distribution delivers modified Foundation weights and redistributes tokenizer assets, including a default change to the chat template. Masterplan v1.4, §§7, 9 and 11 | Assess derivative-weight and memorization obligations for both forms. Approve the merged form explicitly for this release. An adapter-only clearance cannot authorize the merged export. |
| Garden training authorization is recorded for the selected cohort. Weights publication is explicitly outside those decisions. [Training authorization](../../TRAINING_AUTHORIZATION.md) · [Training rights review](../../RIGHTS_REVIEW.md) | Record whether and on what basis derived weights may be redistributed, and evaluate any limits on downstream rights or disclosures. Resolve the project's own artifact and repository software licensing separately. |

## Dataset credits and terms

| Material | To verify and record |
| --- | --- |
| GitHub Advisory Database via OSV | Attribute GitHub Advisory Database, link the CC BY 4.0 license and source, and identify the extraction/adaptation of advisory text. Review GitHub AUP §7 open-access conditions and GitHub's additional product terms for the actual collection path. Resolve any OSV API or bucket terms and upstream obligations. [GitHub Advisory Database](https://github.com/advisories) · [GitHub terms](https://docs.github.com/en/site-policy/github-terms/github-terms-for-additional-products-and-features#github-advisory-database) · [GitHub AUP](https://docs.github.com/en/site-policy/acceptable-use-policies/github-acceptable-use-policies#7-information-usage-restrictions) · [OSV source licenses](https://google.github.io/osv.dev/data/) |
| MoreFixes/NVD | Attribute Akhoundali, Nouri, Rietveld and Gadyatskaya, the June 20, 2026 release and the discovery-metadata transformations. Reconcile the v6 registry's CC BY 4.0 metadata with the grant for the precise archive components and NVD/CNA-supplied descriptions. Verify the NVD usage policy and determine any notices. [MoreFixes snapshot](https://zenodo.org/records/20776007) · [NVD policies](https://nvd.nist.gov/developers/request-an-api-key) |
| Upstream fix excerpts and targets | Work from the Garden v6 training-only provenance and repository-level approvals. Inspect the exact reviewed revision, license hash, file-level notices and attribution requirements per source. Assess the implications of output reproduction and any permission requirements before weight distribution. Publish the reviewer-approved notices, with no case text or source caches. [Garden v6](../../GARDEN_V6.md) · [Data governance](../../DATA_GOVERNANCE.md) |
| GitHub CodeQL test source | Confirm the MIT source and test-specific notices and bundled terms, including any PSF-derived code. Preserve applicable GitHub and third-party notices. The dataset uses query-test source excerpts and carries no CodeQL CLI. [CodeQL source](https://github.com/github/codeql) · [Foundation and cohort decisions](../../TRAINING_AUTHORIZATION.md) |

## Existing public documentation and prepared BF16 artifact

The documentation-only Hub revision is not a redistribution grant or a signed
release decision. The completed BF16 merge does not resolve any upstream rights
question. Prior training and narrowly authorized internal privacy checks do not
authorize publishing derived weights, the Foundation assets or private
evaluation material. The reviewed final `NOTICE` must preserve the applicable
attributions from the existing `NOTICE.md` and add the verified modification
and distribution notices before the controlled documentation migration.

Maintain a separate private rights dossier until the exact terms are resolved.
Do not place placeholder licenses, unsigned approvals or draft notices in
`reviewed-docs`; the five-file staging directory is reserved for reviewed,
release-ready documents only.

## Approval package

1. Preserve revision-specific written evidence or license files for Ornith and upstream components, with SHA-256 and source references.
2. Record the approved SPDX terms for the exact merged artifact, the rationale for derived-weight redistribution, the permitted Hugging Face visibility, and any limits on reuse. For multiple terms, obtain a reviewed model-card license choice and a clear license description.
3. Produce the final `LICENSE`, `LICENSE-ORNITH`, `LICENSE-QWEN`, and `NOTICE`, including applicable copyright lines and attribution. Record the BF16 text-only LoRA merge, tokenizer reuse, chat-template default change and generation-config changes in `NOTICE` and include or reference each required per-file notice as reviewed.
4. Sign and retain the rights decision outside the package. Bind it to the core manifest digest and the final package checksum digest. Record approver, date, exact evidence, and outstanding items. A signed finding of unresolved rights blocks shipment.
