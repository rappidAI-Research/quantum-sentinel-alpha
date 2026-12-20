"""ESS: Executable Semantic Supervision.

ESS-0 builds a frozen diagnostic pilot corpus of real, executable vulnerability families
(PatchEval-Verified). ESS-1 is the matched context-utility experiment on that corpus.

Upstream code is never committed (docs/DATA_GOVERNANCE.md). The committed corpus holds
identifiers, pins, line maps, content hashes, verification outcomes and evidence-linked
supervision; model-visible inputs are rebuilt from digest-pinned images and checked by hash.
"""
