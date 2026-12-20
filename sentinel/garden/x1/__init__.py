"""Garden expansion candidate X1 (docs/GARDEN_X1.md): new external evidence and data, kept apart from Garden v8.2.

Nothing here changes the curated v8.2 export, its manifests or its configurations, and nothing here is training
data until the owner approves it. Two sources, each at a pinned revision:

- `vulndb`: the Go vulnerability database's REVIEWED reports (golang/vulndb, CC-BY-4.0 data). A record of the
  curated v8.2 export gains *supporting* evidence when the Go security team's reviewed symbols name its target
  function. The evidence is recorded per family next to the export; no tier or record changes.
- `sven`: the manually curated Python security-fix pairs of SVEN (eth-sri/sven, MIT; He & Vechev, CCS 2023).
  Each pair's code is re-read from the upstream commit and must equal SVEN's copy. Pairs that pass become
  contract-valid detection records in a review area (runs/garden_x1/review), each with its blockers. The review
  manifest's line hashes count as Garden content, so `sentinel.sft.gates` refuses to train on them.
"""
