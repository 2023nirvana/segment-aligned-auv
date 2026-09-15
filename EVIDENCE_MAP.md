# Manuscript-to-artifact map

Snapshot: the 2026-09-15 R4 manuscript; no paper PDF, reviewer conversations,
private notes, model weights or incomplete fleet outputs are bundled.

| Manuscript item | Included evidence / implementation | Reproduction entry |
|---|---|---|
| Shared service-boundary mechanism and Algorithm 1 | `research/experiments/phase1_multiseed/segment_aligned_agent.py`, `train_salac.py`; `core/hilac_agent.py` | `scripts/run.py train` and `tests/smoke_learning.py` |
| Table 1 / simulator | `core/env.py`, `core/tidewave_usbl.py`, `configs/paper_protocol.json` | Small training/evaluation smoke run; configuration is descriptive, trainer constants remain authoritative |
| Table 2, five methods | `artifacts/data/phase1_multiseed/final_test/` plus `reviewer_priority/event_sac_500_20260915/paired_test/` | `scripts/verify_artifact.py` -> `benchmark_500`, `paired_uploads_500` |
| Table 3, factorial controls | `artifacts/data/reviewer_priority/paired_test/` plus `event_aligned_sac/paired_test/` | Verifier -> `controls_400`; `train_factorial_mask.py` for new models |
| Fig. 2 learning curves | `artifacts/learning/`: 20 CSVs, 500 unsmoothed episodes each | `scripts/plot_learning.py` |
| Fig. 3 paired trajectories and service strips | `artifacts/trajectories/`: original workbook and two timestamp files | `scripts/plot_trajectories.py`; train seed 101 / scenario 9013 retained |
| Fig. 4 reset and drift diagnostics | `artifacts/data/reviewer_priority/theory_diagnostics/`: 587 events and 21,644 motion records | `scripts/plot_diagnostics.py`; verifier checks inequalities and 96.0% fraction |
| Radius-transfer paragraph | `artifacts/data/scaling_event/radius_sweep/`: all four methods, not selected favorable rows | Verifier -> `radius_transfer`; checkpoint-budget discrepancy documented in REPRODUCING.md |
| Proposed 3/4-AUV extension | `research/experiments/scaling_event/` | New training/evaluation only; no completed evidence supplied |

## Data transformations

- Benchmark, ablation, diagnostic and radius CSV files are copied unchanged.
- Trajectory workbook and timestamp JSON files are copied unchanged, including
  their original relative provenance labels. Their contents and SHA-256 values
  are retained; only the portable plotting code resolves the new location.
- Learning histories are losslessly projected to four columns: `episode`,
  `uploads`, `propulsion_energy_kj`, and `overflow_ratio`. All episodes and
  seeds are retained. There is no smoothing or downsampling in the saved CSVs;
  the plotting function applies the manuscript's 21-episode edge-padded mean.
- `MANIFEST.json` records each exported file hash, original relative path and
  original hash where applicable. It is a local provenance record, not an
  external authenticity certificate or persistent DOI.

## Deliberate boundaries

The locked trajectory is illustrative, not an additional independent statistical
test. The auxiliary branch's standalone collection benefit remains unresolved.
Negative/cross-zero intervals are retained. The figure-generation code does not
add missing runs, change seed selections, or import running fleet results.

Core computational code is retained. Portable path adapters, a correct
checkpoint-number output filename for Event-SAC, CLI orchestration, tests and
documentation are packaging changes, not new algorithmic contributions.
