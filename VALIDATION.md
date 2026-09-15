# Validation of the 2026-09-15 release candidate

## Completed

- Recomputed complete two-AUV benchmark, factorized controls, reset/drift
  diagnostics and radius-transfer contrasts from the supplied records.
- Unit tests passed for headline/ablation numbers and rejection of missing or
  duplicate paired scenarios.
- Four factor-mask combinations passed. SA-LAC, factorized-mask LAC and
  Event-SAC each performed three actual small-network learner updates with
  finite losses and changed actor parameters.
- Full-object checkpoint round trip preserved checked parameters, replay length,
  optimizer bindings and Python/NumPy/PyTorch RNG continuation in the CPU test.
- Portable wrapper train/eval tests exercised SA-LAC, Entry-LAC, Entry-SAC,
  Entry-DDPG, Event-SAC, Q-only and L-only; each used one 12-step episode.
  These are interface tests, not trained-performance evidence.
- Optional fleet wrapper train/eval smoke tests exercised three-AUV SA-LAC and
  four-AUV Entry-LAC, also at one 12-step episode.
- All bundled Python files parsed. Nine inherited core modules and the main
  SA-LAC, DDPG, factorized-mask, Event-SAC and serializer modules remained
  byte-identical to their workspace sources.
- Regenerated and visually inspected the three empirical plots. Learning and
  trajectory PNGs were pixel-identical to the current manuscript counterparts.
- Release text scan found no absolute author-server paths or common private-key,
  GitHub-token or AWS-access-key markers. This is a limited scan, not a security
  certification. No credentials are required by the package.

The tests use an isolated output directory and do not touch the live author
training queue. No full training experiment was rerun to validate packaging.

## Re-run

```bash
python scripts/verify_artifact.py
python -m unittest discover -s tests -v
python tests/smoke_learning.py
python scripts/reproduce_figures.py
```

Intentional code edits require reviewing and refreshing the manifest; use
`--skip-manifest` only when deliberately testing a modified local version.

## Not claimed / release gates

- No completed 3/4-AUV result, full 500-episode retraining validation, or
  cross-platform bitwise equivalence is claimed by these package tests.
- Historical radius checkpoint-budget metadata is inconsistent; see
  `REPRODUCING.md`. The numeric CSV evidence is retained without relabeling it.
- No publication acceptance, public GitHub repository, DOI registration,
  license grant or anonymous-review compliance is claimed.
- Confirm inherited code/data rights and choose a license before publishing.
- The retained research modules expose extra historical low-level entry points;
  the documented portable wrapper is the supported entry point for new runs.

## Packaging

```bash
python scripts/package_release.py --output ../segment-aligned-auv-local.zip
```

The ZIP uses an allowlist and excludes `outputs/`, `runs/`, `research/data/`,
model files, caches and logs. It refuses to overwrite an existing archive and
checks the manifest before packaging. After reviewed changes, explicitly add
`--refresh-manifest`; original-source hashes remain provenance, not guarantees
that modified code is computationally equivalent.
