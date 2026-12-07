# Segment-Aligned AUV (SA-LAC)

## Supplementary

**7 December 2026:** [Supplementary PDF](rebuttal/supplementary.pdf) ·
[中文译稿](rebuttal/supplementary_CN.pdf) ·
[Results, figures, proofs and reproducibility](rebuttal/README.md)

All additional evaluation is complete: 120 jobs and 2,400 episodes, covering
finished services and payload, buffer accounting, current disturbances and
alignment ablations. This includes 30 jobs and 600 episodes for the fresh
segment/post-upload comparison, following ten completed 500-episode training
runs. Supplement S6.3 preserves the nominal 20.46 versus 0.12 completed-service
result as a diagnostic under the inherited motion reward. S6.4 shows why it
does not establish superiority over a competitive mission-continuation learner:
both controlled policies and learned-policy probes can earn higher continuing
reward while completing fewer services. The archived SA-LAC completion gain
(22.70 versus 19.31/18.44 for Entry-LAC/Entry-SAC) remains supported.

See the [reward audit](rebuttal/audit/FAIRNESS_OBJECTIVE_20261207.md)
([JSON](rebuttal/audit/objective_sanity_20261207.json)) and
[learner audit](rebuttal/audit/FAIRNESS_LEARNING_20261207.md)
([JSON](rebuttal/audit/FAIRNESS_LEARNING_20261207.json)). Training is complete;
extending the same reward protocol alone would not resolve its mismatch with
completed collection. The [supplement guide](rebuttal/README.md) distinguishes
the addressed reviewer concerns from the remaining comparison limits.

---

**Service-boundary alignment for asynchronous, surface-assisted multi-AUV data collection.**

Companion code and compact recorded evidence for the working manuscript
*Segment-Aligned Motion Learning for Asynchronous Surface-Assisted Multi-AUV Data Collection*
by Kunhao Zhang, Jingzehua Xu, Dongfang Ma, and Xiaofan Li.

Research code for a manuscript prepared for **ICASSP 2027**; acceptance or
publication is not claimed. Bundled results follow the **2026-09-15** experiment
snapshot. [中文说明](README_CN.md)

**Start here:** verify the supplied results without training, regenerate the
figures, or train/evaluate a new policy using the commands below. No model
weights or replay buffers are required to check the recorded paper evidence.

## What the mechanism does

An AUV approaches a sensor, enters communication range, pauses for upload, and
receives a new target. Service entry terminates that AUV's fixed-target motion
return, not the whole mission. SA-LAC uses the same boundary for task-value
continuation, auxiliary-cost continuation, and sampled drift. Other AUVs remain
asynchronous; the USV provides localization support under a fixed rule.

The auxiliary critic estimates motion-segment cost and regularizes action
selection; it is **not a certified collision-avoidance controller**. The
Lyapunov-inspired analysis gives conditional segment-wise bounds, not an
unconditional stability or safety guarantee.

The main implementation is
[`segment_aligned_agent.py`](research/experiments/phase1_multiseed/segment_aligned_agent.py).
The simulator and inherited actor/critic components are in [`core/`](core/).

## Get started

### 1. Check the recorded paper evidence (seconds; no PyTorch)

```bash
python scripts/verify_artifact.py
python -m unittest discover -s tests -v
```

The verifier checks release checksums, complete seed/scenario sets, both result
tables, paired intervals, geometric reset diagnostics, radius-transfer data,
and the locked trajectory case. It writes `outputs/verification.json`.
It **recomputes statistics from supplied records**, not from new training.

| 500-episode comparison | Mean gain in service entries | Paired 95% CI |
|---|---:|---:|
| SA-LAC minus Entry-LAC | 3.48 | [0.80, 6.16] |
| SA-LAC minus Entry-SAC | 4.30 | [2.39, 6.21] |
| SA-LAC minus Event-SAC | 2.15 | [-3.95, 8.25] |

The Event-SAC contrast does not establish an independent Lyapunov collection
benefit. The empirical drift diagnostic is not a stability or safety proof.

### 2. Install dependencies and regenerate figures

Tested author environment: Python 3.12, NumPy 2.3.2, SciPy 1.16.3,
Matplotlib 3.10.5, openpyxl 3.1.5, and PyTorch 2.8.0.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/reproduce_figures.py

# Only needed for training/evaluation and learner tests:
python -m pip install -r requirements-train.txt
python tests/smoke_learning.py
```

The three empirical manuscript figures and a separate paired-effect/radius
preview are written to `outputs/figures/` as PDF and PNG (plus SVG where supported).
The system overview artwork is not included: it is not an empirical result and
its author-drawn replacement was pending at this snapshot.

## Train and evaluate

Run commands from the repository root after installing the dependencies above.

```bash
# One full two-AUV training job and its paired test scenarios:
python scripts/run.py train --method SA-LAC --seed 101
python scripts/run.py eval --method SA-LAC --seed 101

# Matched entry-bootstrapped comparator:
python scripts/run.py train --method Entry-LAC --seed 101
python scripts/run.py eval --method Entry-LAC --seed 101
```

The entry point defaults to **one CPU job**, 500 training episodes, 500 steps per
episode, and 20 evaluation scenarios. Use `--device cuda` explicitly for a GPU.
New outputs go to `runs/`, never to the supplied `artifacts/`.
Existing training runs are not overwritten. Full training takes hours;
short smoke runs are not paper results.

| Paper method / ablation | CLI name | Role |
|---|---|---|
| SA-LAC | `SA-LAC` | Task and auxiliary boundaries aligned |
| Entry-LAC | `Entry-LAC` | Matched architecture without alignment |
| Entry-SAC / Entry-DDPG | `Entry-SAC` / `Entry-DDPG` | Task-learning baselines |
| Event-SAC | `Event-SAC` | Task alignment retained; auxiliary branch removed |
| Without L alignment | `Q-only` | Only task alignment retained |
| Without Q alignment | `L-only` | Only auxiliary alignment retained |

The five training seeds are **101, 202, 303, 404, 505**; the two-AUV benchmark
uses common test scenarios **9000–9019**. Calculate uncertainty across training
seeds, not by treating all 100 evaluation episodes as independent training runs.
`Q-only` and `L-only` refer to alignment masks, not removal of entire networks.

See [REPRODUCING.md](REPRODUCING.md) for all five seeds, Event-SAC, factorized
controls, diagnostics, and the optional 3/4-AUV full-state-resume protocol.

## Repository map

Approximately **6 MB uncompressed**: code, compact records and plotting inputs.
Checkpoints, replay buffers, live logs, manuscript PDFs/TeX and server credentials
are excluded. The small evidence files are retained so the tables can be checked
without rerunning hours of training.

```text
core/                  Inherited simulator, USV/USBL model, networks and replay
research/experiments/  Benchmark, factorized controls, and optional fleet code
scripts/               Portable entry point, evidence verifier, plotting
tests/                 Evidence integrity and small actual-learning tests
artifacts/             Complete small recorded evidence; no model checkpoints
configs/               Human-readable paper protocol
MANIFEST.json          SHA-256 inventory and source provenance
```

[EVIDENCE_MAP.md](EVIDENCE_MAP.md) maps manuscript items to data and commands.
[VALIDATION.md](VALIDATION.md) records what was actually tested.

## Scope and limitations

- Supplied results support the **two-AUV** manuscript. The 3/4-AUV experiment
  was still running when this package was assembled; its results are not included.
- Uploads count **service initiations**, including transfers unfinished at the
  horizon. Credited Mb/kJ is not a completed-transfer throughput measurement.
- Vehicle propulsion energy is simulated; it is not computer/GPU power usage.
- Training curves retain all five seeds and all 500 raw episodes. Figure bands
  use pointwise seed-level intervals after the documented 21-episode smoothing.
- Core class/file names retain historical names for checkpoint compatibility;
  they are not additional contribution claims. See the method-name mapping.
- Frozen recorded evidence can be checked exactly. Retraining on different
  devices or numerical libraries is not promised to reproduce identical trajectories.
- Only load checkpoints that you created or trust. Legacy/full-state loaders
  use Python-object deserialization (`torch.load(..., weights_only=False)`).

## Citation

Until final publication metadata is available, cite the working manuscript:

```bibtex
@misc{zhang_segment_aligned_auv,
  author = {Zhang, Kunhao and Xu, Jingzehua and Ma, Dongfang and Li, Xiaofan},
  title = {Segment-Aligned Motion Learning for Asynchronous
           Surface-Assisted Multi-AUV Data Collection},
  year = {2026},
  note = {Working manuscript}
}
```

The surface-assisted simulator builds on earlier USV–AUV work:
[USV-AUV-colab](https://github.com/360ZMEM/USV-AUV-colab), accompanying
Xu et al., ICASSP 2025, DOI:
[10.1109/ICASSP49660.2025.10888444](https://doi.org/10.1109/ICASSP49660.2025.10888444).

## Attribution and release status

See [CITATION.cff](CITATION.cff) for manuscript attribution and
[LICENSE-NOTICE.md](LICENSE-NOTICE.md) for the outstanding license/rights decision.
This is a public research-code release; no permissive open-source license is
implied. Licensing terms for inherited code remain to be confirmed by the authors.
Repository: https://github.com/2023nirvana/segment-aligned-auv

Corresponding authors: Dongfang Ma (`mdf2004@zju.edu.cn`) and Xiaofan Li
(`lixf@hku.hk`). OpenAI Codex assisted with packaging, documentation, and test
scripts; the authors remain responsible for verification.

For bug reports, include the command, dependency versions, seed and traceback.
