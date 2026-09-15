# Reproduction guide

Run commands from the repository root. The wrapper defaults to CPU and one
thread; it starts only the requested job. It never attaches to author-server
training processes. Install `requirements-train.txt` before running models.

## Method names

| Manuscript | Command `--method` | Historical directory/class terminology |
|---|---|---|
| SA-LAC | `SA-LAC` | `sa_lac`, `SegmentAlignedHiLAC` |
| Entry-LAC / w/o both alignments | `Entry-LAC` | `lac_pure`; same architecture, entry bootstrap |
| Entry-SAC | `Entry-SAC` | `sac`, `LyapunovSAC(use_lyapunov=False)` |
| Entry-DDPG | `Entry-DDPG` | `ddpg`, genuine single-Q DDPG subclass |
| Event-SAC | `Event-SAC` | Task boundary retained, entire auxiliary branch removed |
| w/o L alignment | `Q-only` | `q_only`, task mask on, auxiliary mask off |
| w/o Q alignment | `L-only` | `l_only`, auxiliary mask on, task mask off |

`Q-only`/`L-only` describe controlled mask factors, not removal of entire
networks. The wrapper keeps these command tokens short; manuscript table names
remain the preferred presentation labels.

## Table 2: 500-episode benchmark

The following is a **long sequential experiment**, not a quick test:

```bash
set -e
for method in SA-LAC Entry-LAC Entry-SAC Entry-DDPG Event-SAC; do
  for seed in 101 202 303 404 505; do
    python scripts/run.py train --method "$method" --seed "$seed" --run-root runs/benchmark500
    if [ "$method" = Event-SAC ]; then
      python scripts/run.py eval --method "$method" --seed "$seed" --checkpoint 500 --run-root runs/benchmark500
    else
      python scripts/run.py eval --method "$method" --seed "$seed" --run-root runs/benchmark500
    fi
  done
done
```

The evaluator uses scenarios 9000--9019, deterministic actions, 500 steps and
the frozen final checkpoint. Evaluation records go under
`runs/benchmark500/two_auv/evaluation/`. The artifact verifier checks supplied
records, **not** this directory. Fresh-run values must be aggregated separately
and compared without expecting bitwise cross-device agreement.

## Table 3: common 400-episode controls

For a separate, comparable 400-episode run:

```bash
set -e
for method in SA-LAC Entry-LAC Q-only L-only Event-SAC; do
  for seed in 101 202 303 404 505; do
    python scripts/run.py train --method "$method" --seed "$seed" --episodes 400 --run-root runs/ablation400
    case "$method" in
      Q-only|L-only|Event-SAC)
        python scripts/run.py eval --method "$method" --seed "$seed" --checkpoint 400 --run-root runs/ablation400 ;;
      *)
        python scripts/run.py eval --method "$method" --seed "$seed" --run-root runs/ablation400 ;;
    esac
  done
done
```

The recorded SA-LAC/Entry-LAC ablation cells use the original episode-400
checkpoints from their longer runs. The training horizon does not alter the
SA-LAC trainer's per-step update schedule; these shorter runs offer a simple
fresh reproduction path, not replacement evidence for the archived cells.
Both continuation metrics are measured **before masking**, not forced to zero.
Episodes without a service have no boundary-value sample; average the defined
boundary samples within each seed, while retaining every episode for task metrics.

## Figure 4: diagnostic collection from a trained checkpoint

```bash
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
python research/experiments/reviewer_priority/collect_theory_diagnostics.py \
  --training-root runs/ablation400/two_auv/training/sa_lac \
  --output-root runs/ablation400/diagnostics \
  --checkpoint 400 --episodes 5 --steps 500
```

This collects reset events and non-arrival drift residuals. It does not
establish uniform critic comparison bounds or conditional expected drift.

## Radius-transfer records

The supplied 4/8/10 m CSVs retain all four methods, five seeds and 20 scenarios
(12000--12019). `verify_artifact.py` recomputes the paper's SA-LAC versus Entry-SAC
contrasts; `plot_trajectories.py` also makes the separate paired-effect preview.
There is an inherited metadata discrepancy: the evaluation protocol labels
`final_ep500`, but an old preview subtitle said 400 episodes. The portable
preview deliberately omits a checkpoint-budget label. A provenance check of
the original radius weights is still needed before claiming exact checkpoint
regeneration; recorded numeric evidence remains available and checked.

## Optional fleet extension (no recorded results bundled)

For each `n` in 3, 4; method in SA-LAC, Entry-LAC; seed in 101, 202, 303, 404, 505:

```bash
python scripts/run.py train --n-auv 3 --method SA-LAC --seed 101 --run-root runs/fleetstudy
python scripts/run.py eval --n-auv 3 --method SA-LAC --seed 101 --run-root runs/fleetstudy
```

Fleet evaluation uses scenarios 15000--15019. After all 20 jobs finish:

```bash
python research/experiments/scaling_event/summarize_fleet_r4.py --data-root runs/fleetstudy/fleet
```

The summarizer requires all 500-episode histories, all paired tests, protocol
records, and matching checkpoint hashes. It does not summarize a partial grid.
`ScalableEnv` adds valid multi-vehicle initialization and nonconflicting target
assignment; do not connect these results to the old two-AUV point as a pure
fleet-size causal comparison.

### Interrupted training

Only the fleet trainer supports validated **full-state** episode-boundary resume:

```bash
python scripts/run.py train --n-auv 3 --method SA-LAC --seed 101 --run-root runs/fleetstudy --resume
```

Check that the old worker is dead before resuming. Keep method, seed, fleet
size, total episode budget, steps and source files unchanged. Snapshots include
network/target weights, optimizer bindings, replay/PER, counters, environment,
and random generators. The last incomplete checkpoint interval may be replayed.
Use the same device/software environment. Ordinary two-AUV `.pt`/`.pth` weight
files are for inference, **not** exact training continuation.

An optional stronger comparison tool is
`research/experiments/scaling_event/verify_full_resume.py`: it compares two
trusted full-state files, including actual updates and replay, and writes a
requested JSON report. The package's small `tests/smoke_learning.py` checks a
serializer/RNG round trip, not an entire 500-episode resumed experiment.

## Metrics and known modeling details

- Units: distances in meters, step duration 1 s, simulated propulsion in W/J/kJ.
  For the two-AUV, 500-step training figure, total energy in kJ is numerically
  equal to mean per-AUV power in W; this identity is specific to that protocol.
- The inherited hover implementation repeats the service reward internally.
  Motion replay excludes hover transitions. Raw episode reward is not used as
  the main performance metric or as evidence for improved collection.
- Counts credit service initiation and data at entry, not completed delivery.
- Keep all five training seeds. Compute means/SD across seed averages, and
  paired intervals from the five seed differences, not 100 independent tests.
- The auxiliary critic is a sum of squares (nonnegative); this alone does not
  establish positive definiteness in tracking error or the theorem assumptions.

## Storage and safety

The release omits checkpoints and replay to stay small. New full-state fleet
checkpoints can be hundreds of MB per run. `outputs/`, `runs/`, `research/data/`,
and model file extensions are ignored by Git. Load only trusted local models;
Python-object checkpoints can execute code when deserialized.
