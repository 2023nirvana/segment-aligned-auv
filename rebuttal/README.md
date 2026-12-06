# Supplementary derivations and additional evaluation

**Snapshot: 6 December 2026.** The frozen-policy evaluation is complete: 90 jobs,
1,800 episodes. The new duration-correct post-upload continuation comparison is
still training and has no completed comparison result in this snapshot.

- **[English supplementary PDF](supplementary.pdf)**
- **[中文补充材料 PDF](supplementary_CN.pdf)**
- [English LaTeX source](supplementary.tex) / [中文 LaTeX source](supplementary_CN.tex)
- [All 90 completed evaluation records](raw_results.zip)
- [Seed summaries](experiments/results/seed_summary.csv),
  [paired differences and intervals](experiments/results/paired_effects.csv), and
  [factorial effects](experiments/results/factorial_effects.csv)

The document expands every methodology symbol and coefficient, derives the
reference reset and return relations, proves the conditional tracking bound
and service-count identity, and reports completed collection outcomes with
paired uncertainty. It also specifies the ongoing continuation comparison.

## Completed collection outcomes

Nominal environment, 500-episode checkpoints, five training seeds and 20 common
500-step scenarios per seed:

| Method | Completed services, mean ± SD | Completed-batch payload, Mb |
|---|---:|---:|
| **SA-LAC** | **22.70 ± 1.15** | **21.81 ± 0.97** |
| Entry-LAC | 19.31 ± 1.48 | 19.67 ± 1.04 |
| Entry-SAC | 18.44 ± 1.05 | 19.03 ± 1.01 |
| Event-SAC | 20.65 ± 4.43 | 20.38 ± 3.56 |

The paired 95% intervals for SA-LAC's completed-count and completed-payload
gains exclude zero against both entry baselines. Lower sensor residuals and
overflow accompany these gains. Both tested nonzero current settings preserve
the gains against the entry baselines without retraining. The supplement
reports all contrasts, including the unresolved independent auxiliary effect.

Completion follows the original simulator's upload timers; it is not a
packet-acknowledgment measurement. The payload ledger separates completed
batches, pending payload, residual sensor buffers, overflow and uncredited
clearing. Reported 95% intervals are individual paired intervals across five
training seeds.

## Inspect and reproduce the results

From this directory, with the repository's plotting dependencies installed:

```bash
python -m zipfile -e raw_results.zip experiments/results
python experiments/summarize_completion.py
```

This recalculates seed means, paired intervals and factorial effects from
per-episode records, verifies the archived initiation means, and regenerates
the four figures and the English results fragment. The statistical replication
unit is the training seed. There is no checkpoint selection using these tests.
The raw archive omits only the server-specific output-path metadata; numerical
records and source/checkpoint hashes are retained.

The 400-episode factorial and historical post-upload records remain separate
from the 500-episode main comparison. The historical post-upload trainer
discarded pending transitions at the rollout cutoff; its result is **not**
used as evidence about a correctly implemented continuation learner.

Compile the English source with `pdflatex supplementary.tex` three times.
The Chinese source uses `xelatex supplementary_CN.tex`, `ctex`, Latin Modern
and Noto CJK fonts. The translated prose preserves formulas, symbols, method
names and the figure artwork.

This folder contains the supplement, completed numerical evidence and plotting
sources. Training checkpoints, replay buffers, raw reviewer comments and
internal author notes are not part of this release. This is supplementary
research material; acceptance or publication by the conference is not claimed.
