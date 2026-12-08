# ICASSP 2027 Rebuttal & Supplementary Materials

**[Full English Supplementary Materials — PDF](supplementary.pdf)** · **[完整中文补充材料](supplementary_CN.pdf)**

**[Read the Author Response online](RESPONSE.md)** · [Response PDF](rebuttal.pdf) · [Submission TXT](rebuttal_submission.txt) · [中文回复](RESPONSE_CN.md)

**Quick navigation:** [Reviewer guide](#reviewer-guide) · [Completed outcomes](#archived-policy-completed-collection-outcomes) · [Continuation audit](#reward-compatibility-and-learned-policy-diagnostics-s64) · [Figure gallery](#figure-gallery) · [Reproduce results](#inspect-and-reproduce-the-results)

## Reviewer guide

Page numbers refer to the **18-page English supplementary PDF**. The full PDF contains the derivations; the guide below provides quick entry points.

| Reviewer | Supplementary sections | English PDF pages |
|---|---|---|
| **7D29** | **S1:** notation, units, coefficients; **S2:** boundary derivations; **S3.2–S3.3:** conditional bound | **2–7** |
| **460F** | **S4.1:** initiated/completed identity; **S3.2–S3.3:** assumptions and proof; **S6.1:** completed outcomes | **6–7, 11** |
| **70C6** | **S2.2–S2.3:** terminal/SMDP semantics; **S3.1:** fixed regularizer; **S6.1:** currents and attribution; **S6.3–S6.4:** continuation and reward audit | **5–6, 13–18** |
| **A7EC** | **S6.1:** completed payload, residual buffers, overflow and secondary metrics; **S3.2–S3.3:** conditional scope | **6–7, 11–12** |

**Snapshot: 7 December 2026.** All formal additional evaluation is complete: 120 jobs,
2,400 episodes. The archived-policy evaluation accounts for 90 jobs and 1,800
episodes. The fresh segment/post-upload comparison adds 30 jobs and 600 episodes,
after all ten training runs completed 500 episodes each.
Separate CPU diagnostics add 40 learned-policy probes and controlled reward
checks; these are not pooled with the formal performance results.

- **[English supplementary PDF](supplementary.pdf)**
- **[中文补充材料 PDF](supplementary_CN.pdf)**
- [English LaTeX source](supplementary.tex) / [中文 LaTeX source](supplementary_CN.tex)
- [All 120 completed evaluation records](raw_results.zip)
- [Seed summaries](experiments/results/seed_summary.csv),
  [paired differences and intervals](experiments/results/paired_effects.csv), and
  [factorial effects](experiments/results/factorial_effects.csv)
- Verified per-run training budgets: [CSV](training/training_budget_summary.csv) /
  [JSON](training/training_budget_summary.json)
- Reward-compatibility audit: [report](audit/FAIRNESS_OBJECTIVE_20261207.md) /
  [JSON](audit/objective_sanity_20261207.json)
- Learned-policy audit: [report](audit/FAIRNESS_LEARNING_20261207.md) /
  [JSON](audit/FAIRNESS_LEARNING_20261207.json)

The document expands every methodology symbol and coefficient, derives the
reference reset and return relations, proves the conditional tracking bound
and service-count identity, and reports completed collection outcomes with
paired uncertainty. It also reports the completed matched continuation comparison.

## Archived-policy completed collection outcomes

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

## Fresh matched continuation comparison: inherited-reward diagnostic (S6.3)

These newly trained controls use the same trainer, architecture and auxiliary
learning settings, with five matched training seeds and 20 evaluation scenarios
per seed in each of three current conditions. Each run completed 500 training
episodes, 250,000 nominal environment steps and 249,001 optimizer updates per
AUV. The nominal results below are separate from the archived-policy table above.

| Fresh control | Completed services, mean ± SD | Completed-batch payload, Mb |
|---|---:|---:|
| **SA-LAC (retrained segment control)** | **20.46 ± 3.51** | **19.959 ± 3.109** |
| Duration-correct post-upload continuation | 0.12 ± 0.08 | 0.084 ± 0.053 |

Segment minus continuation gives **20.34 [16.05, 24.63]** completed services and
**19.87 [16.06, 23.69] Mb** completed payload (mean [paired 95% CI]). All five
seeds favor segment learning on both outcomes. Gains also remain positive under
both tested nonzero current settings. All of these records are retained. They
describe two protocols under the inherited motion reward and training budget;
the reward audit below prevents interpreting the gap as proof of boundary
superiority over a competitive mission-continuation learner.

Continuation uses elapsed discounting and complete post-upload states. Its
11–66 extra simulator steps per training run resolve uploads at rollout cutoffs;
these steps add no motion replay or optimizer updates. Evaluation stops at
step 500. Common seeds share initialization, but trajectory-dependent random
number consumption means subsequent arrival streams need not match. Both
seed-505 runs resumed from learner checkpoints at episode boundaries; full
simulator state was not restored, so exact uninterrupted trajectories are not
claimed.

## Reward compatibility and learned-policy diagnostics (S6.4)

The controlled objective probe finds that approaching a target and then moving
outside its service radius completes zero services but earns higher discounted
motion reward than repeatedly serving at the same minimum speed (18.2 services
on average). The comparison holds in all five diagnostic scenarios; including
two faster serving policies gives 15 of 15 reward-ranking reversals. These
policies use exact positions and are objective probes, not observation-fair
performance baselines.

The separate 40-episode CPU probe tests the actual learned policies, both
deterministically and stochastically. Continuation averages 0.30 completed
services in either mode, versus 22.50/23.20 for segment learning, yet earns
higher discounted motion reward in 19 of 20 paired comparisons. These probes
exclude the entropy bonus and do not replace the formal CUDA evaluation.
The audit finds complete training, finite checkpoints and comparable entropy
scales; deterministic action selection alone does not explain the deficit.
Reward/metric mismatch contributes to the observed result, while approximation
and optimization errors remain possible.

For reviewer 70C6, the supplement addresses terminal-mask/SMDP semantics
(S2.2–S2.3), the active fixed auxiliary regularizer (S3.1), completed outcomes
and currents (S6.1), and duration-correct continuation with its objective audit
(S6.3–S6.4). Independent Lyapunov performance gains remain unresolved, and the
current comparison does not establish a competitive continuation baseline under
a common mission-aligned objective. Training is complete; the diagnostics do
not justify assuming that more epochs of the unchanged protocol would resolve
this mismatch. All original numerical results remain available.

## Figure gallery

These previews are the same figures included in the supplementary PDF. The PDF captions and tables specify their statistical interpretation.

### Completed services and payload — S6.1, p. 11

![Completed services and payload: all five seed means with uncertainty](experiments/figures/completed_services.png)

### Current-disturbance evaluation — S6.1, p. 13

![Frozen-policy evaluation across circulation multipliers](experiments/figures/current_robustness.png)

### Q/L alignment effects — S6.1, p. 14

![Factorial effects and paired intervals](experiments/figures/factorial_effects.png)

*The auxiliary-effect intervals do not establish an independent Lyapunov gain.*

### Training diagnostic — S6.4, p. 18

![Service initiations during training, all five seeds](experiments/figures/training_health.png)

*Training initiations are distinct from completed-service evaluation. Read this curve together with the reward-compatibility audit; the continuation deficit is not presented as proof of general SMDP inferiority.*

<details>
<summary>Additional figures: payload accounting and inherited-reward continuation</summary>

![Payload ledger, including separately reported uncredited clearing](experiments/figures/payload_accounting.png)

![Fresh inherited-reward comparison, interpreted as a diagnostic](experiments/figures/fresh_post_upload.png)

</details>

## Inspect and reproduce the results

From this directory, with the repository's plotting dependencies installed:

```bash
python -m zipfile -e raw_results.zip experiments/results
python experiments/summarize_completion.py
```

This recalculates seed means, paired intervals and factorial effects from
per-episode records, verifies the archived initiation means, and regenerates
the six figures (including the training-health audit), the English evaluation results fragment, and the training
results fragment in both English and Chinese. The recorded budget summaries
supply the per-run training counts. The statistical replication unit is the
training seed. There is no checkpoint selection using these tests.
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
