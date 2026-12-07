# Fresh learner diagnostics, 2026-12-07

The poor service-completion result is not explained by skipped training, non-finite checkpoints, entropy collapse, or deterministic evaluation alone. The trained continuation policies obtain **higher discounted motion reward while completing far fewer services** in these inexpensive probes. This establishes a reward/throughput ranking reversal for the tested policies and scenarios. It supports an incentive mismatch explanation, while leaving additional approximation and optimization errors possible. It does not establish optimality of either policy or general inferiority of SMDP continuation.

Only this audit's script, JSON, and report were created. No historical training source, checkpoint, result, formal reply, or supplement was changed. The CPU-only run took 428.00 seconds and performed no training. Raw measurements and aggregates are in `FAIRNESS_LEARNING_20261207.json`; The author-environment probe script uses the full checkpoints and replay buffers, which are not included in this compact release; the raw probe records and aggregates are included. The aggregation function was independently rerun against the recorded raw measurements and matched exactly.

The inspection covers all 10 completed runs, all 20 agents, their final 100,000-record replay buffers, and checkpoint temperatures at episodes 10/50/100/200/300/400/500. Critic and policy statistics use 2,048 uniformly selected replay states per agent; macro-transition statistics use every retained macro. A stochastic Bellman successor probe uses one action sample per macro. The 40 rollout probes cover both variants, all five training seeds, deterministic and stochastic actions, and two common scenarios (9000/9001), each for 500 steps without current.

These CPU probes are diagnostic and are **not replacements for the existing formal evaluation**. Numeric execution paths can change trajectories: the segment seed101/scenario9000 probe completes 13 services, versus 12 in its formal CUDA result. The probe sample is too small for a new headline performance claim.

## Budget and hyperparameters

All 20 agents have exactly **249,001 optimizer updates**. Both variants use the same 1,000-motion-record random-action warm-up, one optimizer call per nominal simulator step after warm-up, batch size 256, replay capacity 100,000, actor/Q learning rates 0.0003, L learning rate 0.0001, gamma 0.99, tau 0.005, initial entropy temperature 0.2, and target entropy -2. Both use alpha3 0.1, initial dual 0.05, dual learning rate 0.00005, dual cap 5, and dual warm-up 5,000 updates. The actor's L terms begin after 2,500 updates. Upload tails add no optimizer calls.

The explicit settings match `icassp2027_rewrite/experiments/phase1_multiseed/train_salac.py`; remaining settings come from `HiLACAgent` defaults. No continuation-specific hyperparameter search is documented in the fresh runner/configs. This supports “matched inherited settings,” not “both learners separately tuned to comparable optimization quality.” The inspected files do not establish which objectives any historical tuning used. Matching optimizer counts is a valid budget control; it is not a convergence test.

## Learning curves and final checkpoints

Mean upload **initiations** per training episode, averaged across five seeds:

| Training episodes | Segment | Continuation |
|---|---:|---:|
| 1–50 | 1.244 | 0.660 |
| 51–100 | 7.576 | 1.284 |
| 101–150 | 16.176 | 1.176 |
| 151–200 | 20.976 | 0.964 |
| 201–250 | 22.424 | 0.668 |
| 251–300 | 23.120 | 0.492 |
| 301–350 | 22.220 | 0.472 |
| 351–400 | 21.816 | 0.428 |
| 401–450 | 21.004 | 0.472 |
| 451–500 | 21.528 | 0.464 |

The continuation deficit is already present during stochastic training and persists late in training. Its final 50-episode rate is below its early peak. These observations do not justify assuming that merely extending the same training protocol will resolve the deficit.

Final statistics below average the 10 agents within each variant unless described as ranges or totals:

| Diagnostic | Segment | Continuation |
|---|---:|---:|
| Finite actor/Q/L network parameters | All | All |
| Temperature range | 0.538–0.902 | 0.574–0.835 |
| Sampled action entropy estimate | -1.973 | -1.945 |
| Deterministic action components with absolute value >0.99 | 2.720% | 0.657% |
| Mean Q on replay | -596.02 | -1659.98 |
| Range of sampled Q | -6290.85 to 34.89 | -7368.63 to -1280.63 |
| Mean L on replay | 7.935 | 7.962 |
| Maximum sampled L | 53.125 | 51.579 |
| Final dual variables | All zero | All zero |
| Last-100-update mean Q loss | 63.24 | 390.43 |
| Replay reward mean | -29.97 | -19.25 |
| Replay target distance mean (m; observed state) | 41.26 | 24.40 |
| Replay distance in [10,30) m | 35.43% | 78.79% |
| Deterministic policy speed on replay (m/s) | 1.552 | 1.311 |
| Retained arrival macros / 1,000,000 records | 24,293 | 460 |

Temperatures and sampled entropy remain on comparable scales. Action saturation is less frequent for continuation. Its more negative Q scale is consistent with its continuing negative reward stream; the final checkpoint does not show numerical explosion. However, its Q loss is larger, rare arrival macros have substantial residuals, and neither finite parameters nor a bounded final Q proves stable learning throughout training. L targets are explicitly clipped at 50, so bounded L is partly imposed by implementation. All-zero duals do not remove the separate fixed L regularizer and do not demonstrate an independent Lyapunov benefit.

## Actual-policy reward versus completion

Each row averages 10 probes (five training seeds times two common scenarios). Reward is the sum over both AUVs of `0.99**t * motion_reward` over the 500 nominal clock steps, with zero reward during forced upload. This excludes the SAC entropy bonus and is a finite-horizon diagnostic, not the exact infinite-horizon soft objective.

| Mode | Policy | Completed services | Discounted motion reward | Mean speed (m/s) | Motion time 6–15 m from target |
|---|---|---:|---:|---:|---:|
| Deterministic | Segment | 22.50 | -5145.41 | 1.503 | 24.34% |
| Deterministic | Continuation | 0.30 | **-4504.13** | 1.301 | 28.53% |
| Stochastic | Segment | 23.20 | -5254.33 | 1.527 | 23.09% |
| Stochastic | Continuation | 0.30 | **-4287.37** | 1.299 | 61.67% |

Continuation earns higher reward in **19 of 20 paired comparisons**, including all 10 stochastic comparisons, while completing fewer services in all 20. Mean paired reward advantages are +641.29 (deterministic) and +966.96 (stochastic). Stochastic action selection does not rescue throughput. It improves continuation's reward and changes its trajectory geometry: the last-100-step target distance averages 17.82 m with stochastic actions versus 48.53 m deterministically. The stochastic policy's mean heading alignment with the target is 0.116, compared with 0.896 for the segment policy; low radial progress is consistent with moving around nearby targets. The environment's minimum speed is 1.2 m/s, so “stationary stalling” would be inaccurate.

A concrete example is training seed101/scenario9001 with stochastic actions. Continuation completes zero services versus segment's 21, but earns -4589.08 versus -5732.73. Continuation spends 65% of its motion observations 6–15 m from the target. Over its last 100 steps, mean distance is 10.81 m and minimum distance 6.94 m; the service radius is 6 m. Thus the learned policy can remain nearby without entering, even under stochastic execution.

## What the value targets indicate

The reward contains `-0.5 * target_distance`, a +15 entry bonus, energy cost, and overflow cost. Finishing a service changes the target and can expose a much larger distance penalty. Across all 460 continuation arrival macros retained in final replay, immediate reward averages **+4.73**, successor target distance **45.49 m**, and discounted successor soft value **-1763.84**. The resulting Bellman target averages **-1759.11**. For the segment control the corresponding arrival target averages **+5.38**, since its continuation discount is zero.

The continuation critic predicts -1613.38 on these arrival samples and has mean absolute one-sample TD residual 205.51 (segment 13.41). This highlights both the radically different target scale and limited fit on rare successful entries. It does not prove that all actions avoiding entry have higher true value, nor does it separate reward incentives from extrapolation error. Comparing raw Q values between different objectives also cannot establish which algorithm is better.

The rollout ranking reversal is stronger evidence than the Q magnitudes: the actual trained policies can improve the inspected continuing reward while doing worse on the mission metric. The independent reward-sanity experiment commissioned in parallel can test the same issue using controlled policies.

For a fair 70C6 interpretation, retain the fixed-budget negative result with its exact objective and inherited hyperparameters, and describe these diagnostics as evidence that the reward/metric mismatch contributes to the result. The observed 20.46 versus 0.12 formal completion gap should not be presented as proof of general SMDP inferiority or as a clean isolation of an independent Lyapunov effect. A claim about mission-optimal continuation would require a common mission-aligned objective and credible optimization/tuning evidence. No additional large training run was started for this audit.
