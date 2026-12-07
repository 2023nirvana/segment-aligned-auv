# Objective and baseline fairness audit — 2026-12-07

**Verdict:** the duration bookkeeping can be correct while the comparison remains too weak to establish superiority over a competitive mission-continuation baseline. The fresh result is a valid, narrow comparison of two inherited-reward learning protocols. A new same-simulator probe establishes a concrete concern: the continuing *task reward itself* can rank a policy that deliberately completes no services above policies that complete many. Consequently, 20.46 versus 0.12 completed services cannot, by itself, be interpreted as evidence that a correctly specified mission learner benefits from terminating Q at service entry.

This audit does **not** identify another replay/loading bug and does **not** establish that the trained continuation policy learned to orbit. Its new evidence is objective/metric misalignment, independent of the previous implementation audit. No training or GPU evaluation was run; historical simulator, training code, checkpoints, evaluation results, and released text were not edited.

The following audit separates transition correctness from objective compatibility.

## What 70C6 actually requested

The actual review in `source_reviews/reviews_original.txt` asks for completed transfers and a baseline that correctly handles post-upload continuation. It also asks whether the benefit mainly comes from Q bootstrapping, given the smaller L-alignment effect and inactive final drift penalty. This is a request for an informative continuation comparison; it does not imply that any duration-correct implementation, regardless of objective incentives or learning health, is a strong mission baseline.

## New executable evidence: the reward can prefer avoiding service

Probe and complete raw output:

- `audit/objective_sanity_20261207.py`
- `audit/objective_sanity_20261207.json`

Run: `python rebuttal/audit/objective_sanity_20261207.py` from the repository root. The released `core/env.py` is byte-identical to the archived simulator used for these measurements. Observed runtime: 93.46 seconds on CPU. The script uses the unmodified archived `Env`, including its movement, buffer evolution, service timers, reassignment, power and reward calculations. It creates one simulator with constructor seed 17001, then uses all five predeclared scenario seeds 9000–9004 for geometry and initial buffers. These are diagnostic scenarios, **not** a re-evaluation of the published scenario files. For every scenario, each hand policy starts from a clone of the identical simulator and restores the identical NumPy RNG state. There is no near-target repositioning or seed selection.

The policies are: move toward the assigned target and then keep the motion endpoint on a 6.1 m circle, outside the 6 m service boundary, at the legal minimum speed 1.2 m/s; or repeatedly move straight toward assigned targets and complete service, at speeds 1.2, 1.7, or 2.2 m/s. Orbiting uses exact chord geometry with legal speed and heading actions; it does not freeze or teleport the AUV. Forced hover behavior and next-target selection are the same simulator behavior for all policies.

**These policies have privileged access to exact positions. They are controlled objective probes, not observation-fair performance baselines.** The comparison evaluates the task-reward component; it does not assign differential entropy to deterministic policies or claim to solve the entropy-regularized RL problem.

All values below use T=500 and gamma=0.99, with the original movement reward and zero reward during forced upload. Completed services are totals for both AUVs; returns are averaged over the two AUVs and then over scenarios. Higher return is better.

| Hand policy | Mean completed services | Mean discounted motion return | Mean undiscounted motion return |
|---|---:|---:|---:|
| Approach, then orbit at 6.1 m; speed 1.2 | 0.0 | -2117.83 | -6162.74 |
| Repeatedly serve; speed 1.2 | 18.2 | -2867.71 | -12366.64 |
| Repeatedly serve; speed 1.7 | 29.2 | -3159.64 | -14052.69 |
| Repeatedly serve; speed 2.2 | 39.6 | -4247.01 | -19767.77 |

Orbiting has higher discounted task return in **all 15** scenario-by-serving-speed comparisons. This is not a statistical claim about a population or a claim about the best possible serving policy. It is a reproducible counterexample to treating this continuing reward as a reliable proxy for completed service.

The strongest matched-action-scale comparison is minimum-speed orbit versus minimum-speed service:

| Scenario | Orbit completions | Serve completions | Orbit return | Serve return | Orbit advantage |
|---|---:|---:|---:|---:|---:|
| 9000 | 0 | 15 | -3777.43 | -4141.79 | +364.36 |
| 9001 | 0 | 21 | -1610.89 | -2284.56 | +673.67 |
| 9002 | 0 | 17 | -1682.13 | -2610.26 | +928.13 |
| 9003 | 0 | 21 | -2152.55 | -2729.41 | +576.86 |
| 9004 | 0 | 17 | -1366.15 | -2572.53 | +1206.38 |

The mechanism is visible in the actual reward components. Relative to minimum-speed service, orbiting improves discounted distance penalties by **821.70** per AUV on average. Serving earns a discounted entry bonus of only **26.23**, and reduces discounted motion-energy penalties by **29.68** through forced zero-reward upload intervals. Its newly assigned targets are 59.53 m away on average. These quantities explain most of the 749.88 mean return inversion; collision/overflow terms account for the remainder.

### Why this incentive exists in the source

`_archive/modified_code/env.py:435–467` implements

`r = -0.5 * distance_to_current_target + 15 * service_entry - 0.08 * propulsion_power - collision/boundary/overflow penalties`.

`env.py:385–409` then changes the reference target on completion. The next target can be far away; its entire absolute-distance running penalty is included in the continuing Q return. The source does not implement the distance term as a duration-aware potential difference with a compensating target-reset term. Thus one cannot assume that this shaping preserves a completed-service objective. The fixed-segment return suppresses those later-target costs at entry and supplies a much stronger local incentive to finish the present target.

At minimum speed, the implemented power is 66.94 W. Away from collisions and overflow, a 6.1 m orbit receives approximately `-0.5*6.1 - 0.08*66.94 = -8.405` per motion step. That is a physically attainable low-cost alternative to accepting repeated excursions to distant new targets. The positive +15 entry reward does not by itself remove the alternative. The probe also shows the inversion without discounting over the same 500 steps, so it is not merely a gamma=0.99 effect.

The proper inference is **verified objective misalignment and a plausible contributor to baseline weakness**. Establishing the learned failure mechanism still requires rollout traces or branch tests of the learned policy, task-return comparisons for its checkpoints, and critic diagnostics. A boundary-stuck, directionally collapsed, or poorly fitted policy would have a different immediate explanation.

## Remaining fairness dimensions

| Dimension | Code evidence | Judgment |
|---|---|---|
| Physical environment, network, local reward and auxiliary cost | `training/train_audited.py:62–78,103–121`; same agent class | Matched for a boundary-protocol ablation. Matching local reward does not match the optimized return across different terminal masks. |
| Elapsed-time continuation | `train_audited.py:40–44,123–132,137–164`; `smdp_continuation_agent.py:186–193` | Correctly forms `r_entry + gamma^(1+h) V(s_post)` for the explicitly zero-upload-reward objective. No new off-by-one or omitted reward defect is asserted. |
| Entropy timing | `smdp_continuation_agent.py:190–193,245–249`; `hilac_agent.py:87–89,326–335` | Entropy appears at actual motion decisions and is discounted to the post-upload decision. A forced, noncontrolled hover need not receive a policy-entropy term. Target entropy defaults to -2, with automatic temperature. This convention is coherent; there is no evidence here of an entropy-timing bug. Equal settings do not demonstrate that temperature adaptation is healthy or well tuned for both objectives. |
| Lyapunov cost/drift | `train_audited.py:110,120–121`; macro fields at 42–44; `smdp_continuation_agent.py:251–259` | Both use segment L targets and disable entry drift. Final lambda=0, already verified elsewhere, leaves a fixed 0.001 L regularizer. The comparison does not isolate an independent Lyapunov gain. The near-target cost also emphasizes proximity, not completed mission work (`lac_core.py:224–258`). |
| State sufficiency | `env.py:173–206`, versus reassignment `385–400` and upload timer `train_audited.py:115` | The eight-dimensional observation contains relative neighbor position, current-target displacement, own position, a boundary flag and aggregate overflow count. It omits the sensor map, individual queues/arrival rates, other AUV targets/modes, and episode clock. Post-upload targets and duration depend on hidden variables. The critic is a feedforward observation-value approximator for a partially observed mission; correcting duration does not make that observation Markov. Same observations are fair for an ablation but limit claims about a competitive general SMDP baseline. |
| Horizon and resets | `train_audited.py:93–99,120–121,137–164`; evaluation stops at 500 | Continuing bootstraps at the artificial rollout limit are coherent for an infinite/continuing objective. Completion within T=500 is a different evaluation objective. For a truly finite mission, remaining time and terminal treatment would need to be specified. This is an objective distinction, not a newly established truncation implementation bug. |
| Budget and tuning | Recorded final run budgets; shared hard-coded configuration at `train_audited.py:64–67` | All five seeds and equal 249001 updates per AUV support a fair fixed-budget comparison. One shared inherited configuration is not evidence of equal effective tuning or convergence. A near-zero result needs learning-health and modest validation-only tuning evidence before calling the baseline competitive. |

The earlier resume/environment caveat remains separate. It does not account for the all-seed objective counterexample above and is not promoted as the explanation for the continuation result.

## Baseline coverage and what would convince a reviewer

| Baseline class | Included? | Expected relevance | Action |
|---|---|---|---|
| Architecture/budget-matched self-control | Yes: fresh segment versus post-upload Q continuation | Directly addresses event-boundary semantics | Retain with its narrow objective and fixed-budget interpretation. |
| Canonical entropy actor-critic | Existing Entry-SAC/Event-SAC, but not a demonstrated healthy completion-oriented SMDP-SAC | Helps separate L from Q and verifies a familiar learner | Add/validate a post-upload SAC version when assessing mission-continuation performance. |
| Simple geometry controller | No observation-fair result established in this audit | Reveals whether the learned task is solved meaningfully | Evaluate target pursuit using the same observed target displacement and action bounds; report completed bytes/services and energy. Do not substitute this privileged probe as that result. |
| Competitive mission-continuation baseline | Not established by the current same-reward control | Central to a strong response to 70C6 | Use a completion/delivery-aligned return, accurate elapsed-time transitions, explicitly stated hover costs, and an adequate observation/history. Tune on validation scenarios with a disclosed bounded search. |
| Strongest domain-specific method | Not checked by this local code audit | Relevant only if broad SOTA claims are made | Avoid claiming coverage of all semi-Markov or IoUT methods without a separate literature and implementation comparison. |

Recommended sequence:

1. **Retain, relabel, and qualify the existing comparison.** Describe it as a duration-correct continuation control under the inherited motion reward and observation, at the common 500-episode budget. Do not call its collapse evidence that semi-Markov continuation itself is inferior. This can still answer the narrow question of what happens when that continuation is added to the submitted learner.
2. **Connect the diagnostic to the actual learned policies.** On paired scenarios, report discounted motion return, distance-to-target and boundary behavior, service count, alpha/entropy and critic calibration. Orbiting in the hand-policy probe is not evidence that the neural agent follows that policy. If the failed learner also has much worse task reward, optimization failure remains an additional explanation.
3. **Create a separately named mission baseline, without silently rewriting the old experiment.** Prefer completion or delivered-payload utility with explicit energy/time costs. Aggregate all intended interval rewards, including hover costs if they belong to the mission objective, and discount completion utility at its actual completion time. If dense shaping is used, implement and check the appropriate duration-aware potential difference, including target resets. Train an ordinary SMDP-SAC control with adequate observations or a stated history/recurrent model. This answers a different and more practically meaningful question than the inherited-reward ablation.
4. **Demonstrate baseline health with modest, symmetric validation effort.** Check a small, disclosed range of gamma/reward scale/temperature or learning-rate settings, with selection on held-out validation scenarios and the final paired tests untouched. Provide reward and completion learning curves. More epochs of the unchanged misspecified objective alone do not resolve the concern.
5. **Keep the Lyapunov claim separate.** Use the existing factorial Q/L ablations and Event-SAC comparison, with their uncertainty, to answer 70C6's attribution question. A post-upload Q-only change with segment L in both arms cannot prove that L produces the observed advantage.

Suggested calibrated interpretation: “The duration-correct post-upload control performs poorly at the matched budget under the inherited motion reward. A separate diagnostic shows that this reward can favor avoiding service over repeatedly completing transfers, so the result is evidence about the specified boundary-learning protocols, not a general failure of semi-Markov mission learning.”
