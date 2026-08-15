# Benchmark validity and fairness audit

This document separates reproducible observations from claims the current evidence does not
support. It should accompany every public result image or table.

## Executive finding

The three tracks are useful development tests, but they are **not currently one uniform,
equal-condition benchmark suite**. Re-running the same commands can test reproducibility; it
cannot turn a repeatedly used development set into an untouched holdout.

| Track | Data/split integrity | Scoring integrity | Compute parity | Independent holdout | Publication status |
|---|---|---|---|---|---|
| DABstep compact 20 | Mixed: 10 public dev + 10 local extension | Local approximation; extension labels local | Agent tools and historical inputs differ | No | Development only |
| InfiAgent ML20 | Official public files, custom fixed subset | Released exact-match labels, but partial answer coverage | Only VisorEngine recorded | No | Development only |
| OpenML first30/fold0 | Official train/test indices | Shared deterministic test metrics | No: historical VisorEngine was uncapped/multicore | No | Paired development comparison |

## DABstep findings

1. The upstream benchmark has more than 450 tasks. The local 20-task track is not an official
   20-task split.
2. IDs `5, 49, 70, 1273, 1305, 1464, 1681, 1753, 1871, 2697` are public dev tasks with public
   answers. The other 10 are official questions with locally calculated answers.
3. The bundled scorer is inspired by DABstep’s hybrid scorer but is not the official code.
4. The historical VisorEngine adapter converted JSON rule files into internal CSV tables and
   explicitly surfaced two fee-calculation rules. Other agents received the original JSON and
   manual. The information was derived from public source material, but presentation and hints
   were asymmetric. Therefore the 95% combined result is not an equal-input comparison.
5. Providers also had different tools: hosted code execution versus a local read-only SQL tool.
   That is acceptable only when the unit under comparison is the complete agent system and the
   tool difference is disclosed.
6. These tasks were repeatedly used during engine development. They are not an untouched test.

### Safe DABstep reporting

- Report the public dev10 and local extension10 separately.
- Call the score a local development score until the official evaluator accepts a submission.
- Never present the combined local score as an official DABstep score.

## InfiAgent-DABench ML20 findings

1. The subset is custom, deterministic, and selected without looking at answers or scores.
2. It contains 5 easy, 5 medium, and 10 hard questions across 20 different source CSV files.
3. The official public label file contains one scored answer atom for 14 tasks and two atoms for
   6 tasks. Some source questions request additional outputs not present in those labels.
4. The current snapshot contains only VisorEngine, so it is not a competitive comparison.
5. The data is marked CC BY-NC 4.0 upstream. Commercial publicity or service evaluation may
   require permission; this is a licensing issue to review with counsel, not a metric issue.

### Safe InfiAgent reporting

Report the exact question-pass and released-atom counts from the generated sanitized snapshot.
Do not translate that number into “completed the same percentage of every requested analysis”;
the released labels do not establish that claim.

## OpenML first30/fold0 findings

### What is sound

- The task IDs are pinned before evaluation: the first 30 tasks in canonical OpenML-CC18 order.
- All systems use OpenML’s official repeat 0, fold 0 train/test indices.
- Test labels remain outside model selection.
- All systems are evaluated by the same local metric functions.
- Rankings use only task/folds completed by every represented system.
- The current canonical snapshot contains a single complete 30-task VisorEngine run and a
  single complete AutoGluon run. FLAML’s canonical 30 tasks were resumed across three run IDs.

### What is not equal

- OpenML-CC18 contains 72 tasks and normally supports repeated/folded evaluation. This track is
  only 30 tasks × one fold.
- FLAML and AutoGluon receive a 300-second per-task ceiling and one CPU.
- The historical VisorEngine adapter receives no explicit 300-second ceiling, and its estimator
  catalogue can use all CPU cores. Runtime comparisons are therefore not equal-resource.
- FLAML is intentionally restricted to random forests and extra trees. AutoGluon uses a custom
  GBM/RF/XT/KNN portfolio with `medium_quality`; neither number represents every capability of
  those products.
- The 30 tasks were repeatedly examined while improving the ML extension. The final run is one
  clean run, but model-development decisions were informed by earlier test results.

### Metric definitions

- Binary classification: ROC AUC; higher is better.
- Multiclass classification: log loss is reported, while `benchmark_score = -log_loss`; higher
  is therefore better.
- Task win: highest `benchmark_score` for that common task/fold, with numerical ties counted.
- Mean rank: average within-task rank; **lower is better**.
- Runtime: fit/search plus prediction/evaluation adapter time, excluding OpenML download time.

## Current sanitized snapshot

<!-- GENERATED_VALIDITY_SNAPSHOT_START -->
### DABstep

| System | Public dev10 | Local extension10 |
|---|---:|---:|
| VisorEngine | 90% | 100% |
| Kimi | 80% | 60% |
| GPT | 70% | 60% |
| Claude | 60% | 60% |
| Qwen | 40% | 50% |
| DeepSeek | 30% | 10% |
| Gemini Pro | 0% | 0% |

Gemini’s zero is a provider file/context capability failure in this harness, not evidence of zero general data-analysis ability. Several other provider rows also include failed requests.

### InfiAgent ML20

VisorEngine: 19/20 exact question passes; 25/26 released answer atoms correct. No competing system has yet been run in this custom track.

### OpenML

| System | Unique wins | Ties | Mean rank ↓ | Mean runtime/task |
|---|---:|---:|---:|---:|
| VisorEngine Light | 19 | 0 | 1.43 | 12.67 s |
| AutoGluon | 8 | 1 | 2.05 | 14.00 s |
| FLAML | 2 | 1 | 2.52 | 302.71 s |

The accuracy/rank table is valid as a paired development observation. The runtime table is descriptive only because compute resources and stopping rules differ.
<!-- GENERATED_VALIDITY_SNAPSHOT_END -->

## Publication-grade next run

1. Freeze a source commit, dependency lock, model identifiers, prompt, hardware profile, and
   retry policy before seeing new results.
2. Route all systems through the same public files and output contract. Do not add
   system-specific explanatory hints.
3. For OpenML, use an untouched task set (preferably the remaining 42 CC18 tasks) and then the
   full 10 official folds. Apply the same CPU count and 300-second wall-clock budget to every
   system.
4. For DABstep, make one frozen submission to the official evaluator/leaderboard. Do not tune on
   the hidden result and resubmit repeatedly.
5. For InfiAgent, run at least two external baselines and disclose released-label coverage.
6. Publish every attempt from the frozen run, including failures, along with a cryptographic
   manifest. Do not select the best rerun per task.
7. Invite a third party to call only the VisorEngine API. They do not need source access to verify
   outputs, latency, and usage.

## Should the same benchmarks be rerun now?

Only for a reproducibility check. A fresh run may be higher, lower, or identical because LLM and
AutoML systems can be stochastic. It will not repair the holdout or parity limitations above.
The higher-value next run is the frozen unseen evaluation described in the previous section.
