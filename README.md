# VisorEngine public benchmark evidence pack

Reproducible benchmark definitions, sanitized result snapshots, and third-party baseline
adapters for three complementary evaluations:

1. multi-step data-agent reasoning with DABstep;
2. closed-form data analysis with a pinned InfiAgent-DABench ML20 subset; and
3. tabular classification with the first 30 OpenML-CC18 tasks on official fold 0.

> **Evidence status — 14 August 2026:** the included results are an exploratory
> development snapshot, not an official leaderboard submission or an untouched holdout.
> The exact limitations are documented in [VALIDITY.md](VALIDITY.md). This distinction is
> intentional: the package is designed to withstand technical review, not to hide caveats.

The proprietary VisorEngine adapter, source code, prompts, generated programs, search traces,
and internal diagnostics are **not included**. External evaluators can reproduce the public
baselines today; a closed API adapter can be added later without exposing the engine.

### Why the private VisorEngine benchmark adapter is much larger

The other provider modules are thin clients: upload files, make one vendor API request, and log
the response. The private `benchmarks/visorengine.py` is an integration controller. It prepares
local sessions, translates file and output contracts, routes analytical versus predictive work,
invokes the private engine, executes and validates results, normalizes benchmark answers, and
collects usage/diagnostics. Its roughly 48 KB size reflects several adapter responsibilities, not
the size of the core reasoning engine. None of that controller is copied here.

## Snapshot at a glance

<!-- GENERATED_SNAPSHOT_START -->
| Track | Scope in this repository | Current VisorEngine result | What may be claimed |
|---|---|---:|---|
| DABstep | 10 public dev tasks + 10 separately labelled local extensions | 90% public-dev; 100% local extension; 95% combined | Local development result only; the combined score is **not** an official DABstep score |
| InfiAgent-DABench ML20 | Custom fixed subset: 5 easy, 5 medium, 10 hard; 20 distinct CSVs | 19/20 questions and 25/26 released answer atoms | Custom-subset result; not full DABench and not proof that every requested output was correct |
| OpenML-CC18 first30/fold0 | First 30 of 72 tasks, repeat 0, fold 0 | 19 unique wins, mean rank 1.43 | Paired development comparison on these 30 task/folds; not the complete CC18 protocol |
<!-- GENERATED_SNAPSHOT_END -->

For OpenML, lower mean rank is better. A “win” means the highest primary test metric on one
task/fold, not a binary right/wrong answer. Full definitions are in
[VALIDITY.md](VALIDITY.md#metric-definitions).

## Refreshing the snapshot after a new VisorEngine run

`scripts/build_public_snapshots.py` refreshes **all three tracks**, not just OpenML. It reads
the latest locally graded DABstep and InfiAgent rows plus the latest OpenML row for each
system/task/fold, then writes the sanitized files under `results/`.

The selection rule is **latest row, not best score**. A better rerun replaces the older row,
but a worse rerun also replaces it. This avoids cherry-picking. For a publication refresh,
prefer complete runs rather than rerunning only selected failed tasks; the generated
`results/public_snapshot_manifest.json` records every source run ID used by each snapshot.

Maintainer workflow from the private `benchmarks/` directory:

```bash
# DABstep: inference must be followed by grading.
python run_benchmark.py dabstep visorengine
python grade_results.py dabstep

# InfiAgent ML20: inference must be followed by grading.
python run_benchmark.py infiagent_dabench_ml_20 visorengine
python grade_results.py infiagent_dabench_ml_20

# OpenML writes its metrics directly; no separate grader is required.
python ml_benchmarks/run.py openml_cc18_30 visorengine-light --rerun

cd public_benchmarks
python scripts/build_public_snapshots.py
python openml_cc18_30/plot.py openml_cc18_30 \
  --input results/openml_cc18_30/public_per_task.csv \
  --output-dir results/openml_cc18_30/public_report
python scripts/generate_checksums.py
python scripts/verify_release.py
```

The OpenML plotting command only regenerates OpenML’s charts and readable report. DABstep and
InfiAgent are still exported by the snapshot builder as
`results/dabstep/public_*.csv` and `results/infiagent_ml20/public_*.csv`.

## Repository map

```text
public_benchmarks/
├── agent_benchmarks/        # GPT, Claude, Gemini, Qwen, DeepSeek and Kimi adapters
├── dabstep/                 # CC BY 4.0 context, public dev tasks and labelled local extension
├── infiagent_ml20/          # selection manifest only; licensed data is fetched separately
├── openml_cc18_30/          # pinned tasks, shared metrics, FLAML and AutoGluon runners
├── results/                 # allowlisted snapshots; no raw responses or engine details
├── scripts/                 # data preparation, snapshot builder and release verifier
├── VALIDITY.md              # fairness audit and permitted claims
├── SECURITY.md              # trade-secret and credential boundary
└── THIRD_PARTY_NOTICES.md   # licenses, attribution and upstream sources
```

## Reproduction environment

The recorded machine was Linux x86-64 with an AMD Ryzen 9 9955HX (16 cores / 32 threads),
30 GiB RAM, and no working GPU. FLAML and AutoGluon were explicitly configured for one CPU;
the historical VisorEngine run was not CPU-capped. This is why the current runtime bars must
not be described as an equal-resource speed contest.

Create a clean Python 3.11 environment:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements-lock.txt
cp .env.example .env
```

Only place credentials in `.env`. The file is ignored by Git.

## 1. DABstep agent baselines

[DABstep](https://huggingface.co/blog/dabstep) was created by Adyen and Hugging Face. The
official dataset contains more than 450 multi-step data-analysis tasks. This compact track
contains the 10 public dev tasks plus 10 official questions whose answers were calculated
locally. The two groups are always reported separately.

The DABstep context is included under CC BY 4.0. Run one provider from the
`agent_benchmarks` directory:

```bash
cd agent_benchmarks
python run.py dabstep gpt
python grade_results.py dabstep
python plot_results.py dabstep
```

Other public adapters:

```bash
python run.py dabstep claude
python run.py dabstep gemini_pro
python run.py dabstep qwen
python run.py dabstep deepseek
python run.py dabstep kimi
```

Provider tools are disclosed in their source files. GPT/Claude/Gemini use their hosted file
and code-execution tools; Qwen/DeepSeek/Kimi use the included read-only SQLite tool. This is
an end-to-end **agent-system** comparison, not a tool-free comparison of base language models.

The bundled grader is a local approximation of DABstep’s quasi-exact scorer. For any official
claim, export `task_id` and `agent_answer` and submit them to the
[official DABstep evaluator](https://huggingface.co/spaces/adyen/DABstep).

## 2. InfiAgent-DABench ML20

This is a deterministic custom subset of the public DAEval validation data: the 10 pinned
hard machine-learning questions plus the first 5 easy and first 5 medium questions over
previously unused source files. Selection did not inspect answers or model scores.

The upstream project marks its **data** CC BY-NC 4.0. It is therefore not redistributed
here. Obtain it from the [official InfiAgent project](https://github.com/InfiAgent/InfiAgent),
review the license for your intended use, then prepare exactly the pinned 20 files:

```bash
python scripts/prepare_infiagent_data.py \
  --source /path/to/official/DAEval/data \
  --accept-noncommercial-license

cd agent_benchmarks
python run.py infiagent_dabench_ml_20 gpt
python grade_results.py infiagent_dabench_ml_20
python plot_results.py infiagent_dabench_ml_20
```

Ground-truth labels are read only after inference. Each provider receives only the CSV named
by that question. The released labels score one or two answer atoms per task; several question
texts request more outputs than the public label file checks. Accordingly, a question pass means
every *released scored atom* matched, not necessarily every sentence in the request.

## 3. OpenML-CC18 first 30, fold 0

[OpenML-CC18](https://docs.openml.org/benchmark/) contains 72 curated classification tasks.
This compact development track pins the first 30 task IDs in canonical suite order and uses
OpenML’s official repeat 0 / fold 0 train-test split. Test labels are never used in model
selection. Binary tasks use ROC AUC; multiclass tasks use negative log loss so a higher
`benchmark_score` is always better.

Run both public AutoML baselines under the same 300-second, one-CPU search budget:

```bash
python openml_cc18_30/run.py openml_cc18_30 flaml --time-budget 300 --seed 42
python openml_cc18_30/run.py openml_cc18_30 autogluon --time-budget 300 --seed 42
python openml_cc18_30/plot.py openml_cc18_30
```

The data downloads into an ignored cache. The current VisorEngine snapshot used the same
official test folds and metric functions, but did **not** use the same CPU or explicit
wall-clock budget. Accuracy ranks are useful development evidence; runtime and equal-compute
claims are not yet publication-grade.

Regenerate the publication charts directly from the sanitized snapshot:

```bash
python openml_cc18_30/plot.py openml_cc18_30 \
  --input results/openml_cc18_30/public_per_task.csv \
  --output-dir results/openml_cc18_30/public_report
```

## Included result files

Only allowlisted columns are published:

- `results/dabstep/public_per_task.csv` and `public_summary.csv`
- `results/infiagent_ml20/public_per_task.csv` and `public_summary.csv`
- `results/openml_cc18_30/public_per_task.csv` and `public_summary.csv`
- `results/public_snapshot_manifest.json`

Raw prompts, responses, exceptions, absolute paths, session directories, generated code,
model-search details, and VisorEngine’s selected internal models are excluded.

## Verify before publishing

Run the release guard from this directory:

```bash
python scripts/generate_checksums.py
python scripts/verify_release.py
```

The first command records a SHA-256 digest for every released file. The verifier checks those
digests plus track cardinalities, result schemas, missing attributions, credential patterns,
absolute local paths, prohibited engine imports, and prohibited filenames. Do not publish if
it reports a failure.

## Recommended wording for press or investors

Accurate:

<!-- GENERATED_PRESS_WORDING_START -->
> “In a fixed development snapshot, VisorEngine scored 90% on DABstep’s public dev subset, matched every released answer atom on 19/20 questions in a custom DAEval subset, and had the best primary test metric on 19 of 30 OpenML-CC18 fold-0 tasks. Independent API-based replication and untouched holdout evaluation are the next validation stage.”
<!-- GENERATED_PRESS_WORDING_END -->

Do not say “official DABstep 95%,” “all systems had equal compute,” “full OpenML-CC18,” or
“independently verified.” Those statements are not supported by the present evidence.

## Sources

- [DABstep dataset and CC BY 4.0 license](https://huggingface.co/datasets/adyen/DABstep)
- [DABstep official benchmark and submission format](https://huggingface.co/spaces/adyen/DABstep)
- [InfiAgent-DABench paper](https://arxiv.org/abs/2401.05507) and
  [official repository](https://github.com/InfiAgent/InfiAgent)
- [OpenML benchmarking suites](https://docs.openml.org/benchmark/) and
  [OpenML-CC18 paper](https://arxiv.org/abs/1708.03731)
- [FLAML time-budget documentation](https://microsoft.github.io/FLAML/docs/Use-Cases/Task-Oriented-AutoML/)
- [AutoGluon `time_limit` documentation](https://auto.gluon.ai/stable/api/autogluon.tabular.TabularPredictor.fit.html)

See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) before redistributing any dataset.
