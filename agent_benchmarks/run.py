"""Public baseline runner for DABstep and the InfiAgent ML20 subset.

The proprietary VisorEngine adapter is intentionally not distributed. This runner only
contains third-party provider baselines and writes every attempt to the public package's
results directory.

Usage
-----
python run.py dabstep gpt
python run.py dabstep claude
python run.py infiagent_dabench_ml_20 qwen

Each provider can be run independently and re-run later; results append into the track's
results.csv and attempts.csv (one row per model x scenario), so
the comparison stays in one place regardless of when/in what order each provider was run.

GEMINI PRO NOTE: uploading the full raw dataset causes Gemini's file + code-execution
pipeline to inline file content into the prompt's token budget, which can exceed the
model's own context window. "all" skips it by default to avoid a run that is expected to
fail; run it directly with `python run.py <track> gemini_pro` if you want to try it.

QWEN NOTE: Qwen is intentionally direct-run only so adding it for a one-off comparison
does not silently add pay-as-you-go API charges to "all". Run it with
`python run.py <track> qwen`.

DEEPSEEK NOTE: DeepSeek is also intentionally direct-run only to avoid silently adding
pay-as-you-go charges to "all". Run it with
`python run.py <track> deepseek`.

KIMI NOTE: Kimi K3 is also direct-run only and uses its own Moonshot API key. Run it with
`python run.py <track> kimi`.

Resuming a partial run (e.g. after a rate-limit failure) - re-run only the scenarios that
are missing/failed instead of the whole track:
    python run.py dabstep gpt --scenario 70
    python run.py infiagent_dabench_ml_20 claude --scenario 7,23

Then:
    python grade_results.py <track>     # automatic scoring
    python plot_results.py <track>      # charts
"""

import importlib
import json
import random
import re
import sys

import common
RUNNER_MODULES = {
    "gpt": "gpt",
    "claude": "claude",
    "gemini_pro": "gemini_pro",
    "qwen": "qwen",
    "deepseek": "deepseek",
    "kimi": "kimi",
}

# Models skipped by default in "all". gemini_pro has a known context-window failure;
# qwen/deepseek/kimi are direct-run only so a comparison cannot silently incur charges.
ALL_EXCLUDE = {"gemini_pro", "qwen", "deepseek", "kimi"}

# Provider/model-independent selection filter.  Metadata is the strongest signal, while the
# text patterns catch a few public-set questions that use sklearn estimators/scalers despite
# not carrying the official "Machine Learning" concept label.
_ML_RUNTIME_PATTERN = re.compile(
    r"\b(?:scikit[- ]?learn|sklearn|machine learning|train(?:ing)? (?:a |the )?model|"
    r"train[- /]?test split|linear regression|logistic regression|random forest|"
    r"decision tree|gradient boosting|xgboost|lightgbm|neural network|naive bayes|"
    r"support vector|sv[cr]|k[- ]?means|dbscan|clustering|kneighbors|k[- ]nearest|"
    r"minmaxscaler|standardscaler|robustscaler|onehotencoder|labelencoder|"
    r"simpleimputer|knnimputer|cross[- ]validation|gridsearchcv)\b",
    re.IGNORECASE,
)


def requires_ml_runtime(scenario: dict) -> bool:
    """True when a public scenario explicitly requires an ML/sklearn runtime."""
    concepts = {str(value).strip().casefold() for value in scenario.get("concepts", [])}
    if "machine learning" in concepts:
        return True
    searchable = "\n".join(str(scenario.get(key, "")) for key in (
        "question", "constraints", "prompt"
    ))
    return bool(_ML_RUNTIME_PATTERN.search(searchable))


def _option_value(argv: list[str], name: str, default=None):
    if name not in argv:
        return default
    index = argv.index(name)
    if index + 1 >= len(argv):
        raise ValueError(f"{name} requires a value")
    return argv[index + 1]


def _load_runner(name: str):
    module = importlib.import_module(RUNNER_MODULES[name])
    runner = getattr(module, "run", None)
    if not callable(runner):
        raise TypeError(f"Provider module {module.__name__!r} has no callable run()")
    return runner


def select_scenarios(scenarios: list[dict], argv: list[str]) -> list[dict]:
    if "--scenario" in argv and "--sample" in argv:
        raise ValueError("--scenario and --sample cannot be used together")

    excluded_ml_ids = []
    if "--exclude-ml" in argv:
        excluded_ml_ids = [scenario["id"] for scenario in scenarios if requires_ml_runtime(scenario)]
        scenarios = [scenario for scenario in scenarios if not requires_ml_runtime(scenario)]
        print(
            f"[selection filter] excluded {len(excluded_ml_ids)} ML/sklearn scenarios; "
            f"eligible pool={len(scenarios)}"
        )

    scenario_arg = _option_value(argv, "--scenario")
    if scenario_arg is not None:
        wanted = {value.strip() for value in scenario_arg.split(",") if value.strip()}
        selected = [scenario for scenario in scenarios if scenario["id"] in wanted]
        missing = sorted(wanted - {scenario["id"] for scenario in selected})
        if missing:
            raise ValueError(f"Unknown scenario IDs: {', '.join(missing)}")
        return selected

    sample_arg = _option_value(argv, "--sample")
    if sample_arg is None:
        return scenarios
    try:
        count = int(sample_arg)
    except ValueError as exc:
        raise ValueError("--sample requires a positive integer") from exc
    if not 1 <= count <= len(scenarios):
        raise ValueError(f"--sample must be between 1 and {len(scenarios)}")
    try:
        seed = int(_option_value(argv, "--seed", "20260807"))
    except ValueError as exc:
        raise ValueError("--seed requires an integer") from exc

    selected_indexes = set(random.Random(seed).sample(range(len(scenarios)), count))
    selected = [scenario for index, scenario in enumerate(scenarios) if index in selected_indexes]
    manifest_path = common.RESULTS_DIR / f"selection_sample_{count}_seed_{seed}.json"
    manifest_path.write_text(
        json.dumps(
            {
                "track": common.CURRENT_TRACK,
                "pool_size": len(scenarios),
                "source_pool_size": len(scenarios) + len(excluded_ml_ids),
                "filter": "exclude_ml_runtime" if excluded_ml_ids else "none",
                "excluded_scenario_count": len(excluded_ml_ids),
                "excluded_scenario_ids": excluded_ml_ids,
                "sample_size": count,
                "seed": seed,
                "scenario_ids": [scenario["id"] for scenario in selected],
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"[selection manifest] {manifest_path}")
    return selected


def main():
    runner_names = list(RUNNER_MODULES)
    if len(sys.argv) < 3 or sys.argv[1] not in common.TRACKS or sys.argv[2] not in runner_names + ["all"]:
        print(
            f"Usage: python run.py <{'|'.join(common.TRACKS)}> "
            f"<{'|'.join(runner_names)}|all> [--scenario ID[,ID...]] "
            "[--sample N --seed INT] [--exclude-ml] [--results-tag NAME]"
        )
        return

    try:
        results_tag = _option_value(sys.argv, "--results-tag")
        common.set_track(sys.argv[1], results_tag=results_tag)
        scenarios = select_scenarios(common.load_scenarios(), sys.argv[3:])
    except ValueError as error:
        print(f"Error: {error}")
        return
    print(f"[{common.CURRENT_TRACK}] {len(scenarios)} scenarios loaded.\n")
    print(f"Results directory: {common.RESULTS_DIR}\n")

    target = sys.argv[2]
    if target == "all":
        models_to_run = [name for name in runner_names if name not in ALL_EXCLUDE]
        print(f"Running {models_to_run} in order ({', '.join(sorted(ALL_EXCLUDE))} "
              f"skipped - see module docstring; run any of them directly if you want to try "
              f"anyway). If one fails, the next one still runs.")
        answer = input("Continue? (y/n): ").strip().lower()
        if answer not in ("y", "yes"):
            print("Cancelled.")
            return
        for model in models_to_run:
            print(f"\n{'#' * 20} {model.upper()} {'#' * 20}")
            try:
                _load_runner(model)(scenarios)
            except Exception as e:
                print(f"[ERROR] {model} run failed, moving on to the next one: {e}")
    else:
        _load_runner(target)(scenarios)

    tag_arg = f" --results-tag {results_tag}" if results_tag else ""
    print(
        f"\nWhen done: python grade_results.py {common.CURRENT_TRACK}{tag_arg} for scoring, "
        f"python plot_results.py {common.CURRENT_TRACK}{tag_arg} for charts."
    )


if __name__ == "__main__":
    main()
