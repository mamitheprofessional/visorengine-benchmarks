#!/usr/bin/env python3
"""Run the public OpenML-CC18 first-30/fold-0 AutoML baselines."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import uuid
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from manifests import MANIFESTS, get_manifest
from systems import run_autogluon, run_flaml


CACHE_DIR = (
    Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
    / "visorai-public-benchmarks"
    / "openml"
)
RESULTS_DIR = ROOT / "results"


def _load_openml_task(task_id: int, fold: int, repeat: int):
    try:
        import openml
    except ImportError as exc:
        raise RuntimeError(
            "OpenML is required. Install benchmark requirements with: "
            "python -m pip install -r benchmarks/requirements.txt"
        ) from exc
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    # OpenML 0.15 exposes a setter; assigning ``cache_directory`` merely adds
    # an unused module attribute and silently leaves downloads in ~/.cache.
    openml.config.set_root_cache_directory(CACHE_DIR)
    task = openml.tasks.get_task(int(task_id), download_splits=True)
    features, target = task.get_X_and_y(dataset_format="dataframe")
    train_indices, test_indices = task.get_train_test_split_indices(
        repeat=int(repeat), fold=int(fold), sample=0
    )
    target_column = "__openml_target__"
    while target_column in features.columns:
        target_column = "_" + target_column
    frame = features.copy()
    frame[target_column] = pd.Series(target).to_numpy()
    dataset = task.get_dataset()
    return (
        frame.iloc[list(train_indices)].reset_index(drop=True),
        frame.iloc[list(test_indices)].reset_index(drop=True),
        target_column,
        str(getattr(dataset, "name", f"openml_task_{task_id}")),
    )


def _result_path(benchmark: str) -> Path:
    path = RESULTS_DIR / benchmark / "results.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def _bootstrap_cc18_30(path: Path) -> int:
    """Seed the 30-task result file from completed 10-task runs without altering them."""
    if path.exists() or path.parent.name != "openml_cc18_30":
        return 0
    source = RESULTS_DIR / "openml_cc18_10" / "results.csv"
    if not source.is_file():
        return 0
    prior = pd.read_csv(source)
    if prior.empty:
        return 0
    prior = prior.copy()
    prior["benchmark"] = "openml_cc18_30"
    prior.to_csv(path, index=False)
    return len(prior)


def _append_result(path: Path, row: dict) -> None:
    frame = pd.DataFrame([row])
    frame.to_csv(path, mode="a", header=not path.exists(), index=False)


def _write_summary(path: Path) -> Path:
    results = pd.read_csv(path)
    results = results.drop_duplicates(
        subset=["system", "task_id", "fold", "repeat"], keep="last"
    )
    successful = results[results["status"] == "success"].copy()
    summary_path = path.with_name("summary.csv")
    if successful.empty:
        pd.DataFrame().to_csv(summary_path, index=False)
        return summary_path
    key = ["task_id", "fold", "repeat"]
    summary = successful.groupby("system", as_index=False).agg(
        tasks_completed=("task_id", "count"),
        mean_runtime_seconds=("runtime_seconds", "mean"),
        total_runtime_seconds=("runtime_seconds", "sum"),
    )
    attempted = results.groupby("system").size().rename("tasks_attempted")
    summary = summary.merge(attempted, on="system", how="outer")
    summary["success_rate"] = summary["tasks_completed"] / summary["tasks_attempted"]

    # A system cannot be rank 1 merely because no competitor has run yet.
    # Rank only the exact task/fold keys completed by every system represented
    # in this result file, so coverage differences cannot create a false win.
    systems = set(results["system"].astype(str))
    coverage = successful.groupby(key)["system"].nunique()
    common_keys = coverage[coverage == len(systems)].index
    if len(systems) >= 2 and len(common_keys):
        comparable = successful.set_index(key).loc[common_keys].reset_index()
        comparable["task_rank"] = comparable.groupby(key)["benchmark_score"].rank(
            method="average", ascending=False
        )
        ranks = comparable.groupby("system", as_index=False).agg(
            comparable_tasks=("task_id", "count"), mean_rank=("task_rank", "mean")
        )
        summary = summary.merge(ranks, on="system", how="left")
    else:
        summary["comparable_tasks"] = 0
        summary["mean_rank"] = float("nan")
    summary.sort_values(
        ["mean_rank", "mean_runtime_seconds"], na_position="last"
    ).to_csv(summary_path, index=False)
    return summary_path


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("benchmark", choices=("openml_cc18_30",))
    parser.add_argument(
        "system", choices=("flaml", "autogluon")
    )
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--repeat", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--time-budget", type=int, default=300,
                        help="Equal per-task FLAML/AutoGluon optimization budget in seconds")
    parser.add_argument("--task", type=int, action="append", default=[],
                        help="Run only this pinned OpenML task ID; repeat to select several")
    parser.add_argument("--rerun", action="store_true")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    manifest = get_manifest(args.benchmark)
    selected = list(args.task or manifest.task_ids)
    invalid = sorted(set(selected) - set(manifest.task_ids))
    if invalid:
        raise SystemExit(f"Tasks are not in the pinned manifest: {invalid}")

    path = _result_path(manifest.name)
    imported = _bootstrap_cc18_30(path)
    if imported:
        print(f"Imported {imported} existing rows from openml_cc18_10; completed tasks will be skipped.")
    completed = set()
    if path.exists() and not args.rerun:
        previous = pd.read_csv(path)
        completed = {
            (str(row.system), int(row.task_id), int(row.fold), int(row.repeat))
            for row in previous.itertuples()
            if row.status == "success"
        }
    run_id = uuid.uuid4().hex[:12]
    print(f"[{manifest.name}] {len(selected)} pinned tasks | system={args.system}")
    print(f"Selection: {manifest.selection_policy}")
    print(f"OpenML cache: {CACHE_DIR} (only selected tasks are downloaded)\n")

    for position, task_id in enumerate(selected, 1):
        identity = (args.system, int(task_id), args.fold, args.repeat)
        if identity in completed:
            print(f"[{position:02d}/{len(selected):02d}] task {task_id}: already complete; skipping")
            continue
        row = {
            "run_id": run_id,
            "benchmark": manifest.name,
            "suite_alias": manifest.suite_alias,
            "system": args.system,
            "task_id": int(task_id),
            "dataset": "",
            "problem_type": manifest.problem_type,
            "fold": args.fold,
            "repeat": args.repeat,
            "seed": args.seed,
            "train_rows": 0,
            "test_rows": 0,
            "status": "failed",
            "runtime_seconds": 0.0,
            "selected_model": "",
            "benchmark_metric": "",
            "benchmark_score": float("nan"),
            "accuracy": float("nan"),
            "balanced_accuracy": float("nan"),
            "roc_auc": float("nan"),
            "log_loss": float("nan"),
            "rmse": float("nan"),
            "mae": float("nan"),
            "r2": float("nan"),
            "details_json": "{}",
            "error": "",
        }
        total_started = time.perf_counter()
        print(f"[{position:02d}/{len(selected):02d}] task {task_id}: downloading/loading official split")
        try:
            train, test, target, dataset = _load_openml_task(task_id, args.fold, args.repeat)
            row.update(dataset=dataset, train_rows=len(train), test_rows=len(test))
            if args.system == "flaml":
                output = run_flaml(
                    train, test, target_column=target,
                    problem_type=manifest.problem_type,
                    time_budget_seconds=args.time_budget, seed=args.seed,
                )
            else:
                output = run_autogluon(
                    train, test, target_column=target,
                    problem_type=manifest.problem_type,
                    time_budget_seconds=args.time_budget, seed=args.seed,
                )
            row.update(
                status="success",
                runtime_seconds=output.runtime_seconds,
                selected_model=output.selected_model,
                details_json=json.dumps(output.details, ensure_ascii=False, default=str),
            )
            for name, value in output.metrics.items():
                if name in row:
                    row[name] = value
            print(
                f"    {dataset}: {row['benchmark_metric']}={row['benchmark_score']:.6f} | "
                f"model={row['selected_model']} | {row['runtime_seconds']:.2f}s"
            )
        except Exception as exc:
            row["runtime_seconds"] = time.perf_counter() - total_started
            row["error"] = f"{type(exc).__name__}: {exc}"[:1000]
            print(f"    FAILED: {row['error']}")
        _append_result(path, row)

    summary_path = _write_summary(path)
    print(f"\nRaw results: {path}")
    print(f"Comparison summary: {summary_path}")


if __name__ == "__main__":
    main()
