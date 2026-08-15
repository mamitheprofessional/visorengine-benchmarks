#!/usr/bin/env python3
"""Build allowlisted result snapshots without prompts, responses or engine internals."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
BENCHMARKS_ROOT = PACKAGE_ROOT.parent
PUBLIC_RESULTS = PACKAGE_ROOT / "results"
DABSTEP_OFFICIAL_DEV_IDS = {
    "5", "49", "70", "1273", "1305", "1464", "1681", "1753", "1871", "2697"
}
README_SNAPSHOT_START = "<!-- GENERATED_SNAPSHOT_START -->"
README_SNAPSHOT_END = "<!-- GENERATED_SNAPSHOT_END -->"
README_PRESS_START = "<!-- GENERATED_PRESS_WORDING_START -->"
README_PRESS_END = "<!-- GENERATED_PRESS_WORDING_END -->"
VALIDITY_SNAPSHOT_START = "<!-- GENERATED_VALIDITY_SNAPSHOT_START -->"
VALIDITY_SNAPSHOT_END = "<!-- GENERATED_VALIDITY_SNAPSHOT_END -->"

DABSTEP_LABELS = {
    "visorengine": "VisorEngine",
    "kimi": "Kimi",
    "gpt": "GPT",
    "claude": "Claude",
    "qwen": "Qwen",
    "deepseek": "DeepSeek",
    "gemini_pro": "Gemini Pro",
}
OPENML_LABELS = {
    "visorengine-light": "VisorEngine Light",
    "visorengine-high": "VisorEngine High",
    "autogluon": "AutoGluon",
    "flaml": "FLAML",
}


def write_csv(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False, lineterminator="\n")


def source_run_ids(frame: pd.DataFrame, system_column: str) -> dict[str, list[str]]:
    if "run_id" not in frame.columns:
        return {str(system): [] for system in sorted(frame[system_column].astype(str).unique())}
    return {
        str(system): sorted(group["run_id"].dropna().astype(str).unique().tolist())
        for system, group in frame.groupby(system_column)
    }


def _replace_generated_block(
    path: Path, start_marker: str, end_marker: str, body: str,
) -> None:
    text = path.read_text(encoding="utf-8")
    start = text.find(start_marker)
    end = text.find(end_marker)
    if start < 0 or end < 0 or end < start:
        raise RuntimeError(f"generated snapshot markers are missing or invalid in {path.name}")
    replacement = f"{start_marker}\n{body.rstrip()}\n{end_marker}"
    updated = text[:start] + replacement + text[end + len(end_marker):]
    path.write_text(updated, encoding="utf-8")


def _percentage(value: float) -> str:
    return f"{float(value):.0f}%"


def update_public_documents() -> None:
    """Keep human-readable claims synchronized with the sanitized result tables."""
    dab = pd.read_csv(PUBLIC_RESULTS / "dabstep/public_summary.csv")
    infi_rows = pd.read_csv(PUBLIC_RESULTS / "infiagent_ml20/public_per_task.csv")
    openml = pd.read_csv(PUBLIC_RESULTS / "openml_cc18_30/public_summary.csv")

    visor_dab = dab[dab["model_key"].eq("visorengine")].set_index("track_split")
    public_dev = float(visor_dab.loc["official_public_dev10", "exact_accuracy_percent"])
    local_extension = float(visor_dab.loc["local_extension10", "exact_accuracy_percent"])
    combined = float(
        pd.read_csv(PUBLIC_RESULTS / "dabstep/public_per_task.csv")
        .query("model_key == 'visorengine'")["accuracy_score"].mean()
    )

    visor_infi = infi_rows[infi_rows["model_key"].eq("visorengine")]
    infi_passes = int(visor_infi["accuracy_score"].eq(100).sum())
    infi_questions = int(len(visor_infi))
    infi_correct_atoms = int(visor_infi["correct_answer_count"].sum())
    infi_atoms = int(visor_infi["answer_count"].sum())

    visor_openml_rows = openml[
        openml["system"].astype(str).str.startswith("visorengine")
    ]
    if len(visor_openml_rows) != 1:
        raise RuntimeError("expected exactly one VisorEngine system in OpenML public summary")
    visor_openml = visor_openml_rows.iloc[0]

    snapshot_body = "\n".join([
        "| Track | Scope in this repository | Current VisorEngine result | What may be claimed |",
        "|---|---|---:|---|",
        f"| DABstep | 10 public dev tasks + 10 separately labelled local extensions | "
        f"{_percentage(public_dev)} public-dev; {_percentage(local_extension)} local extension; "
        f"{_percentage(combined)} combined | Local development result only; the combined score "
        "is **not** an official DABstep score |",
        f"| InfiAgent-DABench ML20 | Custom fixed subset: 5 easy, 5 medium, 10 hard; "
        f"20 distinct CSVs | {infi_passes}/{infi_questions} questions and "
        f"{infi_correct_atoms}/{infi_atoms} released answer atoms | Custom-subset result; not "
        "full DABench and not proof that every requested output was correct |",
        f"| OpenML-CC18 first30/fold0 | First 30 of 72 tasks, repeat 0, fold 0 | "
        f"{int(visor_openml['unique_win'])} unique wins, mean rank "
        f"{float(visor_openml['mean_rank']):.2f} | Paired development comparison on these "
        "30 task/folds; not the complete CC18 protocol |",
    ])
    _replace_generated_block(
        PACKAGE_ROOT / "README.md", README_SNAPSHOT_START, README_SNAPSHOT_END, snapshot_body,
    )

    press_body = (
        f"> “In a fixed development snapshot, VisorEngine scored {_percentage(public_dev)} on "
        f"DABstep’s public dev subset, matched every released answer atom on "
        f"{infi_passes}/{infi_questions} questions in a custom DAEval subset, and had the best "
        f"primary test metric on {int(visor_openml['unique_win'])} of 30 OpenML-CC18 fold-0 "
        "tasks. Independent API-based replication and untouched holdout evaluation are the "
        "next validation stage.”"
    )
    _replace_generated_block(
        PACKAGE_ROOT / "README.md", README_PRESS_START, README_PRESS_END, press_body,
    )

    dab_pivot = dab.pivot(
        index="model_key", columns="track_split", values="exact_accuracy_percent"
    )
    preferred_dab_order = [
        key for key in DABSTEP_LABELS if key in dab_pivot.index
    ] + sorted(key for key in dab_pivot.index if key not in DABSTEP_LABELS)
    validity_lines = [
        "### DABstep", "",
        "| System | Public dev10 | Local extension10 |",
        "|---|---:|---:|",
    ]
    for system in preferred_dab_order:
        validity_lines.append(
            f"| {DABSTEP_LABELS.get(system, system)} | "
            f"{_percentage(dab_pivot.loc[system, 'official_public_dev10'])} | "
            f"{_percentage(dab_pivot.loc[system, 'local_extension10'])} |"
        )
    validity_lines += [
        "", "Gemini’s zero is a provider file/context capability failure in this harness, "
        "not evidence of zero general data-analysis ability. Several other provider rows also "
        "include failed requests.", "", "### InfiAgent ML20", "",
        f"VisorEngine: {infi_passes}/{infi_questions} exact question passes; "
        f"{infi_correct_atoms}/{infi_atoms} released answer atoms correct. No competing system "
        "has yet been run in this custom track.", "", "### OpenML", "",
        "| System | Unique wins | Ties | Mean rank ↓ | Mean runtime/task |",
        "|---|---:|---:|---:|---:|",
    ]
    openml_order = list(visor_openml_rows["system"]) + [
        system for system in ("autogluon", "flaml") if system in set(openml["system"])
    ]
    openml_order += sorted(
        system for system in set(openml["system"]) if system not in openml_order
    )
    for system in openml_order:
        row = openml[openml["system"].eq(system)].iloc[0]
        validity_lines.append(
            f"| {OPENML_LABELS.get(system, system)} | {int(row['unique_win'])} | "
            f"{int(row['tie'])} | {float(row['mean_rank']):.2f} | "
            f"{float(row['mean_runtime_seconds']):.2f} s |"
        )
    validity_lines += [
        "", "The accuracy/rank table is valid as a paired development observation. The runtime "
        "table is descriptive only because compute resources and stopping rules differ.",
    ]
    _replace_generated_block(
        PACKAGE_ROOT / "VALIDITY.md",
        VALIDITY_SNAPSHOT_START,
        VALIDITY_SNAPSHOT_END,
        "\n".join(validity_lines),
    )


def build_dabstep() -> dict:
    scores = pd.read_csv(BENCHMARKS_ROOT / "dabstep/results/accuracy_scores.csv")
    raw = pd.read_csv(BENCHMARKS_ROOT / "dabstep/results/results.csv")
    raw["scenario_id"] = raw["scenario_id"].astype(str)
    scores["scenario_id"] = scores["scenario_id"].astype(str)
    raw = raw.drop_duplicates(["model_key", "scenario_id"], keep="last")
    joined = scores.merge(
        raw[[
            "model_key", "scenario_id", "successful", "total_attempts",
            "total_input_tokens", "total_output_tokens", "total_cost_usd",
            "total_elapsed_seconds", "actual_model", "truncated",
        ]],
        on=["model_key", "scenario_id"],
        how="left",
        validate="one_to_one",
    )
    joined["track_split"] = joined["scenario_id"].map(
        lambda value: "official_public_dev10" if value in DABSTEP_OFFICIAL_DEV_IDS else "local_extension10"
    )
    joined["score_provenance"] = joined["track_split"].map({
        "official_public_dev10": "public_answer_local_scorer",
        "local_extension10": "locally_derived_answer_local_scorer",
    })
    joined.loc[joined["model_key"].eq("visorengine"), "actual_model"] = "redacted"
    safe = joined[[
        "model_key", "actual_model", "scenario_id", "track_split", "score_provenance",
        "accuracy_score", "partial_score", "successful", "truncated", "total_attempts",
        "total_input_tokens", "total_output_tokens", "total_cost_usd", "total_elapsed_seconds",
    ]].sort_values(["track_split", "scenario_id", "model_key"])
    write_csv(safe, PUBLIC_RESULTS / "dabstep/public_per_task.csv")
    summary = safe.groupby(["model_key", "track_split"], as_index=False).agg(
        scenarios=("scenario_id", "size"),
        exact_accuracy_percent=("accuracy_score", "mean"),
        success_rate=("successful", "mean"),
        mean_attempts=("total_attempts", "mean"),
        total_input_tokens=("total_input_tokens", "sum"),
        total_output_tokens=("total_output_tokens", "sum"),
        total_cost_usd=("total_cost_usd", "sum"),
        total_elapsed_seconds=("total_elapsed_seconds", "sum"),
    )
    write_csv(summary, PUBLIC_RESULTS / "dabstep/public_summary.csv")
    return {
        "raw_rows": len(raw),
        "public_rows": len(safe),
        "systems": sorted(safe.model_key.unique()),
        "source_run_ids": source_run_ids(raw, "model_key"),
    }


def build_infiagent() -> dict:
    scores = pd.read_csv(BENCHMARKS_ROOT / "infiagent_dabench_ml_20/results/accuracy_scores.csv")
    raw = pd.read_csv(BENCHMARKS_ROOT / "infiagent_dabench_ml_20/results/results.csv")
    raw["scenario_id"] = raw["scenario_id"].astype(str)
    scores["scenario_id"] = scores["scenario_id"].astype(str)
    raw = raw.drop_duplicates(["model_key", "scenario_id"], keep="last")
    joined = scores.merge(
        raw[[
            "model_key", "scenario_id", "successful", "total_attempts",
            "total_input_tokens", "total_output_tokens", "total_cost_usd",
            "total_elapsed_seconds", "actual_model", "truncated",
        ]],
        on=["model_key", "scenario_id"],
        how="left",
        validate="one_to_one",
    )
    joined.loc[joined["model_key"].eq("visorengine"), "actual_model"] = "redacted"
    safe = joined[[
        "model_key", "actual_model", "scenario_id", "level", "accuracy_score",
        "correct_answer_count", "answer_count", "successful", "truncated", "total_attempts",
        "total_input_tokens", "total_output_tokens", "total_cost_usd", "total_elapsed_seconds",
    ]].sort_values(["level", "scenario_id", "model_key"])
    write_csv(safe, PUBLIC_RESULTS / "infiagent_ml20/public_per_task.csv")
    summary = safe.groupby(["model_key", "level"], as_index=False).agg(
        scenarios=("scenario_id", "size"),
        question_accuracy_percent=("accuracy_score", "mean"),
        scored_answer_atoms=("answer_count", "sum"),
        correct_answer_atoms=("correct_answer_count", "sum"),
        total_elapsed_seconds=("total_elapsed_seconds", "sum"),
        total_cost_usd=("total_cost_usd", "sum"),
    )
    write_csv(summary, PUBLIC_RESULTS / "infiagent_ml20/public_summary.csv")
    return {
        "raw_rows": len(raw),
        "public_rows": len(safe),
        "systems": sorted(safe.model_key.unique()),
        "source_run_ids": source_run_ids(raw, "model_key"),
    }


def build_openml() -> dict:
    raw_all = pd.read_csv(BENCHMARKS_ROOT / "ml_benchmarks/results/openml_cc18_30/results.csv")
    canonical = raw_all.drop_duplicates(["system", "task_id", "fold", "repeat"], keep="last").copy()
    canonical["selected_model"] = canonical.apply(
        lambda row: "redacted" if str(row["system"]).startswith("visorengine") else row["selected_model"],
        axis=1,
    )
    safe_columns = [
        "run_id", "benchmark", "suite_alias", "system", "task_id", "dataset",
        "problem_type", "fold", "repeat", "seed", "train_rows", "test_rows", "status",
        "runtime_seconds", "selected_model", "benchmark_metric", "benchmark_score",
        "accuracy", "balanced_accuracy", "roc_auc", "log_loss", "rmse", "mae", "r2",
    ]
    safe = canonical[safe_columns].sort_values(["task_id", "system"])
    write_csv(safe, PUBLIC_RESULTS / "openml_cc18_30/public_per_task.csv")

    success = safe[safe.status.eq("success")].copy()
    system_count = success.system.nunique()
    keys = ["task_id", "fold", "repeat"]
    common = success.groupby(keys).filter(lambda group: group.system.nunique() == system_count).copy()
    common["task_rank"] = common.groupby(keys)["benchmark_score"].rank(
        method="average", ascending=False
    )
    winner_rows = []
    for _, group in common.groupby(keys, sort=False):
        best = float(group.benchmark_score.max())
        winners = group.loc[
            np.isclose(group.benchmark_score, best, rtol=1e-9, atol=1e-12), "system"
        ].tolist()
        for system in sorted(common.system.unique()):
            winner_rows.append({
                "system": system,
                "unique_win": int(len(winners) == 1 and system in winners),
                "tie": int(len(winners) > 1 and system in winners),
            })
    wins = pd.DataFrame(winner_rows).groupby("system", as_index=False).sum()
    summary = common.groupby("system", as_index=False).agg(
        common_task_folds=("task_id", "size"),
        mean_rank=("task_rank", "mean"),
        mean_runtime_seconds=("runtime_seconds", "mean"),
        total_runtime_seconds=("runtime_seconds", "sum"),
    ).merge(wins, on="system", how="left")
    write_csv(summary, PUBLIC_RESULTS / "openml_cc18_30/public_summary.csv")
    run_ids = {
        str(system): sorted(group.run_id.dropna().astype(str).unique().tolist())
        for system, group in safe.groupby("system")
    }
    return {
        "append_only_rows": len(raw_all),
        "canonical_rows": len(safe),
        "systems": sorted(safe.system.unique()),
        "source_run_ids": run_ids,
    }


def main() -> None:
    metadata = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "classification": "exploratory_development_snapshot_not_independent_validation",
        "privacy": "allowlisted columns only; prompts, responses, errors, local paths and engine details excluded",
        "tracks": {
            "dabstep": build_dabstep(),
            "infiagent_ml20": build_infiagent(),
            "openml_cc18_30": build_openml(),
        },
    }
    path = PUBLIC_RESULTS / "public_snapshot_manifest.json"
    path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    update_public_documents()
    print(f"Wrote sanitized snapshots and manifest under {PUBLIC_RESULTS}")


if __name__ == "__main__":
    main()
