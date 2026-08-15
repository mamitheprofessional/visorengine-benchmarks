"""
Generates comparison charts from <track>/results/results.csv,
<track>/results/accuracy_scores.csv (from grade_results.py), and
<track>/results/upload_seconds.json.

Produces:
1) Total cost/time comparison across all scenarios
2) Cost/time comparison per scenario
3) Upload time + total time including upload
4) Score heatmap (scenario x model) and average score per model - numeric accuracy for
   doc_reasoning, binary correct/incorrect for dabstep (see grade_results.py).
5) DeepSeek-only QwenCloud billed-price vs DeepSeek direct-price reference comparison
6) DAEval/InfiAgent ABQ-PSAQ-UASQ, difficulty and concept breakdown charts

Run order
---------
python run.py <track> <model>             # collect data (repeat per model)
python grade_results.py <track>           # scoring -> <track>/results/accuracy_scores.csv
python plot_results.py <track>            # charts -> <track>/results/charts/
"""

import json
import os
import sys
import tempfile
from pathlib import Path

_CACHE_HOME = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
_MATPLOTLIB_CACHE = _CACHE_HOME / "visorai-public-benchmarks" / "matplotlib"
try:
    _MATPLOTLIB_CACHE.mkdir(parents=True, exist_ok=True)
except OSError:
    _MATPLOTLIB_CACHE = (
        Path(tempfile.gettempdir()) / "visorai-public-benchmarks" / "matplotlib"
    )
    _MATPLOTLIB_CACHE.mkdir(parents=True, exist_ok=True)
os.environ.setdefault(
    "MPLCONFIGDIR", str(_MATPLOTLIB_CACHE)
)
_SYSTEM_FONTCONFIG = Path("/etc/fonts/fonts.conf")
if _SYSTEM_FONTCONFIG.is_file():
    os.environ.setdefault("FONTCONFIG_FILE", str(_SYSTEM_FONTCONFIG))

import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

import common

MODEL_LABELS = {"gpt": "GPT 5.6-Sol", "claude": "Claude Fable 5", "visorengine": "visorengine_v3-light", "gemini_pro": "Gemini Pro 3.1", "qwen": "Qwen 3.7 Max", "deepseek": "DeepSeek V4 Pro (QwenCloud)", "kimi": "Kimi K3"}
MODEL_COLORS = {"gpt": "#10a37f", "claude": "#d97757", "visorengine": "#e11d48", "gemini_pro": "#4285f4", "qwen": "#615ced", "deepseek": "#4d6bfe", "kimi": "#111827"}
TOTAL_CHART_LABELS = {
    "gpt": "GPT\n5.6-Sol",
    "claude": "Claude\nFable 5",
    "visorengine": "visorengine_v3-light",
    "gemini_pro": "Gemini Pro\n3.1",
    "qwen": "Qwen\n3.7 Max",
    "deepseek": "DeepSeek\nV4 Pro",
    "kimi": "Kimi\nK3",
}


def load_upload_seconds() -> dict:
    path = common.RESULTS_DIR / "upload_seconds.json"
    if path.exists():
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    return {}


def load_deepseek_costs() -> pd.DataFrame:
    """Return the latest run's accumulated provider/direct cost for each scenario."""
    path = common.RESULTS_DIR / "deepseek_costs.csv"
    if not path.exists():
        return pd.DataFrame()
    df = pd.read_csv(path, dtype={"run_id": str, "scenario_id": str})
    required = {
        "run_id", "scenario_id", "qwencloud_cost_usd", "deepseek_direct_cost_usd"
    }
    if df.empty or not required.issubset(df.columns):
        return pd.DataFrame()

    # A scenario can be re-run later. Keep all attempts belonging to that scenario's
    # latest run, then sum them so retry costs are included in both estimates.
    latest_runs = df.drop_duplicates("scenario_id", keep="last")[["scenario_id", "run_id"]]
    current = df.merge(latest_runs, on=["scenario_id", "run_id"], how="inner")
    return current.groupby("scenario_id", sort=False).agg(
        qwencloud_cost_usd=("qwencloud_cost_usd", "sum"),
        deepseek_direct_cost_usd=("deepseek_direct_cost_usd", "sum"),
        input_tokens=("input_tokens", "sum"),
        output_tokens=("output_tokens", "sum"),
        cache_hit_tokens=("cache_hit_tokens", "sum"),
        cache_miss_tokens=("cache_miss_tokens", "sum"),
    )


def failure_reason(df: pd.DataFrame) -> str:
    """If a model failed on every scenario, returns a short reason (e.g. a context-limit
    error) instead of leaving a bare '0.0' unexplained."""
    if df["successful"].any():
        return ""
    err = str(df.iloc[0].get("final_error", ""))
    if "gemini file-upload/context capability limit" in err.lower():
        return "File upload/context limit"
    if "token count exceeds" in err.lower() or "maximum number of tokens" in err.lower():
        return "Context limit exceeded"
    if err:
        return err[:80]
    return "Failed (no detail)"


def _reference_text_for(scenario_id) -> str:
    if common.CURRENT_TRACK == "doc_reasoning":
        from doc_reasoning.reference_answers_text import REFERENCE_ANSWERS_TEXT
        return REFERENCE_ANSWERS_TEXT.get(scenario_id, "(undefined)")
    if common.CURRENT_TRACK == "dabstep":
        from dabstep.reference_answers_text import REFERENCE_ANSWERS_TEXT
        return REFERENCE_ANSWERS_TEXT.get(str(scenario_id), "(undefined)")
    _, labels_file, _ = common.get_daeval_assets()
    with open(labels_file, encoding="utf-8") as f:
        labels = {str(item["id"]): item["common_answers"] for item in map(json.loads, f)}
    answers = labels.get(str(scenario_id))
    if answers is None:
        return "(undefined)"
    return ", ".join(f"@{name}[{value}]" for name, value in answers)


def plot_published_baseline_comparison(scores_df: pd.DataFrame, charts_dir) -> None:
    """Compare local runs with paper-reported aggregates without fabricating raw rows.

    Published baselines deliberately stay out of ``accuracy_scores.csv`` and the heatmap:
    the paper released aggregate values, not one response per question. This chart is the
    only place where the two evidence types meet, and it labels incomplete local coverage.
    """
    baseline_path = common.ROOT / common.CURRENT_TRACK / "published_baselines.json"
    if not baseline_path.exists():
        return
    metadata = json.loads(baseline_path.read_text(encoding="utf-8"))
    expected_tasks = int(metadata["task_count"])
    rows = [
        {
            "label": item["label"],
            "score": float(item["score"]),
            "source_type": "published_aggregate",
            "completed_tasks": expected_tasks,
            "expected_tasks": expected_tasks,
        }
        for item in metadata["results"]
    ]
    local = scores_df.groupby("model_key", sort=False)["accuracy_score"].agg(["mean", "count"])
    for model_key, values in local.iterrows():
        rows.append({
            "label": MODEL_LABELS.get(model_key, model_key),
            "score": float(values["mean"]),
            "source_type": "local_run",
            "completed_tasks": int(values["count"]),
            "expected_tasks": expected_tasks,
        })

    comparison = pd.DataFrame(rows)
    comparison.to_csv(common.RESULTS_DIR / "published_comparison.csv", index=False)
    labels = comparison["label"].tolist()
    scores = comparison["score"].tolist()
    is_local = comparison["source_type"].eq("local_run").tolist()
    colors = ["#94a3b8" if not local_value else "#e11d48" for local_value in is_local]
    fig_width = max(16, len(labels) * 0.85)
    fig, ax = plt.subplots(figsize=(fig_width, 7.5), constrained_layout=True)
    bars = ax.bar(range(len(labels)), scores, color=colors, edgecolor="#334155", zorder=3)
    for bar, (_, row) in zip(bars, comparison.iterrows()):
        coverage = ""
        if row["source_type"] == "local_run":
            coverage = f"\nlocal {int(row['completed_tasks'])}/{expected_tasks}"
            if int(row["completed_tasks"]) < expected_tasks:
                bar.set_hatch("//")
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.7,
            f"{row['score']:.2f}%{coverage}",
            ha="center", va="bottom", fontsize=8, fontweight="bold",
        )
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=32, ha="right", fontsize=9)
    ax.set_ylim(0, 108)
    ax.set_ylabel("Question accuracy (%)")
    ax.set_title(
        f"{metadata['benchmark']}: published baselines vs. local visorengine_v3-light run",
        fontweight="bold",
    )
    ax.grid(alpha=0.25, axis="y", zorder=0)
    ax.legend(
        handles=[
            Patch(facecolor="#94a3b8", edgecolor="#334155", label="Paper aggregate"),
            Patch(facecolor="#e11d48", edgecolor="#334155", label="Local run"),
            Patch(facecolor="#e11d48", edgecolor="#334155", hatch="//",
                  label="Incomplete local coverage"),
        ],
        loc="lower left",
    )
    ax.text(
        0.01, 0.99,
        "Fairness note: paper values use the DSGym default CodeAct scaffold at T=0. "
        "A partial local run is diagnostic, not a full-set score.",
        transform=ax.transAxes, ha="left", va="top", fontsize=8, color="#334155",
    )
    output = charts_dir / "04_published_baseline_comparison.png"
    fig.savefig(output, dpi=200)
    plt.close(fig)
    print(f"Saved: {output.name}")


def plot_daeval_metric_charts(charts_dir) -> None:
    """Plot paper-compatible DAEval aggregates, levels and concept coverage."""
    filename = (
        "daeval_verified_evaluation.json"
        if common.CURRENT_TRACK == "daeval_verified"
        else "infiagent_evaluation.json"
    )
    summary_path = common.RESULTS_DIR / filename
    if not summary_path.exists():
        return
    models_payload = json.loads(summary_path.read_text(encoding="utf-8")).get("models", {})
    if not models_payload:
        return

    models = list(models_payload)
    labels = [MODEL_LABELS.get(model, model) for model in models]
    metric_specs = [
        ("accuracy_by_question_abq", "ABQ"),
        ("proportional_score_by_question_psaq", "PSAQ"),
        ("unweighted_accuracy_by_subquestion_uasq", "UASQ"),
    ]
    x = np.arange(len(models))
    width = 0.24
    fig, ax = plt.subplots(figsize=(max(10, len(models) * 2.2), 6.5), constrained_layout=True)
    for offset, (key, label) in zip((-width, 0, width), metric_specs):
        values = [float(models_payload[model].get(key, 0.0)) * 100 for model in models]
        bars = ax.bar(x + offset, values, width=width, label=label)
        for bar, value in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 1,
                f"{value:.1f}%",
                ha="center",
                va="bottom",
                fontsize=8,
            )
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 108)
    ax.set_ylabel("Score (%)")
    ax.set_title("DAEval Aggregate Metrics", fontweight="bold")
    ax.legend()
    ax.grid(alpha=0.25, axis="y")
    aggregate_path = charts_dir / "05_daeval_aggregate_metrics.png"
    fig.savefig(aggregate_path, dpi=200)
    plt.close(fig)
    print(f"Saved: {aggregate_path.name}")

    levels = sorted(
        {level for payload in models_payload.values() for level in payload.get("by_level", {})}
    )
    if levels:
        x_level = np.arange(len(levels))
        level_width = 0.8 / len(models)
        fig, ax = plt.subplots(figsize=(max(10, len(levels) * 2.2), 6.5), constrained_layout=True)
        for index, model in enumerate(models):
            values = [
                float(models_payload[model].get("by_level", {}).get(level, 0.0)) * 100
                for level in levels
            ]
            ax.bar(
                x_level - 0.4 + level_width / 2 + index * level_width,
                values,
                width=level_width,
                label=MODEL_LABELS.get(model, model),
                color=MODEL_COLORS.get(model, "#888"),
            )
        ax.set_xticks(x_level)
        ax.set_xticklabels(levels)
        ax.set_ylim(0, 105)
        ax.set_ylabel("Question accuracy (%)")
        ax.set_title("DAEval Accuracy by Difficulty", fontweight="bold")
        ax.legend()
        ax.grid(alpha=0.25, axis="y")
        level_path = charts_dir / "06_daeval_difficulty_breakdown.png"
        fig.savefig(level_path, dpi=200)
        plt.close(fig)
        print(f"Saved: {level_path.name}")

    concepts = sorted(
        {concept for payload in models_payload.values() for concept in payload.get("by_concept", {})}
    )
    if concepts:
        grid = np.array([
            [
                float(models_payload[model].get("by_concept", {}).get(concept, 0.0)) * 100
                for concept in concepts
            ]
            for model in models
        ])
        fig, ax = plt.subplots(
            figsize=(max(12, len(concepts) * 0.75), max(3.5, len(models) * 1.1 + 2)),
            constrained_layout=True,
        )
        image = ax.imshow(grid, cmap="RdYlGn", vmin=0, vmax=100, aspect="auto")
        for row in range(len(models)):
            for column in range(len(concepts)):
                ax.text(column, row, f"{grid[row, column]:.0f}", ha="center", va="center", fontsize=8)
        ax.set_yticks(range(len(models)))
        ax.set_yticklabels(labels)
        ax.set_xticks(range(len(concepts)))
        ax.set_xticklabels(concepts, rotation=40, ha="right", fontsize=8)
        ax.set_title("DAEval Accuracy by Concept", fontweight="bold")
        fig.colorbar(image, ax=ax, label="Question accuracy (%)")
        concept_path = charts_dir / "08_daeval_concept_heatmap.png"
        fig.savefig(concept_path, dpi=200)
        plt.close(fig)
        print(f"Saved: {concept_path.name}")


def main():
    if len(sys.argv) < 2 or sys.argv[1] not in common.TRACKS:
        print(
            f"Usage: python plot_results.py <{'|'.join(common.TRACKS)}> "
            "[--results-tag NAME]"
        )
        return
    try:
        results_tag = None
        if "--results-tag" in sys.argv:
            index = sys.argv.index("--results-tag")
            if index + 1 >= len(sys.argv):
                raise ValueError("--results-tag requires a value")
            results_tag = sys.argv[index + 1]
        common.set_track(sys.argv[1], results_tag=results_tag)
    except ValueError as error:
        print(f"Error: {error}")
        return
    score_label = "Accuracy"

    charts_dir = common.RESULTS_DIR / "charts"
    charts_dir.mkdir(parents=True, exist_ok=True)

    results_path = common.RESULTS_DIR / "results.csv"
    if not results_path.exists():
        print(f"No results found yet. Run: python run_benchmark.py {common.CURRENT_TRACK} <model>")
        return

    full_df = common.load_results_deduped(results_path)
    available = {m: full_df[full_df["model_key"] == m].reset_index(drop=True)
                 for m in full_df["model_key"].unique()}

    print(f"[{common.CURRENT_TRACK}] Models found: {list(available.keys())}\n")
    upload_seconds = load_upload_seconds()
    deepseek_costs = load_deepseek_costs()
    all_scenarios = sorted(full_df["scenario_id"].unique())
    failures = {m: failure_reason(df) for m, df in available.items()}
    for m, reason in failures.items():
        if reason:
            print(f"[WARNING] {MODEL_LABELS.get(m, m)} failed on every scenario: {reason}")

    # --- 0) TOTAL cost + TOTAL time across all scenarios ---
    # Keep one x-position per model. DeepSeek gets two touching bars in its cost
    # group because the same measured token usage has two possible list prices:
    # the QwenCloud route actually used and DeepSeek's first-party API reference.
    fig, axes = plt.subplots(1, 2, figsize=(18, 6.5), constrained_layout=True)
    models = list(available.keys())
    total_cost = [available[m]["total_cost_usd"].sum() for m in models]
    total_time_by_model = {
        m: float(available[m]["total_elapsed_seconds"].sum()) for m in models
    }
    time_extrapolation = {}
    for model in models:
        model_df = available[model]
        attempted_count = int((model_df["total_attempts"].fillna(0) > 0).sum())
        provider_limited = (
            "final_error_type" in model_df.columns
            and model_df["final_error_type"].fillna("").eq("provider_capability").all()
        )
        if provider_limited and 0 < attempted_count < len(all_scenarios):
            raw_seconds = total_time_by_model[model]
            total_time_by_model[model] = (
                raw_seconds * len(all_scenarios) / attempted_count
            )
            time_extrapolation[model] = {
                "attempted": attempted_count,
                "total": len(all_scenarios),
                "raw_seconds": raw_seconds,
            }
    total_time = [total_time_by_model[m] for m in models]
    unknown_cost = [int(available[m]["total_cost_usd"].isna().sum()) for m in models]
    failed_count = [int((~available[m]["successful"].fillna(False).astype(bool)).sum())
                    for m in models]
    deepseek_reference_total = None
    if "deepseek" in available and not deepseek_costs.empty:
        deepseek_scenarios = set(available["deepseek"]["scenario_id"].astype(str))
        matching_costs = deepseek_costs[
            deepseek_costs.index.astype(str).isin(deepseek_scenarios)
        ]
        if not matching_costs.empty:
            deepseek_reference_total = matching_costs["deepseek_direct_cost_usd"].sum()

    x_total = np.arange(len(models))

    # Cost panel. Normal models use one bar; DeepSeek uses an attached pair.
    cost_ax = axes[0]
    normal_width = 0.68
    deepseek_pair_width = normal_width / 2
    for index, (x_pos, model, value) in enumerate(zip(x_total, models, total_cost)):
        if model == "deepseek" and deepseek_reference_total is not None:
            cloud_bar = cost_ax.bar(
                x_pos - deepseek_pair_width / 2,
                value,
                width=deepseek_pair_width,
                color=MODEL_COLORS["deepseek"],
                zorder=3,
            )[0]
            direct_bar = cost_ax.bar(
                x_pos + deepseek_pair_width / 2,
                deepseek_reference_total,
                width=deepseek_pair_width,
                color="#bfdbfe",
                edgecolor="#1d4ed8",
                hatch="//",
                zorder=3,
            )[0]
            cloud_label = f"${value:.3f}\nQwenCloud"
            if failed_count[index]:
                cloud_label += f"\n({failed_count[index]} failed)"
            cost_ax.annotate(
                cloud_label,
                (cloud_bar.get_x() + cloud_bar.get_width() / 2, cloud_bar.get_height()),
                xytext=(0, 4), textcoords="offset points",
                ha="center", va="bottom", fontweight="bold", fontsize=8,
            )
            cost_ax.annotate(
                f"${deepseek_reference_total:.3f}\nOfficial API price",
                (direct_bar.get_x() + direct_bar.get_width() / 2, direct_bar.get_height()),
                xytext=(0, 4), textcoords="offset points",
                ha="center", va="bottom", fontweight="bold", fontsize=8,
            )
            continue

        bar = cost_ax.bar(
            x_pos, value, width=normal_width,
            color=MODEL_COLORS.get(model, "#888"), zorder=3,
        )[0]
        label = f"${value:.3f}"
        if failures[model]:
            label += "\n(FAILED)"
        elif failed_count[index]:
            label += f"\n({failed_count[index]} failed)"
        if unknown_cost[index]:
            label += f"\n(+{unknown_cost[index]} unknown)"
        cost_ax.annotate(
            label,
            (bar.get_x() + bar.get_width() / 2, bar.get_height()),
            xytext=(0, 4), textcoords="offset points",
            ha="center", va="bottom", fontweight="bold", fontsize=9,
        )

    cost_ax.set_title(f"TOTAL Cost (all {len(all_scenarios)} scenarios)", fontweight="bold")
    cost_ax.set_ylabel("USD")
    cost_ax.set_xticks(x_total)
    cost_ax.set_xticklabels([TOTAL_CHART_LABELS.get(m, m) for m in models], fontsize=9)
    cost_ax.grid(alpha=0.3, axis="y", zorder=0)
    cost_ax.margins(x=0.06)
    cost_ax.set_ylim(top=max(total_cost + ([deepseek_reference_total] if deepseek_reference_total is not None else [0])) * 1.20)
    if deepseek_reference_total is not None:
        cost_ax.legend(
            handles=[
                Patch(facecolor=MODEL_COLORS["deepseek"], label="DeepSeek via QwenCloud"),
                Patch(facecolor="#bfdbfe", edgecolor="#1d4ed8", hatch="//",
                      label="DeepSeek official API price"),
            ],
            loc="upper right", fontsize=8, framealpha=0.95,
        )

    # Time panel. Both DeepSeek price bars describe the same measured run, so time
    # remains a single bar rather than being duplicated.
    time_ax = axes[1]
    time_bars = time_ax.bar(
        x_total, total_time, width=normal_width,
        color=[MODEL_COLORS.get(m, "#888") for m in models], zorder=3,
    )
    for index, (bar, value, model) in enumerate(zip(time_bars, total_time, models)):
        label = f"{value:.0f}s"
        if failures[model]:
            label += "\n(FAILED)"
        elif failed_count[index]:
            label += f"\n({failed_count[index]} failed)"
        if model in time_extrapolation:
            meta = time_extrapolation[model]
            label += f"\n(est. {meta['attempted']}→{meta['total']})"
        time_ax.annotate(
            label,
            (bar.get_x() + bar.get_width() / 2, bar.get_height()),
            xytext=(0, 4), textcoords="offset points",
            ha="center", va="bottom", fontweight="bold", fontsize=9,
        )
    time_ax.set_title(f"TOTAL Time (all {len(all_scenarios)} scenarios)", fontweight="bold")
    time_ax.set_ylabel("seconds")
    time_ax.set_xticks(x_total)
    time_ax.set_xticklabels([TOTAL_CHART_LABELS.get(m, m) for m in models], fontsize=9)
    time_ax.grid(alpha=0.3, axis="y", zorder=0)
    time_ax.margins(x=0.06)
    time_ax.set_ylim(top=max(total_time) * 1.16)

    fig.suptitle(f"Benchmark ({common.CURRENT_TRACK}): Total Cost and Time Comparison",
                 fontsize=13, fontweight="bold")
    fig.savefig(charts_dir / "00_total_cost_time.png", dpi=200)
    plt.close(fig)
    print("Saved: 00_total_cost_time.png")

    # --- 1) Cost/time comparison per scenario ---
    scenario_chart_width = min(42, max(18, len(all_scenarios) * 1.05))
    fig, axes = plt.subplots(1, 2, figsize=(scenario_chart_width, 7))
    width = 0.8 / max(len(available), 1)
    x = np.arange(len(all_scenarios))
    has_failed_points = False
    for i, (model, df) in enumerate(available.items()):
        df_idx = df.set_index("scenario_id").reindex(all_scenarios)
        offsets = x + i * width - 0.4 + width / 2
        axes[0].bar(offsets, df_idx["total_cost_usd"], width=width, label=MODEL_LABELS.get(model, model),
                    color=MODEL_COLORS.get(model, "#888"))
        axes[1].bar(offsets, df_idx["total_elapsed_seconds"], width=width, label=MODEL_LABELS.get(model, model),
                    color=MODEL_COLORS.get(model, "#888"))
        if model == "deepseek" and not deepseek_costs.empty:
            direct_values = [
                deepseek_costs.loc[str(sid), "deepseek_direct_cost_usd"]
                if str(sid) in deepseek_costs.index else np.nan
                for sid in all_scenarios
            ]
            axes[0].bar(
                offsets,
                direct_values,
                width=width * 0.5,
                label="DeepSeek V4 Pro (direct-price reference)",
                color="#bfdbfe",
                edgecolor="#1d4ed8",
                hatch="//",
            )
        for offset, (_, row) in zip(offsets, df_idx.iterrows()):
            if pd.notna(row.get("successful")) and not bool(row.get("successful")):
                has_failed_points = True
                cost = row.get("total_cost_usd")
                cost_y = 0 if pd.isna(cost) else float(cost)
                axes[0].scatter(
                    offset, cost_y, marker="X", s=34, color="#b91c1c",
                    edgecolor="white", linewidth=0.5, zorder=6, clip_on=False,
                )
                elapsed = row.get("total_elapsed_seconds")
                time_y = 0 if pd.isna(elapsed) else float(elapsed)
                axes[1].scatter(
                    offset, time_y, marker="X", s=34, color="#b91c1c",
                    edgecolor="white", linewidth=0.5, zorder=6, clip_on=False,
                )

    for ax, title, ylabel in [(axes[0], "Cost per scenario", "$"), (axes[1], "Time per scenario", "seconds")]:
        ax.set_xticks(x)
        ax.set_xticklabels(all_scenarios, rotation=45, ha="right", rotation_mode="anchor")
        ax.set_title(title, fontweight="bold")
        ax.set_ylabel(ylabel)
        handles, labels = ax.get_legend_handles_labels()
        if has_failed_points:
            handles.append(Line2D(
                [0], [0], marker="X", linestyle="none", markersize=7,
                markerfacecolor="#b91c1c", markeredgecolor="white",
            ))
            labels.append("Failed scenario")
        ax.legend(handles, labels, fontsize=8, ncol=2, loc="upper left")
        ax.grid(alpha=0.3, axis="y")
        ax.margins(x=0.015)

    fig.suptitle("Benchmark: Cost and Time by Scenario",
                 fontsize=13, fontweight="bold")
    fig.tight_layout(rect=(0, 0.04, 1, 0.96))
    fig.savefig(charts_dir / "01_cost_time_per_scenario.png", dpi=200)
    plt.close(fig)
    print("Saved: 01_cost_time_per_scenario.png")

    # --- 7) DeepSeek provider cost vs first-party price reference ---
    if not deepseek_costs.empty:
        scenario_order = [str(sid) for sid in all_scenarios if str(sid) in deepseek_costs.index]
        if scenario_order:
            qwencloud_values = deepseek_costs.loc[scenario_order, "qwencloud_cost_usd"].values
            direct_values = deepseek_costs.loc[scenario_order, "deepseek_direct_cost_usd"].values
            x_deepseek = np.arange(len(scenario_order))
            bar_width = 0.38
            fig, ax = plt.subplots(figsize=(max(11, len(scenario_order) * 0.65), 6))
            provider_bars = ax.bar(
                x_deepseek - bar_width / 2,
                qwencloud_values,
                bar_width,
                label="QwenCloud list cost (actual API route)",
                color=MODEL_COLORS["deepseek"],
            )
            direct_bars = ax.bar(
                x_deepseek + bar_width / 2,
                direct_values,
                bar_width,
                label="DeepSeek direct list-price reference",
                color="#bfdbfe",
                edgecolor="#1d4ed8",
                hatch="//",
            )
            for bars in (provider_bars, direct_bars):
                for bar in bars:
                    value = bar.get_height()
                    ax.text(
                        bar.get_x() + bar.get_width() / 2,
                        value,
                        f"${value:.4f}",
                        ha="center",
                        va="bottom",
                        rotation=90,
                        fontsize=7,
                    )
            ax.set_xticks(x_deepseek)
            ax.set_xticklabels(scenario_order)
            ax.set_ylabel("USD")
            ax.set_title(
                "DeepSeek V4 Pro: QwenCloud Cost vs DeepSeek Direct Reference\n"
                f"Totals: ${qwencloud_values.sum():.4f} QwenCloud / "
                f"${direct_values.sum():.4f} DeepSeek direct",
                fontweight="bold",
            )
            ax.legend()
            ax.grid(alpha=0.3, axis="y")
            fig.tight_layout()
            fig.savefig(charts_dir / "07_deepseek_dual_cost.png", dpi=200)
            plt.close(fig)
            print("Saved: 07_deepseek_dual_cost.png")

    # --- 2) Upload time + "real total time" (including upload) ---
    if upload_seconds:
        fig, axes = plt.subplots(1, 2, figsize=(18, 6.5), constrained_layout=True)
        models = list(available.keys())
        x_upload = np.arange(len(models))
        compact_labels = [TOTAL_CHART_LABELS.get(m, m) for m in models]

        up_vals = [upload_seconds.get(m, 0.0) for m in models]
        bars = axes[0].bar(
            x_upload, up_vals, width=0.68,
            color=[MODEL_COLORS.get(m, "#888") for m in models],
        )
        for b, v in zip(bars, up_vals):
            axes[0].text(b.get_x() + b.get_width() / 2, b.get_height(), f"{v:.1f}s",
                        ha="center", va="bottom", fontweight="bold", fontsize=9)
        axes[0].set_title("Time to Upload All Files (one-time)", fontweight="bold")
        axes[0].set_ylabel("seconds")
        axes[0].set_xticks(x_upload)
        axes[0].set_xticklabels(
            compact_labels, rotation=22, ha="right", rotation_mode="anchor", fontsize=9
        )
        axes[0].margins(x=0.05)
        axes[0].grid(alpha=0.3, axis="y")

        total_vals = []
        for m in models:
            scenario_total = total_time_by_model[m]
            total_vals.append(scenario_total + upload_seconds.get(m, 0.0))
        bars = axes[1].bar(
            x_upload, total_vals, width=0.68,
            color=[MODEL_COLORS.get(m, "#888") for m in models],
        )
        for b, v, model in zip(bars, total_vals, models):
            label = f"{v:.0f}s"
            if model in time_extrapolation:
                meta = time_extrapolation[model]
                label += f"\n(est. {meta['attempted']}→{meta['total']})"
            axes[1].text(b.get_x() + b.get_width() / 2, b.get_height(), label,
                        ha="center", va="bottom", fontweight="bold", fontsize=9)
        axes[1].set_title(f"Upload + All {len(all_scenarios)} Scenarios, TOTAL Time\n"
                          f"(a real user attaching files and asking {len(all_scenarios)} questions)",
                          fontweight="bold", fontsize=11)
        axes[1].set_ylabel("seconds")
        axes[1].set_xticks(x_upload)
        axes[1].set_xticklabels(
            compact_labels, rotation=22, ha="right", rotation_mode="anchor", fontsize=9
        )
        axes[1].margins(x=0.05)
        axes[1].grid(alpha=0.3, axis="y")

        fig.suptitle("Real Time Comparison Including File Upload", fontsize=13, fontweight="bold")
        fig.savefig(charts_dir / "02_upload_and_total_time.png", dpi=200)
        plt.close(fig)
        print("Saved: 02_upload_and_total_time.png")
    else:
        print(f"No upload time records found ({common.CURRENT_TRACK}/results/upload_seconds.json) - skipping this chart.")

    # --- 3) Score (from grade_results.py) ---
    scores_path = common.RESULTS_DIR / "accuracy_scores.csv"
    if not scores_path.exists():
        print(f"\n{scores_path.name} not found - skipping score chart. Run: python grade_results.py {common.CURRENT_TRACK}")
    else:
        scores_df = pd.read_csv(scores_path)
        models = [m for m in available.keys() if m in scores_df["model_key"].unique()]

        # 3a) scenario x model heatmap. DABstep shows official binary correctness on top
        # and the unofficial partial-credit percentage directly below it.
        model_tick_labels = [
            f"{MODEL_LABELS.get(m, m)}\n({failures[m]})"
            if failures.get(m) else MODEL_LABELS.get(m, m)
            for m in models
        ]
        score_rows = [
            scores_df[scores_df["model_key"] == m]
            .set_index("scenario_id").reindex(all_scenarios)
            for m in models
        ]
        if common.CURRENT_TRACK == "dabstep" and "partial_score" in scores_df.columns:
            binary_grid = np.array([
                (row["accuracy_score"].fillna(0).values > 0).astype(int)
                for row in score_rows
            ])
            partial_grid = np.array([
                row["partial_score"].fillna(0).values * 100
                for row in score_rows
            ])
            fig, heat_axes = plt.subplots(
                2, 1,
                figsize=(max(16, len(all_scenarios) * 0.82), 2.0 * len(models) + 6),
                constrained_layout=True,
            )
            binary_im = heat_axes[0].imshow(
                binary_grid, cmap="RdYlGn", vmin=0, vmax=1, aspect="auto"
            )
            partial_im = heat_axes[1].imshow(
                partial_grid, cmap="RdYlGn", vmin=0, vmax=100, aspect="auto"
            )
            for i in range(len(models)):
                for j in range(len(all_scenarios)):
                    heat_axes[0].text(
                        j, i, str(binary_grid[i, j]), ha="center", va="center",
                        color="black", fontweight="bold", fontsize=8,
                    )
                    heat_axes[1].text(
                        j, i, f"{partial_grid[i, j]:.0f}%", ha="center", va="center",
                        color="black", fontweight="bold", fontsize=7,
                    )
            for ax in heat_axes:
                ax.set_yticks(range(len(models)))
                ax.set_yticklabels(model_tick_labels)
                ax.set_xticks(range(len(all_scenarios)))
                ax.set_xticklabels(all_scenarios, rotation=45, ha="right")
            heat_axes[0].set_title(
                "Official binary correctness (1 = correct, 0 = incorrect)",
                fontsize=12, fontweight="bold",
            )
            heat_axes[1].set_title(
                "Partial credit (%) — answer similarity / Jaccard, unofficial",
                fontsize=12, fontweight="bold",
            )
            binary_cbar = fig.colorbar(binary_im, ax=heat_axes[0], fraction=0.025, pad=0.02)
            binary_cbar.set_ticks([0, 1])
            binary_cbar.set_label("Binary")
            fig.colorbar(partial_im, ax=heat_axes[1], fraction=0.025, pad=0.02,
                         label="Partial credit (%)")
            fig.suptitle("DABstep Accuracy by Scenario", fontsize=14, fontweight="bold")
        else:
            grid = np.array([row["accuracy_score"].fillna(0).values for row in score_rows])
            fig, ax = plt.subplots(
                figsize=(min(42, max(12, len(all_scenarios) * 0.45)), 1.2 * len(models) + 2)
            )
            im = ax.imshow(grid, cmap="RdYlGn", vmin=0, vmax=100, aspect="auto")
            for i in range(len(models)):
                for j in range(len(all_scenarios)):
                    ax.text(j, i, f"{grid[i, j]:.0f}", ha="center", va="center",
                            color="black", fontweight="bold", fontsize=9)
            ax.set_yticks(range(len(models)))
            ax.set_yticklabels(model_tick_labels)
            ax.set_xticks(range(len(all_scenarios)))
            ax.set_xticklabels(
                all_scenarios,
                rotation=90 if len(all_scenarios) > 30 else 0,
                fontsize=6 if len(all_scenarios) > 60 else 9,
            )
            ax.set_title(f"{score_label} Score (0-100, automatic)",
                         fontsize=12, fontweight="bold")
            fig.colorbar(im, ax=ax, label=f"{score_label} Score")
            fig.tight_layout()
        fig.savefig(charts_dir / "03_accuracy_heatmap.png", dpi=200)
        plt.close(fig)
        print("Saved: 03_accuracy_heatmap.png")

        plot_published_baseline_comparison(scores_df, charts_dir)
        if common.is_daeval_track():
            plot_daeval_metric_charts(charts_dir)

        # 3b) binary accuracy vs. partial credit (dabstep only - "partial_score" doesn't
        # exist for doc_reasoning, whose accuracy_score is already a graduated closeness
        # measure). This makes visible what the binary heatmap above hides: a scenario like
        # 1681 (10/10 correct IDs + 2 extra) scores 0 in the binary chart but ~0.83 here -
        # "completely wrong" and "almost right" look identical above, not here.
        if common.CURRENT_TRACK == "dabstep" and "partial_score" in scores_df.columns:
            fig, ax = plt.subplots(figsize=(16, 7), constrained_layout=True)
            binary_avg = scores_df.groupby("model_key")["accuracy_score"].mean().reindex(models)
            partial_avg = (scores_df.groupby("model_key")["partial_score"].mean() * 100).reindex(models)
            x = range(len(models))
            width = 0.35
            bars1 = ax.bar([i - width / 2 for i in x], binary_avg.values, width,
                          label="Binary (official protocol)", color=[MODEL_COLORS.get(m, "#888") for m in models])
            bars2 = ax.bar([i + width / 2 for i in x], partial_avg.values, width,
                          label="Partial credit (Jaccard/closeness, unofficial)", color=[MODEL_COLORS.get(m, "#888") for m in models], alpha=0.5, hatch="//")
            for b, v in zip(bars1, binary_avg.values):
                ax.text(b.get_x() + b.get_width() / 2, b.get_height(), f"{v:.1f}", ha="center", va="bottom", fontsize=9)
            for b, v in zip(bars2, partial_avg.values):
                ax.text(b.get_x() + b.get_width() / 2, b.get_height(), f"{v:.1f}", ha="center", va="bottom", fontsize=9)
            ax.set_xticks(list(x))
            ax.set_xticklabels(
                [TOTAL_CHART_LABELS.get(m, m) for m in models],
                rotation=18, ha="right", rotation_mode="anchor", fontsize=10,
            )
            ax.margins(x=0.025)
            ax.set_ylim(0, 105)
            ax.set_ylabel("Score (0-100)", fontsize=11)
            ax.set_title("Binary vs. Partial-Credit Score (dabstep) - how close the wrong answers were",
                         fontsize=12, fontweight="bold")
            ax.legend()
            ax.grid(alpha=0.3, axis="y")
            fig.savefig(charts_dir / "05_partial_credit.png", dpi=200)
            plt.close(fig)
            print("Saved: 05_partial_credit.png")

            # 3d) per-scenario breakdown table (binary vs partial), the raw numbers behind 3c
            fig, ax = plt.subplots(figsize=(12, 0.5 * len(all_scenarios) + 1.5))
            ax.axis("off")
            table_rows = []
            for sid in all_scenarios:
                row = [str(sid)]
                for m in models:
                    sub = scores_df[(scores_df["model_key"] == m) & (scores_df["scenario_id"] == sid)]
                    if sub.empty:
                        row.append("-")
                    else:
                        acc = sub["accuracy_score"].iloc[0]
                        part = sub["partial_score"].iloc[0] * 100
                        row.append(f"{acc:.0f} / {part:.0f}")
                table_rows.append(row)
            tbl = ax.table(cellText=table_rows, colLabels=["Scenario"] + [MODEL_LABELS.get(m, m) for m in models],
                          loc="center", cellLoc="center")
            tbl.auto_set_font_size(False)
            tbl.set_fontsize(9)
            tbl.scale(1, 1.5)
            ax.set_title("Per-scenario: Binary / Partial-credit score", fontsize=12, fontweight="bold", pad=20)
            fig.tight_layout()
            fig.savefig(charts_dir / "06_per_scenario_breakdown.png", dpi=200)
            plt.close(fig)
            print("Saved: 06_per_scenario_breakdown.png")

    # --- Console: reference info + response summaries ---
    print("\n" + "=" * 90)
    print("RESPONSE COMPARISON (for detailed review):")
    print("=" * 90)
    for scenario_id in all_scenarios:
        print(f"\n### {scenario_id} ###")
        print(f"REFERENCE: {_reference_text_for(scenario_id)}")
        for model, df in available.items():
            row = df[df["scenario_id"] == scenario_id]
            if row.empty:
                continue
            text = str(row.iloc[0]["response_text"])
            print(f"  [{MODEL_LABELS.get(model, model)}]: {text[:250]}")

    print(f"\nAll charts saved to {charts_dir}.")


if __name__ == "__main__":
    main()
