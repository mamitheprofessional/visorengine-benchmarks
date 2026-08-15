#!/usr/bin/env python3
"""Create honest paired comparison charts for a compact OpenML benchmark."""
from __future__ import annotations

import argparse
import os
import sys
import tempfile
from pathlib import Path

_MODULE_ROOT = Path(__file__).resolve().parent


def _user_cache_dir() -> Path:
    """Keep generated plotting state outside the publication tree."""
    preferred = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
    candidates = (
        preferred / "visorai-public-benchmarks" / "matplotlib",
        Path(tempfile.gettempdir()) / "visorai-public-benchmarks" / "matplotlib",
    )
    for candidate in candidates:
        try:
            candidate.mkdir(parents=True, exist_ok=True)
            return candidate
        except OSError:
            continue
    return candidates[-1]


os.environ.setdefault("MPLCONFIGDIR", str(_user_cache_dir()))
system_fontconfig = Path("/etc/fonts/fonts.conf")
if system_fontconfig.is_file():
    os.environ.setdefault("FONTCONFIG_FILE", str(system_fontconfig))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = _MODULE_ROOT
RESULTS_ROOT = ROOT / "results"
BENCHMARKS = ("openml_cc18_10", "openml_cc18_30", "openml_ctr23_10")
SYSTEM_COLORS = {
    "visorengine-light": "#118c72",
    "visorengine-high": "#4f7654",
    "flaml": "#bd8b2b",
    "autogluon": "#dcad4b",
}
# Display-only text. Chart/report data keeps using the raw "system" identifiers above so
# grouping, joins and comparison.csv stay stable across runs; only the rendered chart text
# (bar/x-tick labels and legend) is remapped here.
SYSTEM_LABELS = {
    "visorengine-light": "visorengine_v3-light",
    "visorengine-high": "visorengine_v3-high",
}


def _latest_successes(results: pd.DataFrame) -> pd.DataFrame:
    required = {
        "system", "task_id", "dataset", "fold", "repeat", "status",
        "benchmark_metric", "benchmark_score", "runtime_seconds",
    }
    missing = required - set(results.columns)
    if missing:
        raise ValueError("results.csv is missing columns: " + ", ".join(sorted(missing)))
    latest = results.drop_duplicates(
        subset=["system", "task_id", "fold", "repeat"], keep="last"
    )
    return latest[latest["status"] == "success"].copy()


def _paired_results(results: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    successful = _latest_successes(results)
    systems = sorted(successful["system"].astype(str).unique())
    if len(systems) < 2:
        raise ValueError(
            "At least two systems must complete tasks before a comparison can be plotted."
        )
    key = ["task_id", "fold", "repeat"]
    coverage = successful.groupby(key)["system"].nunique()
    common_keys = coverage[coverage == len(systems)].index
    if not len(common_keys):
        raise ValueError("The systems have no successfully completed task/fold in common.")
    paired = successful.set_index(key).loc[common_keys].reset_index()
    paired["task_rank"] = paired.groupby(key)["benchmark_score"].rank(
        method="average", ascending=False
    )
    return paired, systems


def _winner_table(paired: pd.DataFrame, systems: list[str]) -> pd.DataFrame:
    key = ["task_id", "fold", "repeat"]
    rows = []
    for _, group in paired.groupby(key, sort=False):
        best = float(group["benchmark_score"].max())
        winners = group.loc[
            np.isclose(group["benchmark_score"], best, rtol=1e-9, atol=1e-12), "system"
        ].astype(str).tolist()
        for system in systems:
            rows.append({
                "system": system,
                "unique_win": int(len(winners) == 1 and system in winners),
                "tie": int(len(winners) > 1 and system in winners),
            })
    return pd.DataFrame(rows).groupby("system", as_index=False).sum().set_index("system").reindex(systems)


def _write_report(
    path: Path, benchmark: str, paired: pd.DataFrame, systems: list[str],
    winners: pd.DataFrame, rank: pd.Series, runtime: pd.Series,
) -> None:
    keys = ["task_id", "fold", "repeat"]
    task_count = paired[keys].drop_duplicates().shape[0]
    lines = [
        f"# {benchmark} comparison report", "",
        f"Paired evaluation covers **{task_count} common task/folds**. A task win means the "
        "system achieved the better primary test metric; it does not mean a binary correct answer.", "",
        "| System | Unique task wins | Ties | Mean rank ↓ | Mean runtime |", "|---|---:|---:|---:|---:|",
    ]
    for system in systems:
        lines.append(
            f"| {system} | {int(winners.loc[system, 'unique_win'])} | "
            f"{int(winners.loc[system, 'tie'])} | {rank.loc[system]:.3f} | "
            f"{runtime.loc[system]:.2f}s |"
        )
    lines += ["", "## Task-level winners", "", "| Task | Dataset | Metric | Winner | Scores |", "|---:|---|---|---|---|"]
    for _, group in paired.groupby(keys, sort=True):
        best = float(group["benchmark_score"].max())
        winning = group[np.isclose(group["benchmark_score"], best, rtol=1e-9, atol=1e-12)]
        winner = ", ".join(winning["system"].astype(str))
        metric = str(group.iloc[0]["benchmark_metric"])
        value_column = metric if metric in group.columns else "benchmark_score"
        scores = "; ".join(
            f"{row['system']}={float(row[value_column]):.6f}" for _, row in group.iterrows()
        )
        lines.append(
            f"| {int(group.iloc[0]['task_id'])} | {group.iloc[0]['dataset']} | "
            f"{metric} | {winner} | {scores} |"
        )
    lines += [
        "", "## Reading the metrics", "",
        "- ROC-AUC and R²: higher is better.",
        "- Log loss: lower is better. Internally `benchmark_score = -log_loss` so every ranking "
        "uses the same higher-is-better convention.",
        "- Mean rank: lower is better; with two systems, a task winner receives rank 1 and the loser rank 2.",
        "", "## Scope", "",
        "This compact result uses the recorded OpenML task/folds only. It is not a full-suite or "
        "statistical superiority claim until all intended folds and systems are complete.",
        "", "The historical runtime values are descriptive only: FLAML/AutoGluon used one CPU "
        "and an explicit 300-second ceiling, while VisorEngine was not CPU- or wall-clock-capped. "
        "Do not interpret this table as an equal-resource speed benchmark.",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def create_charts(
    benchmark: str,
    *,
    input_path: Path | None = None,
    output_dir: Path | None = None,
) -> tuple[Path, Path, Path]:
    result_dir = output_dir or (RESULTS_ROOT / benchmark)
    result_path = input_path or (result_dir / "results.csv")
    if not result_path.is_file():
        raise FileNotFoundError(
            f"No results found at {result_path}. Run at least two systems first."
        )
    paired, systems = _paired_results(pd.read_csv(result_path))
    chart_dir = result_dir / "charts"
    chart_dir.mkdir(parents=True, exist_ok=True)

    comparison_path = result_dir / "comparison.csv"
    paired.sort_values(["task_id", "fold", "system"]).to_csv(comparison_path, index=False)

    colors = [SYSTEM_COLORS.get(system, "#6f735f") for system in systems]
    display_labels = [SYSTEM_LABELS.get(system, system) for system in systems]
    # Reserve explicit title/footer bands. ``bbox_inches='tight'`` previously pulled the footer
    # into the x-axis labels, making the explanatory sentence look attached to system names.
    fig, axes = plt.subplots(1, 3, figsize=(17, 6.15))
    fig.subplots_adjust(
        left=0.055, right=0.985, top=0.80, bottom=0.205, wspace=0.25,
    )
    rank = paired.groupby("system")["task_rank"].mean().reindex(systems)
    runtime = paired.groupby("system")["runtime_seconds"].mean().reindex(systems)
    winners = _winner_table(paired, systems)

    axes[0].bar(
        display_labels, winners["unique_win"], color=colors, width=0.62,
        label="Unique wins",
    )
    if winners["tie"].sum():
        axes[0].bar(display_labels, winners["tie"], bottom=winners["unique_win"],
                    color="#c9c9c2", width=0.62, label="Ties (shared best score)")
        axes[0].legend(frameon=False, loc="upper left", fontsize=9)
    axes[0].set_title("Task wins\nUnique wins + shared best scores", pad=12)
    axes[0].set_ylabel("Number of common task/folds")
    axes[0].set_ylim(0, max(1.0, float((winners["unique_win"] + winners["tie"]).max()) * 1.18))
    axes[0].grid(axis="y", alpha=0.18)
    for index, value in enumerate(winners["unique_win"]):
        ties = int(winners["tie"].iloc[index])
        total = float(value) + ties
        label = f"{int(value)} wins" + (f" + {ties} tie" if ties == 1 else f" + {ties} ties" if ties else "")
        axes[0].text(index, total + 0.10, label, ha="center", weight="bold", fontsize=9)

    axes[1].bar(display_labels, rank.values, color=colors, width=0.62)
    axes[1].set_title("Mean rank ↓\nLower is better · winner receives rank 1", pad=12)
    axes[1].set_ylabel("Average placement across common tasks")
    axes[1].set_ylim(0.8, max(2.0, float(rank.max()) + 0.35))
    axes[1].grid(axis="y", alpha=0.18)
    for index, value in enumerate(rank.values):
        axes[1].text(index, value + 0.04, f"{value:.2f}", ha="center", weight="bold")

    axes[2].bar(display_labels, runtime.values, color=colors, width=0.62)
    axes[2].set_title("Observed mean runtime ↓\nResources/stopping rules differ", pad=12)
    axes[2].set_ylabel("Seconds per task")
    axes[2].set_ylim(0, max(1.0, float(runtime.max()) * 1.18))
    axes[2].grid(axis="y", alpha=0.18)
    fastest = float(runtime.min())
    for index, value in enumerate(runtime.values):
        ratio = value / fastest if fastest else float("nan")
        suffix = "lowest observed" if np.isclose(ratio, 1.0) else f"{ratio:.1f}× observed"
        axes[2].text(index, value + max(runtime.max() * 0.02, 0.02),
                     f"{value:.1f}s\n{suffix}", ha="center", weight="bold")

    fig.suptitle(
        f"{benchmark} — paired comparison ({paired[['task_id', 'fold', 'repeat']].drop_duplicates().shape[0]} task/folds)",
        fontsize=15,
        fontweight="bold",
        y=0.955,
    )
    fig.text(
        0.5, 0.085,
        "Task win means the better primary test metric—not a correct/incorrect answer.",
        ha="center", fontsize=10, color="#4d4d4d",
    )
    fig.text(
        0.5, 0.052,
        "Tie = shared best score. Runtime is descriptive only; historical CPU and stopping limits were not equal.",
        ha="center", fontsize=9.5, color="#6a6a6a",
    )
    for axis in axes:
        axis.tick_params(axis="x", pad=7)
    overview_path = chart_dir / "01_paired_overview.png"
    fig.savefig(overview_path, dpi=180, facecolor="#fffdf9")
    plt.close(fig)

    metrics = list(dict.fromkeys(paired["benchmark_metric"].astype(str)))
    maximum_tasks = max(
        int((paired["benchmark_metric"] == metric).sum() / len(systems))
        for metric in metrics
    )
    # Give every task group a predictable horizontal budget. This keeps long dataset names and
    # three-system value labels readable when the chart is exported or scaled for social media.
    task_chart_width = max(15.0, min(24.0, 5.0 + maximum_tasks * 0.78))
    fig, axes = plt.subplots(
        len(metrics), 1,
        figsize=(task_chart_width, max(5.5, 4.9 * len(metrics))),
        squeeze=False,
    )
    fig.subplots_adjust(
        left=0.065, right=0.985, top=0.875, bottom=0.16,
        hspace=0.54 if len(metrics) > 1 else 0.25,
    )
    for axis, metric in zip(axes[:, 0], metrics):
        subset = paired[paired["benchmark_metric"] == metric].copy()
        subset["task_label"] = subset["dataset"].fillna("").astype(str)
        subset.loc[subset["task_label"] == "", "task_label"] = subset["task_id"].astype(str)
        value_column = metric if metric in subset.columns else "benchmark_score"
        pivot = subset.pivot_table(
            index="task_label", columns="system", values=value_column, aggfunc="mean"
        ).reindex(columns=systems)
        score_pivot = subset.pivot_table(
            index="task_label", columns="system", values="benchmark_score", aggfunc="mean"
        ).reindex(columns=systems)
        x = np.arange(len(pivot))
        width = 0.78 / len(systems)
        for index, system in enumerate(systems):
            offset = (index - (len(systems) - 1) / 2) * width
            bars = axis.bar(
                x + offset, pivot[system], width,
                label=SYSTEM_LABELS.get(system, system), color=colors[index],
            )
            for task_index, bar in enumerate(bars):
                score = score_pivot.iloc[task_index][system]
                best = score_pivot.iloc[task_index].max()
                is_winner = np.isclose(score, best, rtol=1e-9, atol=1e-12)
                # Values are positioned after the axis range is known below. Keep the bar and
                # winner state together so tall labels can go inside bars instead of colliding
                # with the panel title.
                bar._visor_label = (float(bar.get_height()), bool(is_winner))
        lower_is_better = metric in {"log_loss", "rmse", "mae"}
        label = metric.replace("_", " ")
        direction = "lower is better" if lower_is_better else "higher is better"
        axis.set_title(f"{label} by task — {direction}  ·  ★ task winner", pad=14)
        axis.set_xticks(x, pivot.index, rotation=32, ha="right", rotation_mode="anchor")
        axis.tick_params(axis="x", labelsize=9, pad=6)
        axis.set_ylabel(label)
        axis.axhline(0, color="#333333", linewidth=0.7)
        axis.grid(axis="y", alpha=0.18)
        low = float(np.nanmin(pivot.to_numpy()))
        high = float(np.nanmax(pivot.to_numpy()))
        span = max(high - low, abs(high) * 0.1, 0.1)
        axis_bottom = min(0.0, low - span * 0.08)
        # Near-perfect ROC-AUC values have a very small numerical span, so a percentage-based
        # margin alone is not enough for winner markers. Guarantee visual headroom as well.
        headroom = max(span * 0.22, max(abs(high), 1.0) * 0.07)
        axis_top = high + headroom
        axis.set_ylim(axis_bottom, axis_top)
        visible_span = max(axis_top - axis_bottom, 1e-12)
        inside_threshold = axis_bottom + visible_span * 0.23
        label_padding = visible_span * 0.018
        star_padding = visible_span * 0.025
        for container in axis.containers:
            for bar in container:
                if not hasattr(bar, "_visor_label"):
                    continue
                value, is_winner = bar._visor_label
                center = bar.get_x() + bar.get_width() / 2
                label_is_inside = value >= inside_threshold
                if label_is_inside:
                    axis.text(
                        center, value - label_padding, f"{value:.3f}",
                        ha="center", va="top", fontsize=7.2, rotation=90,
                        color="#202020", clip_on=True,
                    )
                else:
                    axis.text(
                        center, value + label_padding, f"{value:.3f}",
                        ha="center", va="bottom", fontsize=7.2, rotation=90,
                        color="#202020", clip_on=True,
                    )
                if is_winner:
                    axis.text(
                        center,
                        value + (
                            star_padding if label_is_inside
                            else label_padding + visible_span * 0.075
                        ),
                        "★",
                        ha="center", va="bottom", fontsize=8.5,
                        color="#171717", clip_on=True,
                    )
    legend_handles, legend_labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        legend_handles, legend_labels,
        loc="upper center", bbox_to_anchor=(0.5, 0.985),
        ncol=len(systems), frameon=False, fontsize=10,
        handlelength=1.8, columnspacing=2.2,
    )
    score_path = chart_dir / "02_task_scores.png"
    fig.savefig(score_path, dpi=180, bbox_inches="tight", facecolor="#fffdf9")
    plt.close(fig)
    report_path = result_dir / "benchmark_report.md"
    _write_report(report_path, benchmark, paired, systems, winners, rank, runtime)
    return overview_path, score_path, report_path


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("benchmark", choices=BENCHMARKS)
    parser.add_argument("--input", type=Path, help="Alternative sanitized results CSV")
    parser.add_argument("--output-dir", type=Path, help="Alternative chart/report directory")
    args = parser.parse_args(argv)
    try:
        overview, scores, report = create_charts(
            args.benchmark,
            input_path=args.input,
            output_dir=args.output_dir,
        )
    except (FileNotFoundError, ValueError) as exc:
        raise SystemExit(str(exc)) from exc
    print(f"Overview chart: {overview}")
    print(f"Per-task chart: {scores}")
    print(f"Readable report: {report}")
    print(f"Paired data: {overview.parents[1] / 'comparison.csv'}")


if __name__ == "__main__":
    main()
