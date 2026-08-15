"""Pinned ten-task subsets selected without looking at model performance."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class BenchmarkManifest:
    name: str
    suite_id: int
    suite_alias: str
    problem_type: str
    selection_policy: str
    task_ids: tuple[int, ...]


MANIFESTS = {
    "openml_cc18_10": BenchmarkManifest(
        name="openml_cc18_10",
        suite_id=99,
        suite_alias="OpenML-CC18",
        problem_type="classification",
        selection_policy=(
            "The first ten tasks in the canonical OpenML-CC18 suite order; no score-based "
            "selection. This keeps the download compact while retaining binary and multiclass "
            "problems, categorical and numerical inputs, and 625-20,000 rows."
        ),
        task_ids=(3, 6, 11, 12, 14, 15, 16, 18, 22, 23),
    ),
    "openml_cc18_30": BenchmarkManifest(
        name="openml_cc18_30",
        suite_id=99,
        suite_alias="OpenML-CC18",
        problem_type="classification",
        selection_policy=(
            "The first thirty tasks in the canonical OpenML-CC18 suite order; no score-based "
            "selection. The first ten exactly preserve openml_cc18_10, allowing an existing "
            "completed run to continue with twenty new tasks."
        ),
        task_ids=(
            3, 6, 11, 12, 14, 15, 16, 18, 22, 23,
            28, 29, 31, 32, 37, 43, 45, 49, 53, 219,
            2074, 2079, 3021, 3022, 3481, 3549, 3560, 3573, 3902, 3903,
        ),
    ),
    "openml_ctr23_10": BenchmarkManifest(
        name="openml_ctr23_10",
        suite_id=353,
        suite_alias="OpenML-CTR23",
        problem_type="regression",
        selection_policy=(
            "The ten smallest tasks by published row count in OpenML-CTR23; no score-based "
            "selection. The subset totals roughly ten thousand rows and minimizes disk use."
        ),
        task_ids=(
            361618,  # forest_fires
            361619,  # student_performance_por
            361617,  # energy_efficiency
            361622,  # cars
            361621,  # QSAR_fish_toxicity
            361237,  # concrete_compressive_strength
            361243,  # geographical_origin_of_music
            361244,  # solar_flare
            361264,  # socmob
            361616,  # Moneyball
        ),
    ),
}


def get_manifest(name: str) -> BenchmarkManifest:
    try:
        return MANIFESTS[str(name)]
    except KeyError as exc:
        raise ValueError(
            f"Unknown predictive benchmark {name!r}; choose from {', '.join(MANIFESTS)}"
        ) from exc


__all__ = ["BenchmarkManifest", "MANIFESTS", "get_manifest"]
