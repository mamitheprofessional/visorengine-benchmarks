"""System adapters. Test labels are never passed into model selection."""
from __future__ import annotations

import time
import tempfile
import logging
from dataclasses import dataclass
from typing import Any

import pandas as pd

from evaluation import classification_metrics, regression_metrics


@dataclass
class SystemOutput:
    metrics: dict[str, Any]
    selected_model: str
    runtime_seconds: float
    details: dict[str, Any]


def _evaluate_model(model, test_frame: pd.DataFrame, target_column: str, problem_type: str):
    features = test_frame.drop(columns=[target_column])
    truth = test_frame[target_column]
    predictions = model.predict(features)
    if problem_type == "classification":
        probabilities = model.predict_proba(features) if hasattr(model, "predict_proba") else None
        return classification_metrics(
            truth,
            predictions,
            probabilities,
            classes=getattr(model, "classes_", None),
        )
    return regression_metrics(truth, predictions)


def run_flaml(
    train_frame: pd.DataFrame,
    test_frame: pd.DataFrame,
    *,
    target_column: str,
    problem_type: str,
    time_budget_seconds: int,
    seed: int,
) -> SystemOutput:
    try:
        from flaml import AutoML
    except ImportError as exc:
        raise RuntimeError(
            'FLAML is optional. Install it with: python -m pip install "flaml>=2.3,<3"'
        ) from exc

    x_train = train_frame.drop(columns=[target_column]).copy()
    y_train = train_frame[target_column].copy()
    x_test = test_frame.drop(columns=[target_column]).copy()
    # FLAML accepts string/object categoricals more consistently than pandas Categorical.
    for frame in (x_train, x_test):
        for column in frame.select_dtypes(include=["category"]).columns:
            frame[column] = frame[column].astype(object)

    task = "classification" if problem_type == "classification" else "regression"
    class_count = int(y_train.nunique(dropna=True)) if problem_type == "classification" else 0
    metric = (
        "roc_auc" if problem_type == "classification" and class_count == 2
        else "log_loss" if problem_type == "classification"
        else "rmse"
    )
    automl = AutoML()
    started = time.perf_counter()
    automl.fit(
        X_train=x_train,
        y_train=y_train,
        task=task,
        metric=metric,
        # A lightweight, reproducible AutoML baseline. Both learners use the
        # existing scikit-learn install; no GPU/XGBoost bundle is required.
        estimator_list=["rf", "extra_tree"],
        time_budget=max(1, int(time_budget_seconds)),
        n_jobs=1,
        seed=int(seed),
        verbose=0,
    )
    predictions = automl.predict(x_test)
    if problem_type == "classification":
        probabilities = automl.predict_proba(x_test)
        metrics = classification_metrics(
            test_frame[target_column],
            predictions,
            probabilities,
            classes=getattr(automl, "classes_", None),
        )
    else:
        metrics = regression_metrics(test_frame[target_column], predictions)
    return SystemOutput(
        metrics=metrics,
        selected_model=str(getattr(automl, "best_estimator", "unknown")),
        runtime_seconds=time.perf_counter() - started,
        details={"time_budget_seconds": int(time_budget_seconds), "optimization_metric": metric},
    )


def run_autogluon(
    train_frame: pd.DataFrame,
    test_frame: pd.DataFrame,
    *,
    target_column: str,
    problem_type: str,
    time_budget_seconds: int,
    seed: int,
) -> SystemOutput:
    try:
        from autogluon.tabular import TabularPredictor
    except ImportError as exc:
        raise RuntimeError(
            "AutoGluon Tabular is optional. Install benchmark requirements with: "
            "python -m pip install -r requirements.txt"
        ) from exc

    class_count = (
        int(train_frame[target_column].nunique(dropna=True))
        if problem_type == "classification" else 0
    )
    ag_problem = (
        "binary" if problem_type == "classification" and class_count == 2
        else "multiclass" if problem_type == "classification"
        else "regression"
    )
    metric = (
        "roc_auc" if ag_problem == "binary"
        else "log_loss" if ag_problem == "multiclass"
        else "root_mean_squared_error"
    )
    started = time.perf_counter()
    # Models are benchmark intermediates, not user artifacts. Keeping them in
    # a temporary directory prevents 30 tasks from permanently filling disk.
    with tempfile.TemporaryDirectory(prefix="visor-autogluon-") as model_dir:
        resource_logger = logging.getLogger("autogluon.common.utils.resource_utils")
        previous_disabled = resource_logger.disabled
        resource_logger.disabled = True  # CPU-only runs intentionally do not install Torch.
        try:
            predictor = TabularPredictor(
                label=target_column,
                problem_type=ag_problem,
                eval_metric=metric,
                path=model_dir,
                verbosity=0,
            ).fit(
                train_data=train_frame,
                time_limit=max(1, int(time_budget_seconds)),
                presets="medium_quality",
                # Use the popular CPU tabular portfolio that is actually installed;
                # do not emit misleading skipped-model warnings for Torch/CatBoost.
                hyperparameters={
                    "GBM": {"seed": int(seed)},
                    "RF": {"random_state": int(seed)},
                    "XT": {"random_state": int(seed)},
                    "KNN": {},
                },
                num_cpus=1,
                num_gpus=0,
                fit_weighted_ensemble=True,
            )
        finally:
            resource_logger.disabled = previous_disabled
        features = test_frame.drop(columns=[target_column])
        predictions = predictor.predict(features)
        selected_model = str(predictor.model_best)
        if problem_type == "classification":
            probabilities = predictor.predict_proba(features)
            metrics = classification_metrics(
                test_frame[target_column],
                predictions,
                probabilities.to_numpy(),
                classes=list(probabilities.columns),
            )
        else:
            metrics = regression_metrics(test_frame[target_column], predictions)
    return SystemOutput(
        metrics=metrics,
        selected_model=selected_model,
        runtime_seconds=time.perf_counter() - started,
        details={
            "time_budget_seconds": int(time_budget_seconds),
            "optimization_metric": metric,
            "preset": "medium_quality",
        },
    )


__all__ = ["SystemOutput", "run_autogluon", "run_flaml"]
