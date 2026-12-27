"""Traditional machine learning baselines (TF-IDF + classical classifiers).

Uses lazy attribute loading to prevent ``runpy`` RuntimeWarning when running
submodules directly via ``python -m src.models.traditional.<module>``.
"""

from __future__ import annotations

import importlib
from typing import Any

_EXPORTS: dict[str, tuple[str, str]] = {
    "DEFAULT_ARTIFACT_PATH": ("logistic_regression", "DEFAULT_ARTIFACT_PATH"),
    "DEFAULT_METADATA_PATH": ("logistic_regression", "DEFAULT_METADATA_PATH"),
    "DEFAULT_FIGURES_DIR": ("logistic_regression", "DEFAULT_FIGURES_DIR"),
    "build_tfidf_vectorizer": ("logistic_regression", "build_tfidf_vectorizer"),
    "build_logistic_regression": ("logistic_regression", "build_logistic_regression"),
    "train_logistic_regression_pipeline": ("logistic_regression", "train_logistic_regression_pipeline"),
    "save_artifact": ("logistic_regression", "save_artifact"),
    "load_artifact": ("logistic_regression", "load_artifact"),
    "predict_texts": ("logistic_regression", "predict_texts"),
    "run_logistic_regression_experiment": ("logistic_regression", "run_logistic_regression_experiment"),
    "build_naive_bayes": ("naive_bayes", "build_naive_bayes"),
    "train_naive_bayes_pipeline": ("naive_bayes", "train_naive_bayes_pipeline"),
    "run_naive_bayes_experiment": ("naive_bayes", "run_naive_bayes_experiment"),
    "build_linear_svm": ("linear_svm", "build_linear_svm"),
    "train_linear_svm_pipeline": ("linear_svm", "train_linear_svm_pipeline"),
    "predict_svm_texts": ("linear_svm", "predict_svm_texts"),
    "run_linear_svm_experiment": ("linear_svm", "run_linear_svm_experiment"),
    "list_supported_models": ("predictor", "list_supported_models"),
    "predict_sentiment": ("predictor", "predict_sentiment"),
}

__all__ = list(_EXPORTS.keys())


def __getattr__(name: str) -> Any:
    if name in _EXPORTS:
        module_name, attr_name = _EXPORTS[name]
        module = importlib.import_module(f"{__name__}.{module_name}")
        return getattr(module, attr_name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
