"""
Tests for src.trainer.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.trainer import (
    TrainingResult,
    get_trainable_models,
    is_task_trainable,
    train_model,
)


# ── Fixtures ───────────────────────────────────────────────────────────────────


@pytest.fixture()
def binary_df() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    return pd.DataFrame(
        {
            "age": rng.integers(18, 80, 300).astype(float),
            "income": rng.uniform(20_000, 120_000, 300),
            "region": rng.choice(["North", "South", "East"], 300),
            "churned": rng.choice([0, 1], 300),
        }
    )


@pytest.fixture()
def regression_df() -> pd.DataFrame:
    rng = np.random.default_rng(1)
    return pd.DataFrame(
        {
            "sqm": rng.uniform(30, 250, 300),
            "rooms": rng.integers(1, 8, 300).astype(float),
            "city": rng.choice(["Berlin", "Munich"], 300),
            "price": rng.uniform(80_000, 900_000, 300),
        }
    )


@pytest.fixture()
def clustering_df() -> pd.DataFrame:
    rng = np.random.default_rng(2)
    return pd.DataFrame(
        {
            "x": rng.normal(0, 1, 400),
            "y": rng.normal(0, 1, 400),
            "z": rng.normal(0, 1, 400),
        }
    )


@pytest.fixture()
def multiclass_df() -> pd.DataFrame:
    rng = np.random.default_rng(3)
    return pd.DataFrame(
        {
            "feat_a": rng.normal(0, 1, 300),
            "feat_b": rng.normal(0, 1, 300),
            "label": rng.choice(["A", "B", "C"], 300),
        }
    )


# ── Helper registry tests ──────────────────────────────────────────────────────


class TestRegistry:
    def test_trainable_tasks_exist(self) -> None:
        assert is_task_trainable("Binary Classification")
        assert is_task_trainable("Regression")
        assert is_task_trainable("Clustering")

    def test_unsupported_task_not_trainable(self) -> None:
        assert not is_task_trainable("Time Series Forecasting")
        assert not is_task_trainable("NLP / Text Classification")

    def test_get_trainable_models_nonempty(self) -> None:
        assert len(get_trainable_models("Binary Classification")) > 0
        assert len(get_trainable_models("Regression")) > 0

    def test_get_trainable_models_unknown_task(self) -> None:
        assert get_trainable_models("FakeTask") == []


# ── Binary classification ──────────────────────────────────────────────────────


class TestBinaryClassification:
    def test_logistic_regression_returns_result(self, binary_df: pd.DataFrame) -> None:
        result = train_model(
            df=binary_df,
            task_name="Binary Classification",
            model_name="Logistic Regression",
            target_col="churned",
            numeric_cols=["age", "income"],
            categorical_cols=["region"],
        )
        assert isinstance(result, TrainingResult)

    def test_metrics_present(self, binary_df: pd.DataFrame) -> None:
        result = train_model(
            df=binary_df,
            task_name="Binary Classification",
            model_name="Logistic Regression",
            target_col="churned",
            numeric_cols=["age", "income"],
            categorical_cols=["region"],
        )
        for key in ("Accuracy", "F1 Score", "Precision", "Recall", "ROC-AUC"):
            assert key in result.metrics, f"Missing metric: {key}"

    def test_metrics_in_valid_range(self, binary_df: pd.DataFrame) -> None:
        result = train_model(
            df=binary_df,
            task_name="Binary Classification",
            model_name="Random Forest Classifier",
            target_col="churned",
            numeric_cols=["age", "income"],
            categorical_cols=["region"],
        )
        for key in ("Accuracy", "F1 Score", "ROC-AUC"):
            assert 0.0 <= result.metrics[key] <= 1.0, f"{key} out of range"

    def test_confusion_matrix_shape(self, binary_df: pd.DataFrame) -> None:
        result = train_model(
            df=binary_df,
            task_name="Binary Classification",
            model_name="XGBoost Classifier",
            target_col="churned",
            numeric_cols=["age", "income"],
            categorical_cols=["region"],
        )
        assert result.confusion_matrix is not None
        assert result.confusion_matrix.shape == (2, 2)

    def test_feature_importances_populated(self, binary_df: pd.DataFrame) -> None:
        result = train_model(
            df=binary_df,
            task_name="Binary Classification",
            model_name="Random Forest Classifier",
            target_col="churned",
            numeric_cols=["age", "income"],
            categorical_cols=["region"],
        )
        assert result.feature_importances is not None
        assert "feature" in result.feature_importances.columns
        assert "importance" in result.feature_importances.columns

    def test_train_test_split_sizes(self, binary_df: pd.DataFrame) -> None:
        result = train_model(
            df=binary_df,
            task_name="Binary Classification",
            model_name="Logistic Regression",
            target_col="churned",
            numeric_cols=["age", "income"],
            categorical_cols=["region"],
            test_size=0.25,
        )
        total = result.n_train + result.n_test
        assert total == len(binary_df)
        assert abs(result.n_test / total - 0.25) < 0.05


# ── Regression ─────────────────────────────────────────────────────────────────


class TestRegression:
    def test_regression_result_returned(self, regression_df: pd.DataFrame) -> None:
        result = train_model(
            df=regression_df,
            task_name="Regression",
            model_name="Linear Regression / Ridge",
            target_col="price",
            numeric_cols=["sqm", "rooms"],
            categorical_cols=["city"],
        )
        assert isinstance(result, TrainingResult)
        assert result.task == "Regression"

    def test_regression_metrics_keys(self, regression_df: pd.DataFrame) -> None:
        result = train_model(
            df=regression_df,
            task_name="Regression",
            model_name="Random Forest Regressor",
            target_col="price",
            numeric_cols=["sqm", "rooms"],
            categorical_cols=["city"],
        )
        for key in ("RMSE", "MAE", "R²"):
            assert key in result.metrics

    def test_rmse_positive(self, regression_df: pd.DataFrame) -> None:
        result = train_model(
            df=regression_df,
            task_name="Regression",
            model_name="Linear Regression / Ridge",
            target_col="price",
            numeric_cols=["sqm", "rooms"],
            categorical_cols=["city"],
        )
        assert result.metrics["RMSE"] > 0

    def test_residuals_arrays_populated(self, regression_df: pd.DataFrame) -> None:
        result = train_model(
            df=regression_df,
            task_name="Regression",
            model_name="XGBoost Regressor",
            target_col="price",
            numeric_cols=["sqm", "rooms"],
            categorical_cols=["city"],
        )
        assert result.y_test_reg is not None
        assert result.y_pred_reg is not None
        assert len(result.y_test_reg) == len(result.y_pred_reg)


# ── Clustering ─────────────────────────────────────────────────────────────────


class TestClustering:
    def test_clustering_returns_labels(self, clustering_df: pd.DataFrame) -> None:
        result = train_model(
            df=clustering_df,
            task_name="Clustering",
            model_name="K-Means (k=3)",
            target_col=None,
            numeric_cols=["x", "y", "z"],
            categorical_cols=[],
        )
        assert result.cluster_labels is not None
        assert len(result.cluster_labels) == len(clustering_df)

    def test_clustering_n_clusters_correct(self, clustering_df: pd.DataFrame) -> None:
        result = train_model(
            df=clustering_df,
            task_name="Clustering",
            model_name="K-Means (k=3)",
            target_col=None,
            numeric_cols=["x", "y", "z"],
            categorical_cols=[],
        )
        assert result.metrics["n Clusters"] == 3.0

    def test_silhouette_in_range(self, clustering_df: pd.DataFrame) -> None:
        result = train_model(
            df=clustering_df,
            task_name="Clustering",
            model_name="K-Means (k=4)",
            target_col=None,
            numeric_cols=["x", "y", "z"],
            categorical_cols=[],
        )
        sil = result.metrics["Silhouette Score"]
        assert -1.0 <= sil <= 1.0


# ── Multiclass classification ──────────────────────────────────────────────────


class TestMulticlassClassification:
    def test_multiclass_result(self, multiclass_df: pd.DataFrame) -> None:
        result = train_model(
            df=multiclass_df,
            task_name="Multiclass Classification",
            model_name="Random Forest Classifier",
            target_col="label",
            numeric_cols=["feat_a", "feat_b"],
            categorical_cols=[],
        )
        assert result.confusion_matrix is not None
        assert result.confusion_matrix.shape == (3, 3)


# ── Error handling ─────────────────────────────────────────────────────────────


class TestErrorHandling:
    def test_unsupported_task_raises(self, binary_df: pd.DataFrame) -> None:
        with pytest.raises(ValueError, match="not trainable"):
            train_model(
                df=binary_df,
                task_name="Time Series Forecasting",
                model_name="Prophet",
                target_col="churned",
                numeric_cols=["age"],
                categorical_cols=[],
            )

    def test_missing_target_raises_for_supervised(
        self, binary_df: pd.DataFrame
    ) -> None:
        with pytest.raises(ValueError, match="target_col"):
            train_model(
                df=binary_df,
                task_name="Binary Classification",
                model_name="Logistic Regression",
                target_col=None,
                numeric_cols=["age", "income"],
                categorical_cols=[],
            )
