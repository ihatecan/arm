"""
Tests for src.data_profiler and src.task_recommender.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.data_profiler import profile_dataframe
from src.task_recommender import MLTask, recommend


# ── Fixtures ───────────────────────────────────────────────────────────────────


@pytest.fixture()
def binary_df() -> pd.DataFrame:
    """Small dataset with a binary target."""
    rng = np.random.default_rng(0)
    return pd.DataFrame(
        {
            "age": rng.integers(18, 80, 200).astype(float),
            "income": rng.uniform(20_000, 150_000, 200),
            "region": rng.choice(["North", "South", "East"], 200),
            "churned": rng.choice([0, 1], 200),
        }
    )


@pytest.fixture()
def regression_df() -> pd.DataFrame:
    """Dataset with a continuous target."""
    rng = np.random.default_rng(1)
    return pd.DataFrame(
        {
            "sqm": rng.uniform(30, 300, 300),
            "rooms": rng.integers(1, 10, 300).astype(float),
            "city": rng.choice(["Berlin", "Munich", "Hamburg"], 300),
            "price": rng.uniform(100_000, 1_500_000, 300),
        }
    )


@pytest.fixture()
def no_target_df() -> pd.DataFrame:
    """Dataset without a target — clustering scenario."""
    rng = np.random.default_rng(2)
    return pd.DataFrame(
        {
            "x": rng.normal(0, 1, 500),
            "y": rng.normal(0, 1, 500),
            "z": rng.normal(0, 1, 500),
            "category": rng.choice(["A", "B", "C"], 500),
        }
    )


@pytest.fixture()
def missing_df() -> pd.DataFrame:
    """Dataset with heavy missing values."""
    rng = np.random.default_rng(3)
    df = pd.DataFrame(
        {
            "a": rng.normal(0, 1, 100),
            "b": rng.normal(0, 1, 100),
            "label": rng.choice([0, 1], 100),
        }
    )
    # Inject 40% missing into column b
    mask = rng.choice([True, False], 100, p=[0.4, 0.6])
    df.loc[mask, "b"] = np.nan
    return df


# ── Profiler tests ─────────────────────────────────────────────────────────────


class TestProfileDataframe:
    def test_shape(self, binary_df: pd.DataFrame) -> None:
        """Profile must correctly report row and column counts."""
        p = profile_dataframe(binary_df)
        assert p.n_rows == len(binary_df)
        assert p.n_cols == len(binary_df.columns)

    def test_numeric_cols_detected(self, binary_df: pd.DataFrame) -> None:
        """age and income must be detected as numeric."""
        p = profile_dataframe(binary_df)
        assert "age" in p.numeric_cols
        assert "income" in p.numeric_cols

    def test_categorical_col_detected(self, binary_df: pd.DataFrame) -> None:
        """region must be detected as categorical."""
        p = profile_dataframe(binary_df)
        assert "region" in p.categorical_cols

    def test_target_profile_populated(self, binary_df: pd.DataFrame) -> None:
        """target_profile must be set when target_col is specified."""
        p = profile_dataframe(binary_df, target_col="churned")
        assert p.target_profile is not None
        assert p.target_profile.name == "churned"

    def test_high_missing_flagged(self, missing_df: pd.DataFrame) -> None:
        """Columns with > 20% missing must appear in high_missing_cols."""
        p = profile_dataframe(missing_df)
        assert "b" in p.high_missing_cols

    def test_correlation_matrix_shape(self, regression_df: pd.DataFrame) -> None:
        """Correlation matrix must be square and contain only numeric cols."""
        p = profile_dataframe(regression_df)
        assert p.correlation_matrix is not None
        n = len(p.numeric_cols)
        assert p.correlation_matrix.shape == (n, n)

    def test_no_numeric_no_corr(self) -> None:
        """Pure categorical dataset → no correlation matrix."""
        df = pd.DataFrame({"a": ["x", "y"] * 50, "b": ["p", "q"] * 50})
        p = profile_dataframe(df)
        assert p.correlation_matrix is None

    def test_duplicate_count(self) -> None:
        """Duplicate detection must be accurate."""
        df = pd.DataFrame({"a": [1, 2, 1], "b": [3, 4, 3]})
        p = profile_dataframe(df)
        assert p.n_duplicates == 1

    def test_numeric_stats_computed(self, regression_df: pd.DataFrame) -> None:
        """Mean, median, std must be non-None for numeric columns."""
        p = profile_dataframe(regression_df)
        num_profile = next(c for c in p.columns if c.name == "price")
        assert num_profile.mean is not None
        assert num_profile.median is not None
        assert num_profile.std is not None

    def test_top_values_for_categorical(self, binary_df: pd.DataFrame) -> None:
        """Categorical columns must have top_values populated."""
        p = profile_dataframe(binary_df)
        region_profile = next(c for c in p.columns if c.name == "region")
        assert len(region_profile.top_values) > 0


# ── Recommender tests ──────────────────────────────────────────────────────────


class TestRecommender:
    def test_binary_classification_primary(self, binary_df: pd.DataFrame) -> None:
        """Binary target → primary recommendation must be Binary Classification."""
        p = profile_dataframe(binary_df, target_col="churned")
        recs = recommend(p)
        assert recs[0].task == MLTask.BINARY_CLASSIFICATION
        assert recs[0].primary is True

    def test_regression_primary(self, regression_df: pd.DataFrame) -> None:
        """Continuous target → primary recommendation must be Regression."""
        p = profile_dataframe(regression_df, target_col="price")
        recs = recommend(p)
        assert recs[0].task == MLTask.REGRESSION
        assert recs[0].primary is True

    def test_clustering_without_target(self, no_target_df: pd.DataFrame) -> None:
        """No target + numeric cols → Clustering should be primary."""
        p = profile_dataframe(no_target_df)
        recs = recommend(p)
        primary_tasks = [r.task for r in recs if r.primary]
        assert MLTask.CLUSTERING in primary_tasks

    def test_recommendations_not_empty(self, binary_df: pd.DataFrame) -> None:
        """Recommend must always return at least one suggestion."""
        p = profile_dataframe(binary_df, target_col="churned")
        recs = recommend(p)
        assert len(recs) > 0

    def test_confidence_in_range(self, binary_df: pd.DataFrame) -> None:
        """All confidence scores must be in [0, 1]."""
        p = profile_dataframe(binary_df, target_col="churned")
        for rec in recommend(p):
            assert 0.0 <= rec.confidence <= 1.0

    def test_each_rec_has_models(self, binary_df: pd.DataFrame) -> None:
        """Every recommendation must include at least one model suggestion."""
        p = profile_dataframe(binary_df, target_col="churned")
        for rec in recommend(p):
            assert len(rec.models) > 0

    def test_sorted_by_confidence(self, regression_df: pd.DataFrame) -> None:
        """Primary recommendations must appear before secondary ones."""
        p = profile_dataframe(regression_df, target_col="price")
        recs = recommend(p)
        primary_indices = [i for i, r in enumerate(recs) if r.primary]
        secondary_indices = [i for i, r in enumerate(recs) if not r.primary]
        if primary_indices and secondary_indices:
            assert max(primary_indices) < min(secondary_indices)

    def test_high_missing_warning_in_rec(self, missing_df: pd.DataFrame) -> None:
        """Warnings about missing values should surface in recommendations."""
        p = profile_dataframe(missing_df, target_col="label")
        recs = recommend(p)
        all_warnings = [w for r in recs for w in r.warnings]
        # At least one warning must mention missing or impute
        has_missing_warning = any(
            "missing" in w.lower() or "impute" in w.lower() for w in all_warnings
        )
        assert has_missing_warning
