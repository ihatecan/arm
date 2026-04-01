"""
Data profiler module.

Analyses an arbitrary pandas DataFrame and returns structured metadata
used downstream by the task recommender and visualisation layer.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import pandas as pd
from scipy import stats


# ── Data classes ──────────────────────────────────────────────────────────────


@dataclass
class ColumnProfile:
    """Profile for a single column."""

    name: str
    dtype: str
    inferred_type: str  # 'numeric', 'categorical', 'datetime', 'text', 'boolean'
    n_missing: int
    pct_missing: float
    n_unique: int
    pct_unique: float
    sample_values: list[Any]

    # Numeric only
    mean: float | None = None
    std: float | None = None
    min: float | None = None
    q25: float | None = None
    median: float | None = None
    q75: float | None = None
    max: float | None = None
    skewness: float | None = None
    kurtosis: float | None = None
    n_zeros: int | None = None
    n_negative: int | None = None

    # Categorical only
    top_values: dict[str, int] = field(default_factory=dict)


@dataclass
class DatasetProfile:
    """Full dataset profile returned by :func:`profile_dataframe`."""

    n_rows: int
    n_cols: int
    n_duplicates: int
    pct_duplicates: float
    memory_mb: float
    columns: list[ColumnProfile]
    numeric_cols: list[str]
    categorical_cols: list[str]
    datetime_cols: list[str]
    boolean_cols: list[str]
    text_cols: list[str]
    high_cardinality_cols: list[str]  # categorical with pct_unique > 0.5
    high_missing_cols: list[str]  # > 20 % missing
    correlation_matrix: pd.DataFrame | None = None
    target_col: str | None = None
    target_profile: ColumnProfile | None = None


# ── Helpers ───────────────────────────────────────────────────────────────────


_CARDINALITY_THRESHOLD = 0.50  # pct unique above which a col is "high cardinality"
_MISSING_THRESHOLD = 0.20  # pct missing above which a col is flagged


def _infer_type(series: pd.Series) -> str:
    """Heuristically infer a semantic type for *series*."""
    if pd.api.types.is_bool_dtype(series):
        return "boolean"
    if pd.api.types.is_datetime64_any_dtype(series):
        return "datetime"
    if pd.api.types.is_numeric_dtype(series):
        return "numeric"
    # Try datetime parse on object columns
    if series.dtype == object:
        sample = series.dropna().head(100)
        try:
            pd.to_datetime(sample)
            return "datetime"
        except Exception:
            pass
        # Text: long average string length
        avg_len = sample.astype(str).str.len().mean()
        if avg_len > 50:
            return "text"
        n_unique = series.nunique()
        if n_unique == 2:
            return "boolean"
        return "categorical"
    return "categorical"


def _profile_column(series: pd.Series, n_rows: int) -> ColumnProfile:
    """Build a :class:`ColumnProfile` for *series*."""
    n_missing = int(series.isna().sum())
    n_unique = int(series.nunique(dropna=True))
    pct_unique = n_unique / max(n_rows, 1)
    inferred = _infer_type(series)
    sample = series.dropna().head(5).tolist()

    profile = ColumnProfile(
        name=series.name,
        dtype=str(series.dtype),
        inferred_type=inferred,
        n_missing=n_missing,
        pct_missing=n_missing / max(n_rows, 1),
        n_unique=n_unique,
        pct_unique=pct_unique,
        sample_values=sample,
    )

    if inferred == "numeric":
        clean = series.dropna()
        profile.mean = float(clean.mean())
        profile.std = float(clean.std())
        profile.min = float(clean.min())
        profile.q25 = float(clean.quantile(0.25))
        profile.median = float(clean.median())
        profile.q75 = float(clean.quantile(0.75))
        profile.max = float(clean.max())
        profile.skewness = float(stats.skew(clean))
        profile.kurtosis = float(stats.kurtosis(clean))
        profile.n_zeros = int((clean == 0).sum())
        profile.n_negative = int((clean < 0).sum())

    elif inferred in ("categorical", "boolean"):
        counts = series.value_counts(dropna=True).head(10)
        profile.top_values = counts.to_dict()

    return profile


# ── Public API ────────────────────────────────────────────────────────────────


def profile_dataframe(
    df: pd.DataFrame,
    target_col: str | None = None,
) -> DatasetProfile:
    """Profile *df* and return a :class:`DatasetProfile`.

    Args:
        df: Any pandas DataFrame.
        target_col: Optional name of the target / label column.

    Returns:
        Fully populated :class:`DatasetProfile`.
    """
    n_rows, n_cols = df.shape
    n_duplicates = int(df.duplicated().sum())

    columns: list[ColumnProfile] = [
        _profile_column(df[col], n_rows) for col in df.columns
    ]

    # Group columns by inferred type
    numeric_cols = [c.name for c in columns if c.inferred_type == "numeric"]
    categorical_cols = [c.name for c in columns if c.inferred_type == "categorical"]
    datetime_cols = [c.name for c in columns if c.inferred_type == "datetime"]
    boolean_cols = [c.name for c in columns if c.inferred_type == "boolean"]
    text_cols = [c.name for c in columns if c.inferred_type == "text"]

    high_cardinality = [
        c.name
        for c in columns
        if c.inferred_type == "categorical" and c.pct_unique > _CARDINALITY_THRESHOLD
    ]
    high_missing = [c.name for c in columns if c.pct_missing > _MISSING_THRESHOLD]

    # Correlation matrix (numeric only)
    corr_matrix: pd.DataFrame | None = None
    if len(numeric_cols) >= 2:
        corr_matrix = df[numeric_cols].corr(method="pearson")

    # Target profile
    target_profile: ColumnProfile | None = None
    if target_col and target_col in df.columns:
        target_profile = _profile_column(df[target_col], n_rows)

    return DatasetProfile(
        n_rows=n_rows,
        n_cols=n_cols,
        n_duplicates=n_duplicates,
        pct_duplicates=n_duplicates / max(n_rows, 1),
        memory_mb=df.memory_usage(deep=True).sum() / 1_048_576,
        columns=columns,
        numeric_cols=numeric_cols,
        categorical_cols=categorical_cols,
        datetime_cols=datetime_cols,
        boolean_cols=boolean_cols,
        text_cols=text_cols,
        high_cardinality_cols=high_cardinality,
        high_missing_cols=high_missing,
        correlation_matrix=corr_matrix,
        target_col=target_col,
        target_profile=target_profile,
    )
