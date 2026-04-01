"""
Plotly visualisation helpers.

All functions return a ``plotly.graph_objects.Figure`` ready to be passed
to ``st.plotly_chart``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from src.data_profiler import ColumnProfile, DatasetProfile

# ── Colour palette ─────────────────────────────────────────────────────────────
_PRIMARY = "#6366F1"  # indigo-500
_SECONDARY = "#EC4899"  # pink-500
_SUCCESS = "#10B981"  # emerald-500
_WARNING = "#F59E0B"  # amber-500
_DANGER = "#EF4444"  # red-500
_NEUTRAL = "#64748B"  # slate-500
_BG = "#0F172A"  # slate-900
_CARD = "#1E293B"  # slate-800
_TEXT = "#F1F5F9"  # slate-100

_TEMPLATE = "plotly_dark"


def _base_layout(**kwargs) -> dict:
    """Return a common layout dict to apply to all figures."""
    return dict(
        template=_TEMPLATE,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, sans-serif", color=_TEXT),
        margin=dict(l=20, r=20, t=40, b=20),
        **kwargs,
    )


# ── Overview charts ────────────────────────────────────────────────────────────


def data_types_pie(profile: DatasetProfile) -> go.Figure:
    """Donut chart of column type distribution."""
    labels = ["Numeric", "Categorical", "Boolean", "Datetime", "Text"]
    values = [
        len(profile.numeric_cols),
        len(profile.categorical_cols),
        len(profile.boolean_cols),
        len(profile.datetime_cols),
        len(profile.text_cols),
    ]
    colours = [_PRIMARY, _SECONDARY, _SUCCESS, _WARNING, _NEUTRAL]
    # Remove zero slices
    data = [(lbl, v, c) for lbl, v, c in zip(labels, values, colours) if v > 0]
    labels, values, colours = zip(*data) if data else ([], [], [])

    fig = go.Figure(
        go.Pie(
            labels=labels,
            values=values,
            hole=0.55,
            marker=dict(colors=list(colours), line=dict(color=_BG, width=2)),
            textinfo="label+percent",
            hovertemplate="%{label}: %{value} columns<extra></extra>",
        )
    )
    fig.update_layout(**_base_layout(title="Column Types"))
    return fig


def missing_values_bar(profile: DatasetProfile) -> go.Figure | None:
    """Horizontal bar chart of missing value percentages (only cols > 0)."""
    data = [(c.name, c.pct_missing * 100) for c in profile.columns if c.n_missing > 0]
    if not data:
        return None
    names, pcts = zip(*sorted(data, key=lambda x: x[1], reverse=True))
    colours = [_DANGER if p > 20 else _WARNING if p > 5 else _SUCCESS for p in pcts]

    fig = go.Figure(
        go.Bar(
            x=list(pcts),
            y=list(names),
            orientation="h",
            marker_color=colours,
            hovertemplate="%{y}: %{x:.1f}%<extra></extra>",
        )
    )
    fig.update_layout(
        **_base_layout(title="Missing Values (%)"),
        xaxis_title="% Missing",
        yaxis=dict(autorange="reversed"),
    )
    return fig


def correlation_heatmap(profile: DatasetProfile) -> go.Figure | None:
    """Annotated Pearson correlation heatmap for numeric columns."""
    if profile.correlation_matrix is None or profile.correlation_matrix.empty:
        return None
    corr = profile.correlation_matrix

    fig = go.Figure(
        go.Heatmap(
            z=corr.values,
            x=corr.columns.tolist(),
            y=corr.index.tolist(),
            colorscale="RdBu",
            zmid=0,
            text=corr.round(2).values,
            texttemplate="%{text}",
            hovertemplate="x=%{x}<br>y=%{y}<br>r=%{z:.3f}<extra></extra>",
            colorbar=dict(title="Pearson r"),
        )
    )
    fig.update_layout(**_base_layout(title="Pearson Correlation Matrix"))
    return fig


# ── Single column charts ───────────────────────────────────────────────────────


def numeric_distribution(col: ColumnProfile) -> go.Figure:
    """Histogram + box for a numeric column (using stored stats, no raw data)."""
    stats_text = (
        f"mean={col.mean:.2f}  |  median={col.median:.2f}  |  "
        f"std={col.std:.2f}  |  skew={col.skewness:.2f}"
        if col.mean is not None
        else ""
    )
    fig = go.Figure()
    # Use a box plot from summary stats
    fig.add_trace(
        go.Box(
            q1=[col.q25],
            median=[col.median],
            q3=[col.q75],
            lowerfence=[col.min],
            upperfence=[col.max],
            mean=[col.mean],
            name=col.name,
            marker_color=_PRIMARY,
            boxmean="sd",
        )
        if col.q25 is not None
        else go.Scatter(x=[], y=[])
    )
    fig.update_layout(
        **_base_layout(title=f"{col.name}  <sup>{stats_text}</sup>"),
        showlegend=False,
    )
    return fig


def numeric_distribution_from_series(series: pd.Series) -> go.Figure:
    """Full histogram + KDE for a numeric column from raw series."""
    fig = make_subplots(rows=1, cols=2, subplot_titles=["Distribution", "Box Plot"])

    fig.add_trace(
        go.Histogram(
            x=series.dropna(),
            nbinsx=40,
            marker_color=_PRIMARY,
            opacity=0.8,
            name="Histogram",
            hovertemplate="value=%{x}<br>count=%{y}<extra></extra>",
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Box(
            y=series.dropna(),
            marker_color=_SECONDARY,
            name="Box",
            hovertemplate="value=%{y}<extra></extra>",
        ),
        row=1,
        col=2,
    )
    fig.update_layout(
        **_base_layout(title=f"Distribution: {series.name}", showlegend=False)
    )
    return fig


def categorical_bar(col: ColumnProfile, max_cats: int = 15) -> go.Figure:
    """Horizontal bar chart of top category frequencies."""
    items = list(col.top_values.items())[:max_cats]
    if not items:
        return go.Figure()
    cats, counts = zip(*items)

    fig = go.Figure(
        go.Bar(
            y=list(cats),
            x=list(counts),
            orientation="h",
            marker_color=_PRIMARY,
            hovertemplate="%{y}: %{x:,}<extra></extra>",
        )
    )
    fig.update_layout(
        **_base_layout(title=f"Top Values: {col.name}"),
        xaxis_title="Count",
        yaxis=dict(autorange="reversed"),
    )
    return fig


def target_distribution(df: pd.DataFrame, target_col: str) -> go.Figure:
    """Bar chart of target column value counts."""
    counts = df[target_col].value_counts().reset_index()
    counts.columns = ["value", "count"]
    colours = [_PRIMARY, _SECONDARY, _SUCCESS, _WARNING, _DANGER, _NEUTRAL]

    fig = px.bar(
        counts,
        x="value",
        y="count",
        color="value",
        color_discrete_sequence=colours,
        labels={"value": target_col, "count": "Count"},
        title=f"Target Distribution: {target_col}",
        template=_TEMPLATE,
    )
    fig.update_layout(**_base_layout())
    return fig


def scatter_matrix(
    df: pd.DataFrame, numeric_cols: list[str], target_col: str | None = None
) -> go.Figure:
    """Plotly scatter matrix (SPLOM) for numeric columns."""
    cols = numeric_cols[:6]  # cap at 6 for readability
    kwargs: dict = dict(
        dimensions=cols,
        template=_TEMPLATE,
        title="Scatter Matrix (first 6 numeric features)",
    )
    if target_col and target_col in df.columns:
        kwargs["color"] = df[target_col].astype(str)
    fig = px.scatter_matrix(df, **kwargs)
    fig.update_traces(diagonal_visible=False, marker=dict(size=3, opacity=0.5))
    fig.update_layout(**_base_layout())
    return fig


def confidence_gauge(confidence: float, task_name: str) -> go.Figure:
    """Semi-circular gauge showing recommendation confidence."""
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=confidence * 100,
            number=dict(suffix="%", font=dict(color=_TEXT, size=28)),
            title=dict(text=task_name, font=dict(color=_TEXT, size=13)),
            gauge=dict(
                axis=dict(range=[0, 100], tickcolor=_TEXT),
                bar=dict(color=_PRIMARY),
                bgcolor="rgba(0,0,0,0)",
                bordercolor=_CARD,
                steps=[
                    dict(range=[0, 40], color="#1E293B"),
                    dict(range=[40, 70], color="#2D3748"),
                    dict(range=[70, 100], color="#374151"),
                ],
                threshold=dict(
                    line=dict(color=_SUCCESS, width=4),
                    thickness=0.8,
                    value=confidence * 100,
                ),
            ),
        )
    )
    fig.update_layout(**_base_layout(height=220))
    return fig


# ── Training result charts ─────────────────────────────────────────────────────


def confusion_matrix_heatmap(
    cm: "np.ndarray",
    class_labels: list,
) -> go.Figure:
    """Annotated confusion matrix heatmap.

    Args:
        cm: Square numpy array from :func:`sklearn.metrics.confusion_matrix`.
        class_labels: Human-readable class names.

    Returns:
        Plotly Figure.
    """
    # Normalise for colour scale, keep raw counts for annotations
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)
    labels_str = [str(c) for c in class_labels]

    fig = go.Figure(
        go.Heatmap(
            z=cm_norm,
            x=labels_str,
            y=labels_str,
            colorscale=[[0, _CARD], [0.5, _PRIMARY], [1.0, "#A5B4FC"]],
            text=cm,
            texttemplate="%{text}",
            hovertemplate="True: %{y}<br>Predicted: %{x}<br>Count: %{text}<extra></extra>",
            showscale=True,
        )
    )
    fig.update_layout(
        **_base_layout(title="Confusion Matrix"),
        xaxis_title="Predicted",
        yaxis_title="Actual",
        yaxis=dict(autorange="reversed"),
    )
    return fig


def feature_importance_chart(fi_df: pd.DataFrame, top_n: int = 20) -> go.Figure:
    """Horizontal bar chart of feature importances.

    Args:
        fi_df: DataFrame with columns ``["feature", "importance"]``,
               sorted descending.
        top_n: Show at most this many features.

    Returns:
        Plotly Figure.
    """
    data = fi_df.head(top_n).iloc[::-1]  # reverse so top feature is at top
    max_imp = data["importance"].max()
    colours = [
        (
            _PRIMARY
            if v >= max_imp * 0.5
            else _SECONDARY if v >= max_imp * 0.2 else _NEUTRAL
        )
        for v in data["importance"]
    ]

    fig = go.Figure(
        go.Bar(
            x=data["importance"],
            y=data["feature"],
            orientation="h",
            marker_color=colours,
            hovertemplate="%{y}: %{x:.4f}<extra></extra>",
        )
    )
    fig.update_layout(
        **_base_layout(title=f"Feature Importances (top {min(top_n, len(fi_df))})"),
        xaxis_title="Importance",
    )
    return fig


def residuals_scatter(
    y_test: "np.ndarray",
    y_pred: "np.ndarray",
    target_name: str = "target",
) -> go.Figure:
    """Actual vs. Predicted scatter plot with residuals colour-coded.

    Args:
        y_test: True target values.
        y_pred: Model predictions.
        target_name: Name of the target variable for axis labels.

    Returns:
        Plotly Figure.
    """
    residuals = y_test - y_pred
    abs_resid = np.abs(residuals)
    max_resid = abs_resid.max()

    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=["Actual vs. Predicted", "Residuals Distribution"],
    )

    # Scatter: actual vs predicted
    fig.add_trace(
        go.Scatter(
            x=y_test,
            y=y_pred,
            mode="markers",
            marker=dict(
                color=abs_resid,
                colorscale="Viridis",
                size=5,
                opacity=0.7,
                colorbar=dict(title="|residual|", x=0.45),
                cmax=max_resid,
                cmin=0,
            ),
            hovertemplate="Actual: %{x:.2f}<br>Predicted: %{y:.2f}<extra></extra>",
            name="Predictions",
        ),
        row=1,
        col=1,
    )
    # Perfect prediction line
    mn, mx = float(y_test.min()), float(y_test.max())
    fig.add_trace(
        go.Scatter(
            x=[mn, mx],
            y=[mn, mx],
            mode="lines",
            line=dict(color=_SUCCESS, dash="dash", width=1.5),
            name="Perfect fit",
        ),
        row=1,
        col=1,
    )

    # Residuals histogram
    fig.add_trace(
        go.Histogram(
            x=residuals,
            nbinsx=40,
            marker_color=_PRIMARY,
            opacity=0.8,
            name="Residuals",
            hovertemplate="residual=%{x:.2f}<br>count=%{y}<extra></extra>",
        ),
        row=1,
        col=2,
    )
    fig.add_vline(x=0, line_dash="dash", line_color=_SUCCESS, row=1, col=2)

    fig.update_layout(
        **_base_layout(
            title=f"Regression Diagnostics — {target_name}", showlegend=False
        )
    )
    fig.update_xaxes(title_text=f"Actual {target_name}", row=1, col=1)
    fig.update_yaxes(title_text=f"Predicted {target_name}", row=1, col=1)
    fig.update_xaxes(title_text="Residual", row=1, col=2)
    return fig


def cluster_scatter_2d(
    X_2d: "np.ndarray",
    labels: "np.ndarray",
    component_names: tuple[str, str] = ("Component 1", "Component 2"),
) -> go.Figure:
    """2-D scatter of cluster assignments (after PCA/UMAP reduction).

    Args:
        X_2d: Array of shape (n_samples, 2).
        labels: Integer cluster label per sample.
        component_names: Axis labels for the two components.

    Returns:
        Plotly Figure.
    """
    unique_labels = np.unique(labels)
    palette = [
        _PRIMARY,
        _SECONDARY,
        _SUCCESS,
        _WARNING,
        _DANGER,
        _NEUTRAL,
        "#A78BFA",
        "#34D399",
        "#FB923C",
        "#38BDF8",
    ]

    fig = go.Figure()
    for i, lbl in enumerate(unique_labels):
        mask = labels == lbl
        fig.add_trace(
            go.Scatter(
                x=X_2d[mask, 0],
                y=X_2d[mask, 1],
                mode="markers",
                name=f"Cluster {lbl}",
                marker=dict(
                    color=palette[i % len(palette)],
                    size=5,
                    opacity=0.75,
                ),
                hovertemplate=f"Cluster {lbl}<br>x=%{{x:.2f}}<br>y=%{{y:.2f}}<extra></extra>",
            )
        )

    fig.update_layout(
        **_base_layout(title="Cluster Visualisation (PCA 2D)"),
        xaxis_title=component_names[0],
        yaxis_title=component_names[1],
    )
    return fig
