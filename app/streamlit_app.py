"""
analyze-recommended-modelling — Streamlit App

Upload any CSV and get instant ML task recommendations backed by
automated data profiling, visualisations, and model suggestions.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

# Allow imports from project root when running via `streamlit run app/streamlit_app.py`
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data_profiler import profile_dataframe
from src.task_recommender import MLTask, recommend
from src.trainer import (
    TrainingResult,
    get_trainable_models,
    is_task_trainable,
    train_model,
)
from src.visualizations import (
    categorical_bar,
    cluster_scatter_2d,
    confidence_gauge,
    confusion_matrix_heatmap,
    correlation_heatmap,
    data_types_pie,
    feature_importance_chart,
    missing_values_bar,
    numeric_distribution_from_series,
    residuals_scatter,
    scatter_matrix,
    target_distribution,
)

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="ML Task Recommender",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ─────────────────────────────────────────────────────────────────
st.markdown(
    """
    <style>
    /* ── Global ── */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
    .main { background-color: #0F172A; }

    /* ── Metric tiles ── */
    div[data-testid="metric-container"] {
        background: #1E293B;
        border: 1px solid #334155;
        border-radius: 12px;
        padding: 16px 20px;
    }
    div[data-testid="metric-container"] label { color: #94A3B8 !important; font-size: 0.78rem; }
    div[data-testid="metric-container"] div[data-testid="metric-value"] {
        color: #F1F5F9 !important; font-size: 1.6rem; font-weight: 700;
    }

    /* ── Recommendation cards ── */
    .rec-card {
        background: #1E293B;
        border-radius: 16px;
        padding: 24px;
        margin-bottom: 16px;
        border-left: 4px solid #6366F1;
    }
    .rec-card-secondary { border-left-color: #64748B; }
    .rec-card h3 { color: #F1F5F9; margin: 0 0 8px 0; font-size: 1.1rem; }
    .rec-badge {
        display: inline-block;
        background: #6366F1;
        color: white;
        border-radius: 20px;
        padding: 2px 12px;
        font-size: 0.72rem;
        font-weight: 600;
        letter-spacing: 0.05em;
        margin-bottom: 12px;
    }
    .rec-badge-secondary { background: #475569; }
    .reason-item { color: #94A3B8; font-size: 0.85rem; margin: 4px 0; }
    .warning-item { color: #F59E0B; font-size: 0.82rem; margin: 4px 0; }

    /* ── Model pill ── */
    .model-pill {
        display: inline-block;
        background: #0F172A;
        border: 1px solid #334155;
        border-radius: 8px;
        padding: 6px 12px;
        font-size: 0.78rem;
        color: #CBD5E1;
        margin: 4px 4px 4px 0;
    }
    .complexity-low { border-color: #10B981; color: #6EE7B7; }
    .complexity-medium { border-color: #F59E0B; color: #FCD34D; }
    .complexity-high { border-color: #EF4444; color: #FCA5A5; }

    /* ── Section headers ── */
    .section-header {
        font-size: 1.2rem; font-weight: 700; color: #F1F5F9;
        border-bottom: 2px solid #334155;
        padding-bottom: 8px; margin: 32px 0 16px 0;
    }

    /* ── Upload area ── */
    [data-testid="stFileUploader"] {
        background: #1E293B;
        border: 2px dashed #334155;
        border-radius: 16px;
        padding: 8px;
    }

    /* ── Tabs ── */
    button[data-baseweb="tab"] { color: #94A3B8 !important; }
    button[data-baseweb="tab"][aria-selected="true"] { color: #6366F1 !important; border-bottom-color: #6366F1 !important; }

    /* ── Scrollbar ── */
    ::-webkit-scrollbar { width: 6px; }
    ::-webkit-scrollbar-track { background: #0F172A; }
    ::-webkit-scrollbar-thumb { background: #334155; border-radius: 3px; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ── Task colours & icons ───────────────────────────────────────────────────────
TASK_META: dict[MLTask, dict] = {
    MLTask.BINARY_CLASSIFICATION: {"icon": "🎯", "colour": "#6366F1"},
    MLTask.MULTICLASS_CLASSIFICATION: {"icon": "🏷️", "colour": "#8B5CF6"},
    MLTask.REGRESSION: {"icon": "📈", "colour": "#10B981"},
    MLTask.CLUSTERING: {"icon": "🔵", "colour": "#06B6D4"},
    MLTask.ANOMALY_DETECTION: {"icon": "⚠️", "colour": "#F59E0B"},
    MLTask.TIME_SERIES_FORECASTING: {"icon": "⏱️", "colour": "#EC4899"},
    MLTask.NLP_TEXT_CLASSIFICATION: {"icon": "💬", "colour": "#F97316"},
    MLTask.DIMENSIONALITY_REDUCTION: {"icon": "📐", "colour": "#64748B"},
}

COMPLEXITY_CLASS = {
    "Low": "complexity-low",
    "Medium": "complexity-medium",
    "High": "complexity-high",
}


# ── Sidebar ────────────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown("## 🔬 ML Task Recommender")
    st.markdown(
        "<p style='color:#94A3B8;font-size:0.85rem'>"
        "Upload any CSV dataset. The tool profiles your data and recommends "
        "the most suitable machine learning approaches — with reasoning and "
        "concrete model suggestions."
        "</p>",
        unsafe_allow_html=True,
    )
    st.divider()

    uploaded_file = st.file_uploader(
        "Upload CSV",
        type=["csv"],
        help="Any tabular CSV file. Max ~200 MB.",
    )

    if uploaded_file:
        st.success(f"✓ {uploaded_file.name}")

    st.divider()
    st.markdown(
        "<p style='color:#475569;font-size:0.75rem'>"
        "Built with Streamlit · pandas · plotly<br>"
        "github.com/your-handle/analyze-recommended-modelling"
        "</p>",
        unsafe_allow_html=True,
    )


# ── Main content ───────────────────────────────────────────────────────────────

st.markdown(
    "<h1 style='color:#F1F5F9;font-size:2rem;font-weight:800;margin-bottom:0'>🔬 ML Task Recommender</h1>"
    "<p style='color:#94A3B8;font-size:1rem;margin-top:4px'>"
    "Upload a dataset → get automated profiling + ML task recommendations</p>",
    unsafe_allow_html=True,
)

if not uploaded_file:
    # ── Landing ─────────────────────────────────────────────────────────────
    st.markdown("<br>", unsafe_allow_html=True)
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown(
            "<div style='background:#1E293B;border-radius:12px;padding:20px;text-align:center'>"
            "<div style='font-size:2rem'>📊</div>"
            "<div style='color:#F1F5F9;font-weight:600;margin-top:8px'>Auto Profiling</div>"
            "<div style='color:#94A3B8;font-size:0.82rem;margin-top:6px'>"
            "Shape, types, missing values, distributions, correlations</div></div>",
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            "<div style='background:#1E293B;border-radius:12px;padding:20px;text-align:center'>"
            "<div style='font-size:2rem'>🎯</div>"
            "<div style='color:#F1F5F9;font-weight:600;margin-top:8px'>Task Detection</div>"
            "<div style='color:#94A3B8;font-size:0.82rem;margin-top:6px'>"
            "Classification, Regression, Clustering, Time Series, NLP</div></div>",
            unsafe_allow_html=True,
        )
    with c3:
        st.markdown(
            "<div style='background:#1E293B;border-radius:12px;padding:20px;text-align:center'>"
            "<div style='font-size:2rem'>🤖</div>"
            "<div style='color:#F1F5F9;font-weight:600;margin-top:8px'>Model Suggestions</div>"
            "<div style='color:#94A3B8;font-size:0.82rem;margin-top:6px'>"
            "Ranked models with complexity & interpretability trade-offs</div></div>",
            unsafe_allow_html=True,
        )

    st.markdown("<br>", unsafe_allow_html=True)
    st.info("👈  Upload a CSV in the sidebar to get started.")
    st.stop()


# ── Load data ──────────────────────────────────────────────────────────────────


@st.cache_data(show_spinner="Parsing CSV…")
def load_csv(file) -> pd.DataFrame:
    """Load uploaded CSV with sensible defaults."""
    return pd.read_csv(file, low_memory=False)


df = load_csv(uploaded_file)

# ── Target column selector ─────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### Target Column")
    target_options = ["— none (unsupervised) —"] + df.columns.tolist()
    target_sel = st.selectbox(
        "Select target / label column",
        options=target_options,
        help="Choose your dependent variable if you have one.",
    )
    target_col: str | None = None if target_sel.startswith("—") else target_sel

    st.markdown("### Preview rows")
    n_preview = st.slider("", 3, 20, 5)


# ── Profile ────────────────────────────────────────────────────────────────────


@st.cache_data(show_spinner="Profiling dataset…")
def get_profile(df_json: str, target: str | None):
    """Cache profile keyed on data + target choice."""
    _df = pd.read_json(df_json, orient="split")
    return profile_dataframe(_df, target_col=target)


profile = get_profile(df.to_json(orient="split"), target_col)
recommendations = recommend(profile)

# ── Dataset Overview ───────────────────────────────────────────────────────────
st.markdown(
    "<div class='section-header'>Dataset Overview</div>", unsafe_allow_html=True
)

m1, m2, m3, m4, m5 = st.columns(5)
m1.metric("Rows", f"{profile.n_rows:,}")
m2.metric("Columns", profile.n_cols)
m3.metric("Numeric", len(profile.numeric_cols))
m4.metric("Categorical", len(profile.categorical_cols))
m5.metric("Missing cols", len(profile.high_missing_cols))

st.markdown("<br>", unsafe_allow_html=True)

ov1, ov2 = st.columns([1, 2])
with ov1:
    fig_pie = data_types_pie(profile)
    st.plotly_chart(fig_pie, use_container_width=True)

with ov2:
    st.markdown(f"**Preview** — first {n_preview} rows")
    st.dataframe(
        df.head(n_preview),
        use_container_width=True,
        hide_index=False,
    )

# ── Data Quality ───────────────────────────────────────────────────────────────
fig_missing = missing_values_bar(profile)
if fig_missing:
    st.markdown(
        "<div class='section-header'>Data Quality — Missing Values</div>",
        unsafe_allow_html=True,
    )
    st.plotly_chart(fig_missing, use_container_width=True)

# Duplicate warning
if profile.n_duplicates > 0:
    st.warning(
        f"⚠️  **{profile.n_duplicates:,} duplicate rows** detected "
        f"({profile.pct_duplicates:.1%} of dataset). Consider de-duplication before training."
    )

# ── Correlations ───────────────────────────────────────────────────────────────
fig_corr = correlation_heatmap(profile)
if fig_corr:
    st.markdown(
        "<div class='section-header'>Pearson Correlations</div>", unsafe_allow_html=True
    )
    st.plotly_chart(fig_corr, use_container_width=True)

# ── Feature Explorer ───────────────────────────────────────────────────────────
st.markdown(
    "<div class='section-header'>Feature Explorer</div>", unsafe_allow_html=True
)
feat_tab1, feat_tab2 = st.tabs(["Numeric distributions", "Categorical distributions"])

with feat_tab1:
    if not profile.numeric_cols:
        st.info("No numeric columns found.")
    else:
        cols_to_show = [c for c in profile.numeric_cols if c != target_col]
        if not cols_to_show:
            cols_to_show = profile.numeric_cols
        # Two columns layout
        col_pairs = [cols_to_show[i : i + 2] for i in range(0, len(cols_to_show), 2)]
        for pair in col_pairs:
            sub_cols = st.columns(len(pair))
            for sc, col_name in zip(sub_cols, pair):
                with sc:
                    fig = numeric_distribution_from_series(df[col_name])
                    st.plotly_chart(fig, use_container_width=True)

with feat_tab2:
    cat_cols = [c for c in profile.categorical_cols if c != target_col]
    if not cat_cols:
        st.info("No categorical columns found.")
    else:
        cat_pairs = [cat_cols[i : i + 2] for i in range(0, len(cat_cols), 2)]
        for pair in cat_pairs:
            sub_cols = st.columns(len(pair))
            for sc, col_name in zip(sub_cols, pair):
                cp = next(c for c in profile.columns if c.name == col_name)
                with sc:
                    fig = categorical_bar(cp)
                    st.plotly_chart(fig, use_container_width=True)

# ── Scatter matrix ─────────────────────────────────────────────────────────────
if len(profile.numeric_cols) >= 2:
    with st.expander("Scatter Matrix (first 6 numeric features)", expanded=False):
        fig_sm = scatter_matrix(df, profile.numeric_cols, target_col)
        st.plotly_chart(fig_sm, use_container_width=True)

# ── Target distribution ────────────────────────────────────────────────────────
if target_col:
    st.markdown(
        "<div class='section-header'>Target Distribution</div>", unsafe_allow_html=True
    )
    fig_tgt = target_distribution(df, target_col)
    st.plotly_chart(fig_tgt, use_container_width=True)

# ── ML Task Recommendations ────────────────────────────────────────────────────
st.markdown(
    "<div class='section-header'>ML Task Recommendations</div>",
    unsafe_allow_html=True,
)

if not recommendations:
    st.warning(
        "Could not generate recommendations. Try adding more columns or selecting a target."
    )
    st.stop()

# Primary recommendation highlighted
primary = recommendations[0]
meta = TASK_META.get(primary.task, {"icon": "🤖", "colour": "#6366F1"})

st.markdown(
    f"""
    <div class='rec-card'>
        <span class='rec-badge'>✦ PRIMARY RECOMMENDATION</span>
        <h3>{meta['icon']} {primary.task.value}</h3>
        <p style='color:#CBD5E1;margin:0 0 12px 0;font-size:0.9rem'>
            Confidence: <strong style='color:#6EE7B7'>{primary.confidence:.0%}</strong>
        </p>
        {"".join(f"<div class='reason-item'>✓ {r}</div>" for r in primary.reasons)}
        {"".join(f"<div class='warning-item'>⚠ {w}</div>" for w in primary.warnings)}
    </div>
    """,
    unsafe_allow_html=True,
)

# Confidence gauge
gauge_fig = confidence_gauge(primary.confidence, primary.task.value)
st.plotly_chart(gauge_fig, use_container_width=True)

# Suggested models for primary
st.markdown("#### Recommended Models")
model_cols = st.columns(min(len(primary.models), 3))
for i, model in enumerate(primary.models):
    with model_cols[i % 3]:
        css_class = COMPLEXITY_CLASS.get(model.complexity, "")
        interp_colour = {"High": "#6EE7B7", "Medium": "#FCD34D", "Low": "#FCA5A5"}.get(
            model.interpretability, "#94A3B8"
        )
        st.markdown(
            f"""
            <div style='background:#0F172A;border:1px solid #334155;border-radius:10px;padding:14px;margin-bottom:8px'>
                <div style='color:#F1F5F9;font-weight:600;font-size:0.9rem'>{model.name}</div>
                <div style='color:#64748B;font-size:0.75rem;margin-bottom:8px'>{model.library}</div>
                <div style='margin-bottom:6px'>
                    <span class='model-pill {css_class}'>complexity: {model.complexity}</span>
                    <span style='color:{interp_colour};font-size:0.75rem'> interpretability: {model.interpretability}</span>
                </div>
                <div style='color:#94A3B8;font-size:0.78rem'>{model.rationale}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

# Next steps
if primary.next_steps:
    with st.expander("📋 Suggested Next Steps", expanded=True):
        for i, step in enumerate(primary.next_steps, 1):
            st.markdown(f"**{i}.** {step}")

# ── Secondary recommendations ──────────────────────────────────────────────────
secondary = [r for r in recommendations if not r.primary]
if secondary:
    st.markdown("#### Other Applicable Tasks")
    for rec in secondary:
        meta = TASK_META.get(rec.task, {"icon": "🤖", "colour": "#64748B"})
        with st.expander(
            f"{meta['icon']} {rec.task.value}  —  confidence {rec.confidence:.0%}"
        ):
            for reason in rec.reasons:
                st.markdown(f"✓ {reason}")
            for warn in rec.warnings:
                st.warning(warn)
            if rec.models:
                st.markdown("**Top models:**")
                for m in rec.models[:3]:
                    st.markdown(
                        f"- **{m.name}** ({m.library}) · complexity: `{m.complexity}` · "
                        f"interpretability: `{m.interpretability}`  \n  _{m.rationale}_"
                    )
            if rec.next_steps:
                st.markdown("**Quick start:**")
                for i, step in enumerate(rec.next_steps[:3], 1):
                    st.markdown(f"{i}. {step}")

# ══════════════════════════════════════════════════════════════════════════════
# ── Train a Model ─────────────────────────────────────────────────────────────
# ══════════════════════════════════════════════════════════════════════════════

st.markdown("<br>", unsafe_allow_html=True)
st.markdown(
    "<div class='section-header'>🚀 Train a Model</div>",
    unsafe_allow_html=True,
)

# Collect trainable tasks from the current recommendations
trainable_recs = [r for r in recommendations if is_task_trainable(r.task.value)]

if not trainable_recs:
    st.info(
        "No trainable tasks detected for this dataset. "
        "Upload a dataset with a numeric/categorical target to enable training."
    )
else:
    # ── Config sidebar extension ───────────────────────────────────────────
    with st.sidebar:
        st.divider()
        st.markdown("### Train a Model")

        task_options = [r.task.value for r in trainable_recs]
        selected_task = st.selectbox("Task", options=task_options, key="train_task")

        model_options = get_trainable_models(selected_task)
        selected_model = st.selectbox("Model", options=model_options, key="train_model")

        test_size = st.slider(
            "Test split (%)",
            min_value=10,
            max_value=40,
            value=20,
            step=5,
            key="test_size",
        )
        random_seed = st.number_input(
            "Random seed", value=42, min_value=0, max_value=99999, key="random_seed"
        )

        train_button = st.button(
            "▶ Run Training", type="primary", use_container_width=True
        )

    # ── Run training on button click ───────────────────────────────────────
    if train_button:
        with st.spinner(f"Training {selected_model} on {selected_task}…"):
            try:
                result: TrainingResult = train_model(
                    df=df,
                    task_name=selected_task,
                    model_name=selected_model,
                    target_col=target_col,
                    numeric_cols=profile.numeric_cols,
                    categorical_cols=profile.categorical_cols,
                    test_size=test_size / 100,
                    random_seed=int(random_seed),
                )
                st.session_state["training_result"] = result
            except Exception as exc:
                st.error(f"Training failed: {exc}")
                st.session_state.pop("training_result", None)

    # ── Display results ────────────────────────────────────────────────────
    if "training_result" in st.session_state:
        result: TrainingResult = st.session_state["training_result"]

        st.markdown(
            f"<div style='background:#1E293B;border-radius:12px;padding:16px 24px;"
            f"border-left:4px solid #10B981;margin-bottom:20px'>"
            f"<span style='color:#6EE7B7;font-weight:700'>✓ Training complete</span> — "
            f"<span style='color:#CBD5E1'>{result.model_name}</span> · "
            f"<span style='color:#94A3B8'>{result.task}</span> · "
            f"<span style='color:#94A3B8'>{result.n_train:,} train / {result.n_test:,} test rows</span>"
            f"</div>",
            unsafe_allow_html=True,
        )

        # Trainer warnings
        for w in result.warnings:
            st.warning(w)

        # ── Metric cards ───────────────────────────────────────────────────
        st.markdown("#### Evaluation Metrics")
        metric_items = list(result.metrics.items())
        metric_cols = st.columns(len(metric_items))

        METRIC_FMT: dict[str, str] = {
            "Accuracy": ".1%",
            "F1 Score": ".1%",
            "Precision": ".1%",
            "Recall": ".1%",
            "ROC-AUC": ".3f",
            "ROC-AUC (OvR)": ".3f",
            "RMSE": ",.2f",
            "MAE": ",.2f",
            "R²": ".3f",
            "MAPE (%)": ".1f",
            "Silhouette Score": ".3f",
            "Inertia": ",.0f",
            "n Clusters": ".0f",
            "n Samples": ",.0f",
        }
        METRIC_HELP: dict[str, str] = {
            "Accuracy": "Correctly classified / total (test set)",
            "F1 Score": "Harmonic mean of precision and recall",
            "Precision": "TP / (TP + FP)",
            "Recall": "TP / (TP + FN)",
            "ROC-AUC": "Area under the ROC curve (higher = better, 0.5 = random)",
            "ROC-AUC (OvR)": "One-vs-Rest weighted ROC-AUC",
            "RMSE": "Root Mean Squared Error (lower = better)",
            "MAE": "Mean Absolute Error (lower = better)",
            "R²": "Coefficient of determination (1.0 = perfect fit)",
            "MAPE (%)": "Mean Absolute Percentage Error",
            "Silhouette Score": "-1 to 1 — higher = better defined clusters",
            "Inertia": "Sum of squared distances to cluster centres (lower = better)",
            "n Clusters": "Number of clusters found",
            "n Samples": "Total samples clustered",
        }

        for col, (name, value) in zip(metric_cols, metric_items):
            fmt = METRIC_FMT.get(name, ".4f")
            if fmt.endswith("%"):
                display = f"{value:{fmt}}"
            else:
                try:
                    display = f"{value:{fmt}}"
                except (ValueError, TypeError):
                    display = str(value)
            col.metric(
                label=name,
                value=display,
                help=METRIC_HELP.get(name),
            )

        st.markdown("<br>", unsafe_allow_html=True)

        # ── Task-specific result charts ────────────────────────────────────
        if result.task in ("Binary Classification", "Multiclass Classification"):
            vis_c1, vis_c2 = st.columns(2)

            with vis_c1:
                if result.confusion_matrix is not None and result.class_labels:
                    fig_cm = confusion_matrix_heatmap(
                        result.confusion_matrix, result.class_labels
                    )
                    st.plotly_chart(fig_cm, use_container_width=True)

            with vis_c2:
                if result.feature_importances is not None:
                    fig_fi = feature_importance_chart(
                        result.feature_importances, top_n=15
                    )
                    st.plotly_chart(fig_fi, use_container_width=True)
                else:
                    st.info("This model does not expose feature importances.")

        elif result.task == "Regression":
            if result.y_test_reg is not None and result.y_pred_reg is not None:
                fig_resid = residuals_scatter(
                    result.y_test_reg,
                    result.y_pred_reg,
                    target_name=target_col or "target",
                )
                st.plotly_chart(fig_resid, use_container_width=True)

            if result.feature_importances is not None:
                fig_fi = feature_importance_chart(result.feature_importances, top_n=15)
                st.plotly_chart(fig_fi, use_container_width=True)

        elif result.task == "Clustering":
            if result.cluster_labels is not None and len(profile.numeric_cols) >= 2:
                from sklearn.decomposition import PCA
                from sklearn.impute import SimpleImputer
                from sklearn.preprocessing import StandardScaler

                X_num = df[profile.numeric_cols].copy()
                imp = SimpleImputer(strategy="median")
                scl = StandardScaler()
                X_scaled = scl.fit_transform(imp.fit_transform(X_num))
                pca = PCA(n_components=2, random_state=42)
                X_2d = pca.fit_transform(X_scaled)
                ev = pca.explained_variance_ratio_

                fig_clust = cluster_scatter_2d(
                    X_2d,
                    result.cluster_labels,
                    component_names=(
                        f"PC1 ({ev[0]:.1%} var)",
                        f"PC2 ({ev[1]:.1%} var)",
                    ),
                )
                st.plotly_chart(fig_clust, use_container_width=True)

        # ── Interpretation tips ────────────────────────────────────────────
        with st.expander("💡 How to interpret these results", expanded=False):
            if result.task in ("Binary Classification", "Multiclass Classification"):
                st.markdown(
                    """
**Accuracy** tells you the overall hit rate, but can be misleading with class imbalance.
Prefer **F1 Score** and **ROC-AUC** as primary metrics.

- **ROC-AUC > 0.9** → Excellent model
- **ROC-AUC 0.75–0.9** → Good model
- **ROC-AUC 0.5–0.75** → Weak — check for data leakage or add more features
- **ROC-AUC ≈ 0.5** → No better than random

The **confusion matrix** shows where the model makes mistakes.
Off-diagonal cells = errors; diagonal cells = correct predictions.

Next steps if performance is low:
1. Add more features or engineer interaction features.
2. Handle class imbalance (SMOTE, `class_weight='balanced'`).
3. Tune hyperparameters with GridSearchCV / Optuna.
4. Cross-validate with stratified k-fold.
                    """
                )
            elif result.task == "Regression":
                st.markdown(
                    """
**RMSE** penalises large errors heavily — prefer it when big errors are costly.
**MAE** treats all errors equally — more robust to outliers.
**R²** measures explained variance: 1.0 = perfect, 0.0 = predicts the mean.

- **R² > 0.9** → Excellent
- **R² 0.7–0.9** → Good
- **R² < 0.5** → Consider more/better features

The **Actual vs. Predicted** plot: points should lie on the diagonal dashed line.
Systematic patterns in the **residuals histogram** signal underfitting.
                    """
                )
            elif result.task == "Clustering":
                st.markdown(
                    """
**Silhouette Score** ranges from -1 to 1:
- **> 0.5** → Strong cluster structure
- **0.25–0.5** → Moderate structure
- **< 0.25** → Weak or no structure — try a different k or DBSCAN

**Inertia** (within-cluster sum of squares) decreases with k — use the elbow method
to pick the point where adding more clusters gives diminishing returns.

Inspect the 2D PCA plot: well-separated blobs of colour = well-defined clusters.
                    """
                )

# ── Full column profiles table ─────────────────────────────────────────────────
with st.expander("📋 Full Column Profiles", expanded=False):
    rows = []
    for col in profile.columns:
        rows.append(
            {
                "Column": col.name,
                "Type": col.inferred_type,
                "Missing %": f"{col.pct_missing:.1%}",
                "Unique": col.n_unique,
                "Mean": f"{col.mean:.2f}" if col.mean is not None else "—",
                "Median": f"{col.median:.2f}" if col.median is not None else "—",
                "Skewness": f"{col.skewness:.2f}" if col.skewness is not None else "—",
                "Top value": next(iter(col.top_values), "—") if col.top_values else "—",
            }
        )
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
