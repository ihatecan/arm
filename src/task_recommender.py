"""
ML task recommender.

Given a :class:`DatasetProfile`, infers which ML tasks are applicable and
ranks concrete model suggestions with short human-readable rationales.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


class MLTask(str, Enum):
    BINARY_CLASSIFICATION = "Binary Classification"
    MULTICLASS_CLASSIFICATION = "Multiclass Classification"
    REGRESSION = "Regression"
    CLUSTERING = "Clustering"
    ANOMALY_DETECTION = "Anomaly Detection"
    TIME_SERIES_FORECASTING = "Time Series Forecasting"
    NLP_TEXT_CLASSIFICATION = "NLP / Text Classification"
    DIMENSIONALITY_REDUCTION = "Dimensionality Reduction"


@dataclass
class ModelSuggestion:
    """A single model recommendation."""

    name: str
    library: str
    complexity: str  # 'Low', 'Medium', 'High'
    interpretability: str  # 'High', 'Medium', 'Low'
    rationale: str


@dataclass
class TaskRecommendation:
    """A recommended ML task with confidence score and model suggestions."""

    task: MLTask
    confidence: float  # 0–1
    primary: bool  # True = top recommendation
    reasons: list[str]
    warnings: list[str]
    models: list[ModelSuggestion]
    next_steps: list[str] = field(default_factory=list)


# ── Internal helpers ──────────────────────────────────────────────────────────

_BINARY_THRESHOLD = 2
_LOW_CARDINALITY_THRESHOLD = 20  # n_unique ≤ this → potential classification target


def _is_binary_target(target_profile) -> bool:  # type: ignore[return]
    return target_profile is not None and target_profile.n_unique == 2


def _is_multiclass_target(target_profile) -> bool:
    return (
        target_profile is not None
        and 3 <= target_profile.n_unique <= _LOW_CARDINALITY_THRESHOLD
        and target_profile.inferred_type in ("categorical", "boolean", "numeric")
    )


def _is_regression_target(target_profile) -> bool:
    if target_profile is None:
        return False
    return (
        target_profile.inferred_type == "numeric"
        and target_profile.n_unique > _LOW_CARDINALITY_THRESHOLD
    )


# ── Model catalogues ──────────────────────────────────────────────────────────

_BINARY_MODELS = [
    ModelSuggestion(
        "Logistic Regression",
        "scikit-learn",
        "Low",
        "High",
        "Fast baseline, great for linearly separable data and when you need probability calibration.",
    ),
    ModelSuggestion(
        "XGBoost Classifier",
        "xgboost",
        "High",
        "Medium",
        "State-of-the-art on tabular data; handles missing values and mixed feature types natively.",
    ),
    ModelSuggestion(
        "Random Forest Classifier",
        "scikit-learn",
        "Medium",
        "Medium",
        "Robust ensemble that works out-of-the-box and provides built-in feature importances.",
    ),
    ModelSuggestion(
        "LightGBM Classifier",
        "lightgbm",
        "High",
        "Medium",
        "Faster than XGBoost on large datasets; excellent for high-cardinality categoricals.",
    ),
    ModelSuggestion(
        "SVM (RBF kernel)",
        "scikit-learn",
        "Medium",
        "Low",
        "Strong on small-to-medium datasets with non-linear decision boundaries.",
    ),
]

_MULTICLASS_MODELS = [
    ModelSuggestion(
        "XGBoost Classifier (softmax)",
        "xgboost",
        "High",
        "Medium",
        "Native multi-class support via softmax; excels on imbalanced tabular tasks.",
    ),
    ModelSuggestion(
        "Random Forest Classifier",
        "scikit-learn",
        "Medium",
        "Medium",
        "Naturally handles multi-class without any modification.",
    ),
    ModelSuggestion(
        "LightGBM Classifier",
        "lightgbm",
        "High",
        "Medium",
        "Highly efficient multi-class; preferred when n_classes > 10.",
    ),
    ModelSuggestion(
        "Multinomial Logistic Regression",
        "scikit-learn",
        "Low",
        "High",
        "Interpretable baseline; ideal when class boundaries are nearly linear.",
    ),
]

_REGRESSION_MODELS = [
    ModelSuggestion(
        "XGBoost Regressor",
        "xgboost",
        "High",
        "Medium",
        "Top performer on tabular regression; handles heterogeneous features well.",
    ),
    ModelSuggestion(
        "Linear Regression / Ridge",
        "scikit-learn",
        "Low",
        "High",
        "Interpretable baseline; Ridge regularisation prevents overfitting on high-dimensional data.",
    ),
    ModelSuggestion(
        "Random Forest Regressor",
        "scikit-learn",
        "Medium",
        "Medium",
        "Robust non-linear regressor; insensitive to outliers in features.",
    ),
    ModelSuggestion(
        "LightGBM Regressor",
        "lightgbm",
        "High",
        "Medium",
        "Best choice for large datasets (>100k rows); very fast training.",
    ),
    ModelSuggestion(
        "ElasticNet",
        "scikit-learn",
        "Low",
        "High",
        "Combines L1 and L2 regularisation — good when many features are irrelevant.",
    ),
]

_CLUSTERING_MODELS = [
    ModelSuggestion(
        "K-Means",
        "scikit-learn",
        "Low",
        "High",
        "Fast and interpretable; use elbow / silhouette method to choose k.",
    ),
    ModelSuggestion(
        "DBSCAN",
        "scikit-learn",
        "Medium",
        "Medium",
        "Finds arbitrarily shaped clusters and automatically marks outliers as noise.",
    ),
    ModelSuggestion(
        "HDBSCAN",
        "hdbscan",
        "Medium",
        "Medium",
        "Hierarchical DBSCAN — robust to varying density; better than DBSCAN for most real data.",
    ),
    ModelSuggestion(
        "Gaussian Mixture Model",
        "scikit-learn",
        "Medium",
        "Medium",
        "Probabilistic clusters; each point gets a soft membership probability.",
    ),
    ModelSuggestion(
        "Agglomerative Clustering",
        "scikit-learn",
        "Medium",
        "High",
        "Dendrogram gives intuitive visual of cluster hierarchy; good for small datasets.",
    ),
]

_ANOMALY_MODELS = [
    ModelSuggestion(
        "Isolation Forest",
        "scikit-learn",
        "Medium",
        "Medium",
        "Efficient on high-dimensional data; isolates anomalies rather than profiling normal data.",
    ),
    ModelSuggestion(
        "Local Outlier Factor",
        "scikit-learn",
        "Medium",
        "Medium",
        "Density-based; captures local anomalies that global methods miss.",
    ),
    ModelSuggestion(
        "One-Class SVM",
        "scikit-learn",
        "High",
        "Low",
        "Learns the boundary of normal data; effective when anomalies are rare.",
    ),
]

_TIMESERIES_MODELS = [
    ModelSuggestion(
        "Prophet",
        "prophet (Meta)",
        "Medium",
        "High",
        "Handles seasonality and holidays automatically; interpretable trend decomposition.",
    ),
    ModelSuggestion(
        "ARIMA / SARIMA",
        "statsmodels",
        "Medium",
        "High",
        "Classic statistical approach; strong when data has clear autocorrelation structure.",
    ),
    ModelSuggestion(
        "LightGBM with lag features",
        "lightgbm",
        "High",
        "Medium",
        "Treat time series as supervised learning; often beats classical methods on long series.",
    ),
]

_NLP_MODELS = [
    ModelSuggestion(
        "TF-IDF + Logistic Regression",
        "scikit-learn",
        "Low",
        "High",
        "Solid, fast baseline for text classification; easy to inspect.",
    ),
    ModelSuggestion(
        "TF-IDF + XGBoost",
        "scikit-learn / xgboost",
        "Medium",
        "Medium",
        "Stronger than linear models on sparse text features.",
    ),
    ModelSuggestion(
        "Sentence Transformers + Classifier",
        "sentence-transformers",
        "High",
        "Low",
        "State-of-the-art embeddings; use when accuracy matters more than speed.",
    ),
]

_DIMRED_MODELS = [
    ModelSuggestion(
        "PCA",
        "scikit-learn",
        "Low",
        "High",
        "Linear dimensionality reduction; ideal for preprocessing before clustering or visualisation.",
    ),
    ModelSuggestion(
        "UMAP",
        "umap-learn",
        "Medium",
        "Medium",
        "Non-linear; preserves both local and global structure — excellent for 2D/3D visualisation.",
    ),
    ModelSuggestion(
        "t-SNE",
        "scikit-learn",
        "Medium",
        "Low",
        "Best for 2D visualisation of cluster structure; not suitable for new data projection.",
    ),
]


# ── Public API ────────────────────────────────────────────────────────────────


def recommend(profile) -> list[TaskRecommendation]:  # type: ignore[return]
    """Produce an ordered list of :class:`TaskRecommendation` for *profile*.

    The first element is always the primary (highest-confidence) recommendation.

    Args:
        profile: A :class:`~src.data_profiler.DatasetProfile`.

    Returns:
        List of task recommendations, sorted by confidence descending.
    """
    recommendations: list[TaskRecommendation] = []
    tp = profile.target_profile

    has_target = tp is not None
    has_datetime = len(profile.datetime_cols) > 0
    has_text = len(profile.text_cols) > 0
    n_numeric = len(profile.numeric_cols)
    n_rows = profile.n_rows

    # ── 1. Target-aware recommendations ──────────────────────────────────────
    if has_target:
        if _is_binary_target(tp):
            reasons = [
                f"Target column '{tp.name}' has exactly 2 unique values → binary classification.",
                f"Dataset has {n_numeric} numeric feature(s) suitable for gradient boosting.",
            ]
            warnings = []
            if tp.pct_missing > 0.05:
                warnings.append(
                    f"Target has {tp.pct_missing:.0%} missing values — impute or drop before training."
                )
            # Check class imbalance
            if tp.top_values:
                vals = list(tp.top_values.values())
                if len(vals) == 2:
                    minority_ratio = min(vals) / max(vals)
                    if minority_ratio < 0.2:
                        warnings.append(
                            "Class imbalance detected (minority < 20%). Consider SMOTE, class_weight='balanced', or threshold tuning."
                        )
            steps = [
                "Split data into train/test (stratified).",
                "Build a scikit-learn Pipeline with ColumnTransformer for preprocessing.",
                "Start with Logistic Regression as baseline, then XGBoost.",
                "Evaluate with ROC-AUC, F1, and confusion matrix.",
                "Use SHAP for feature importance and model explainability.",
            ]
            recommendations.append(
                TaskRecommendation(
                    task=MLTask.BINARY_CLASSIFICATION,
                    confidence=0.95,
                    primary=True,
                    reasons=reasons,
                    warnings=warnings,
                    models=_BINARY_MODELS,
                    next_steps=steps,
                )
            )

        elif _is_multiclass_target(tp):
            reasons = [
                f"Target column '{tp.name}' has {tp.n_unique} unique classes → multiclass classification.",
                f"Dataset contains {n_numeric} numeric and {len(profile.categorical_cols)} categorical features.",
            ]
            warnings = []
            if tp.n_unique > 10:
                warnings.append(
                    f"High number of classes ({tp.n_unique}) may reduce accuracy — consider grouping rare classes."
                )
            steps = [
                "Check class distribution and group rare classes if needed.",
                "Use stratified k-fold cross-validation.",
                "Evaluate with macro-F1 and per-class precision/recall.",
                "LightGBM is usually the fastest path to a strong model.",
            ]
            recommendations.append(
                TaskRecommendation(
                    task=MLTask.MULTICLASS_CLASSIFICATION,
                    confidence=0.92,
                    primary=True,
                    reasons=reasons,
                    warnings=warnings,
                    models=_MULTICLASS_MODELS,
                    next_steps=steps,
                )
            )

        elif _is_regression_target(tp):
            reasons = [
                f"Target column '{tp.name}' is continuous with {tp.n_unique} unique values → regression.",
            ]
            if tp.skewness and abs(tp.skewness) > 1:
                reasons.append(
                    f"Target is skewed (skewness={tp.skewness:.2f}). Consider log-transform to normalise distribution."
                )
            warnings = []
            steps = [
                "Check target distribution — apply log1p transform if heavily skewed.",
                "Baseline: Linear Regression / Ridge.",
                "Move to XGBoost / LightGBM for best performance.",
                "Evaluate with RMSE, MAE, and R².",
                "Use SHAP to explain predictions on individual rows.",
            ]
            recommendations.append(
                TaskRecommendation(
                    task=MLTask.REGRESSION,
                    confidence=0.93,
                    primary=True,
                    reasons=reasons,
                    warnings=warnings,
                    models=_REGRESSION_MODELS,
                    next_steps=steps,
                )
            )

    # ── 2. No-target recommendations (always applicable) ─────────────────────

    # Clustering (always possible if we have numeric features)
    if n_numeric >= 2:
        confidence = 0.80 if not has_target else 0.50
        reasons = [
            f"{n_numeric} numeric features available — dimensionality is sufficient for clustering.",
        ]
        if n_rows > 100_000:
            reasons.append(
                "Large dataset (>100k rows) — prefer MiniBatch K-Means or HDBSCAN for speed."
            )
        warnings = []
        if len(profile.high_missing_cols) > 0:
            warnings.append(
                f"Columns {profile.high_missing_cols} have >20% missing. Impute before clustering."
            )
        steps = [
            "Scale numeric features with StandardScaler or RobustScaler.",
            "Use UMAP or PCA to visualise cluster structure in 2D first.",
            "Run K-Means and pick k via silhouette score + elbow method.",
            "Validate clusters with domain knowledge.",
        ]
        recommendations.append(
            TaskRecommendation(
                task=MLTask.CLUSTERING,
                confidence=confidence,
                primary=not has_target,
                reasons=reasons,
                warnings=warnings,
                models=_CLUSTERING_MODELS,
                next_steps=steps,
            )
        )

    # Anomaly detection
    if n_rows > 500 and n_numeric >= 2:
        confidence = 0.55 if not has_target else 0.35
        reasons = [
            "Sufficient rows and numeric features to learn a normal-data boundary.",
        ]
        warnings = [
            "Anomaly detection works best when anomalies are rare (<5% of data)."
        ]
        steps = [
            "Start with Isolation Forest — fast and parameter-light.",
            "Tune contamination parameter based on expected anomaly rate.",
            "Visualise anomaly scores to calibrate threshold.",
        ]
        recommendations.append(
            TaskRecommendation(
                task=MLTask.ANOMALY_DETECTION,
                confidence=confidence,
                primary=False,
                reasons=reasons,
                warnings=warnings,
                models=_ANOMALY_MODELS,
                next_steps=steps,
            )
        )

    # Time-series forecasting
    if has_datetime:
        confidence = 0.85 if not has_target else 0.60
        reasons = [
            "Datetime column(s) detected — data likely has a temporal structure.",
            "Forecasting the target over time may be more valuable than cross-sectional prediction.",
        ]
        warnings = [
            "Sort by datetime and check for gaps before modelling.",
            "Use time-based train/test split — never random split on time series.",
        ]
        steps = [
            "Sort by date, check for irregular intervals and gaps.",
            "Decompose trend + seasonality visually.",
            "Start with Prophet for quick results; add lag features for LightGBM.",
            "Evaluate with MAE, RMSE on a proper walk-forward holdout.",
        ]
        recommendations.append(
            TaskRecommendation(
                task=MLTask.TIME_SERIES_FORECASTING,
                confidence=confidence,
                primary=False,
                reasons=reasons,
                warnings=warnings,
                models=_TIMESERIES_MODELS,
                next_steps=steps,
            )
        )

    # NLP
    if has_text:
        confidence = 0.88
        reasons = [
            "Long-text column(s) detected — NLP modelling is likely appropriate.",
        ]
        warnings = []
        steps = [
            "Clean text: lowercase, remove punctuation, stopwords.",
            "Baseline: TF-IDF + Logistic Regression.",
            "For production: fine-tune a pre-trained Sentence Transformer.",
        ]
        recommendations.append(
            TaskRecommendation(
                task=MLTask.NLP_TEXT_CLASSIFICATION,
                confidence=confidence,
                primary=not has_target,
                reasons=reasons,
                warnings=warnings,
                models=_NLP_MODELS,
                next_steps=steps,
            )
        )

    # Dimensionality reduction (high-dimensional data)
    if n_numeric > 20:
        confidence = 0.70
        reasons = [
            f"High number of numeric features ({n_numeric}) — dimensionality reduction aids visualisation and may improve model performance.",
        ]
        warnings = []
        steps = [
            "Apply PCA and inspect explained variance ratio.",
            "Use UMAP for 2D scatter plot to spot natural groupings.",
            "Use reduced features as input to clustering or classification.",
        ]
        recommendations.append(
            TaskRecommendation(
                task=MLTask.DIMENSIONALITY_REDUCTION,
                confidence=confidence,
                primary=False,
                reasons=reasons,
                warnings=warnings,
                models=_DIMRED_MODELS,
                next_steps=steps,
            )
        )

    # Sort by confidence descending, primary tasks first
    recommendations.sort(key=lambda r: (not r.primary, -r.confidence))
    return recommendations
