"""
Model trainer module.

Builds a full scikit-learn Pipeline (preprocessing + model), trains it on
any DataFrame, and returns a structured :class:`TrainingResult` with metrics,
feature importances, and prediction arrays ready for visualisation.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.cluster import KMeans
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    silhouette_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler
from xgboost import XGBClassifier, XGBRegressor

# ── Constants ──────────────────────────────────────────────────────────────────

# Categorical columns with more unique values than this get dropped before
# training to avoid exploding the feature space via one-hot encoding.
_MAX_ONEHOT_CARDINALITY = 20
_DEFAULT_TEST_SIZE = 0.2
_DEFAULT_RANDOM_SEED = 42

# ── Data class ─────────────────────────────────────────────────────────────────


@dataclass
class TrainingResult:
    """Structured output of a training run."""

    task: str
    model_name: str
    n_train: int
    n_test: int
    metrics: dict[str, float]
    feature_importances: pd.DataFrame | None  # columns: ["feature", "importance"]
    # Classification only
    confusion_matrix: np.ndarray | None = None
    class_labels: list[Any] | None = None
    y_test: np.ndarray | None = None
    y_pred: np.ndarray | None = None
    y_pred_proba: np.ndarray | None = None
    # Regression only
    y_test_reg: np.ndarray | None = None
    y_pred_reg: np.ndarray | None = None
    # Clustering only
    cluster_labels: np.ndarray | None = None
    warnings: list[str] = field(default_factory=list)


# ── Model registry ─────────────────────────────────────────────────────────────

# Maps (task_name, display_name) → callable that returns a fresh estimator.
# Only models that are trainable within this module are listed here.
_MODEL_REGISTRY: dict[str, dict[str, Any]] = {
    "Binary Classification": {
        "Logistic Regression": lambda: LogisticRegression(
            max_iter=1000, random_state=_DEFAULT_RANDOM_SEED, class_weight="balanced"
        ),
        "Random Forest Classifier": lambda: RandomForestClassifier(
            n_estimators=200, random_state=_DEFAULT_RANDOM_SEED, class_weight="balanced"
        ),
        "XGBoost Classifier": lambda: XGBClassifier(
            n_estimators=200,
            random_state=_DEFAULT_RANDOM_SEED,
            eval_metric="logloss",
            verbosity=0,
        ),
    },
    "Multiclass Classification": {
        "Logistic Regression": lambda: LogisticRegression(
            max_iter=1000,
            multi_class="multinomial",
            random_state=_DEFAULT_RANDOM_SEED,
        ),
        "Random Forest Classifier": lambda: RandomForestClassifier(
            n_estimators=200, random_state=_DEFAULT_RANDOM_SEED
        ),
        "XGBoost Classifier": lambda: XGBClassifier(
            n_estimators=200,
            random_state=_DEFAULT_RANDOM_SEED,
            objective="multi:softmax",
            eval_metric="mlogloss",
            verbosity=0,
        ),
    },
    "Regression": {
        "Linear Regression / Ridge": lambda: Ridge(alpha=1.0),
        "Random Forest Regressor": lambda: RandomForestRegressor(
            n_estimators=200, random_state=_DEFAULT_RANDOM_SEED
        ),
        "XGBoost Regressor": lambda: XGBRegressor(
            n_estimators=200, random_state=_DEFAULT_RANDOM_SEED, verbosity=0
        ),
    },
    "Clustering": {
        "K-Means (k=3)": lambda: KMeans(
            n_clusters=3, random_state=_DEFAULT_RANDOM_SEED, n_init="auto"
        ),
        "K-Means (k=4)": lambda: KMeans(
            n_clusters=4, random_state=_DEFAULT_RANDOM_SEED, n_init="auto"
        ),
        "K-Means (k=5)": lambda: KMeans(
            n_clusters=5, random_state=_DEFAULT_RANDOM_SEED, n_init="auto"
        ),
    },
}

# Normalised task names (recommender uses full strings like "Binary Classification")
_TASK_ALIASES: dict[str, str] = {
    "Binary Classification": "Binary Classification",
    "Multiclass Classification": "Multiclass Classification",
    "Regression": "Regression",
    "Clustering": "Clustering",
}


# ── Public helpers ─────────────────────────────────────────────────────────────


def get_trainable_models(task_name: str) -> list[str]:
    """Return the list of trainable model names for *task_name*.

    Args:
        task_name: ML task string, e.g. ``"Binary Classification"``.

    Returns:
        List of model display names, or empty list if task is not supported.
    """
    return list(_MODEL_REGISTRY.get(task_name, {}).keys())


def is_task_trainable(task_name: str) -> bool:
    """Return True if *task_name* has at least one trainable model."""
    return task_name in _MODEL_REGISTRY and bool(_MODEL_REGISTRY[task_name])


# ── Internal helpers ───────────────────────────────────────────────────────────


def _select_feature_columns(
    df: pd.DataFrame,
    target_col: str | None,
    numeric_cols: list[str],
    categorical_cols: list[str],
) -> tuple[list[str], list[str]]:
    """Filter feature columns to only those usable for training.

    Drops:
    - The target column.
    - Categorical columns with cardinality > ``_MAX_ONEHOT_CARDINALITY``.

    Returns:
        Tuple of (usable_numeric_cols, usable_categorical_cols).
    """
    num = [c for c in numeric_cols if c != target_col]
    cat = [
        c
        for c in categorical_cols
        if c != target_col and df[c].nunique() <= _MAX_ONEHOT_CARDINALITY
    ]
    return num, cat


def _build_preprocessing_pipeline(
    numeric_cols: list[str],
    categorical_cols: list[str],
) -> ColumnTransformer:
    """Build a ColumnTransformer with imputation and scaling/encoding.

    - Numeric: median imputation → StandardScaler
    - Categorical: most-frequent imputation → OneHotEncoder (ignore unknown)

    Args:
        numeric_cols: Names of numeric feature columns.
        categorical_cols: Names of low-cardinality categorical feature columns.

    Returns:
        Unfitted :class:`~sklearn.compose.ColumnTransformer`.
    """
    transformers = []

    if numeric_cols:
        num_pipe = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]
        )
        transformers.append(("num", num_pipe, numeric_cols))

    if categorical_cols:
        cat_pipe = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="most_frequent")),
                (
                    "encoder",
                    OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                ),
            ]
        )
        transformers.append(("cat", cat_pipe, categorical_cols))

    return ColumnTransformer(transformers=transformers, remainder="drop")


def _get_feature_names(
    preprocessor: ColumnTransformer,
    numeric_cols: list[str],
    categorical_cols: list[str],
) -> list[str]:
    """Extract feature names after fitting the ColumnTransformer.

    Args:
        preprocessor: Fitted ColumnTransformer.
        numeric_cols: Original numeric column names.
        categorical_cols: Original categorical column names.

    Returns:
        List of feature names in the order they appear in the transformed matrix.
    """
    names: list[str] = list(numeric_cols)
    if categorical_cols:
        enc = preprocessor.named_transformers_.get("cat")
        if enc is not None:
            ohe = enc.named_steps["encoder"]
            names += list(ohe.get_feature_names_out(categorical_cols))
    return names


def _extract_feature_importances(
    model: Any,
    feature_names: list[str],
) -> pd.DataFrame | None:
    """Extract feature importances from a fitted estimator.

    Handles tree-based models (``feature_importances_``) and linear models
    (``coef_``).

    Args:
        model: Fitted sklearn-compatible estimator.
        feature_names: Feature names corresponding to model input columns.

    Returns:
        DataFrame with columns ``["feature", "importance"]`` sorted descending,
        or ``None`` if the model provides no importances.
    """
    importances: np.ndarray | None = None

    if hasattr(model, "feature_importances_"):
        importances = model.feature_importances_
    elif hasattr(model, "coef_"):
        coef = model.coef_
        importances = np.abs(coef).flatten() if coef.ndim > 1 else np.abs(coef)

    if importances is None or len(importances) != len(feature_names):
        return None

    df = pd.DataFrame({"feature": feature_names, "importance": importances})
    return df.sort_values("importance", ascending=False).reset_index(drop=True)


# ── Core training functions ────────────────────────────────────────────────────


def train_classifier(
    df: pd.DataFrame,
    target_col: str,
    model_name: str,
    task_name: str,
    numeric_cols: list[str],
    categorical_cols: list[str],
    test_size: float = _DEFAULT_TEST_SIZE,
    random_seed: int = _DEFAULT_RANDOM_SEED,
) -> TrainingResult:
    """Train a classification model and return evaluation results.

    Args:
        df: Full dataset as a DataFrame.
        target_col: Name of the target column.
        model_name: Display name of the model (must be in model registry).
        task_name: ``"Binary Classification"`` or ``"Multiclass Classification"``.
        numeric_cols: Numeric feature columns (from DatasetProfile).
        categorical_cols: Categorical feature columns (from DatasetProfile).
        test_size: Fraction of data to hold out for evaluation.
        random_seed: Random seed for reproducibility.

    Returns:
        Populated :class:`TrainingResult`.
    """
    warnings: list[str] = []
    num_feats, cat_feats = _select_feature_columns(
        df, target_col, numeric_cols, categorical_cols
    )
    dropped_cat = [
        c for c in categorical_cols if c != target_col and c not in cat_feats
    ]
    if dropped_cat:
        warnings.append(
            f"Dropped high-cardinality columns (>{_MAX_ONEHOT_CARDINALITY} unique values): "
            + ", ".join(dropped_cat)
        )

    X = df[num_feats + cat_feats]
    y_raw = df[target_col]

    # Encode target to integers
    le = LabelEncoder()
    y = le.fit_transform(y_raw.astype(str))
    class_labels = list(le.classes_)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_seed, stratify=y
    )

    preprocessor = _build_preprocessing_pipeline(num_feats, cat_feats)
    estimator = _MODEL_REGISTRY[task_name][model_name]()

    pipeline = Pipeline([("preprocessor", preprocessor), ("model", estimator)])
    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    y_pred_proba: np.ndarray | None = None
    if hasattr(pipeline, "predict_proba"):
        y_pred_proba = pipeline.predict_proba(X_test)

    is_binary = len(class_labels) == 2
    average = "binary" if is_binary else "weighted"

    metrics: dict[str, float] = {
        "Accuracy": accuracy_score(y_test, y_pred),
        "F1 Score": f1_score(y_test, y_pred, average=average, zero_division=0),
        "Precision": precision_score(y_test, y_pred, average=average, zero_division=0),
        "Recall": recall_score(y_test, y_pred, average=average, zero_division=0),
    }
    if is_binary and y_pred_proba is not None:
        metrics["ROC-AUC"] = roc_auc_score(y_test, y_pred_proba[:, 1])
    elif not is_binary and y_pred_proba is not None:
        try:
            metrics["ROC-AUC (OvR)"] = roc_auc_score(
                y_test, y_pred_proba, multi_class="ovr", average="weighted"
            )
        except ValueError:
            pass

    # Feature importances
    fitted_preprocessor = pipeline.named_steps["preprocessor"]
    feature_names = _get_feature_names(fitted_preprocessor, num_feats, cat_feats)
    fitted_model = pipeline.named_steps["model"]
    fi = _extract_feature_importances(fitted_model, feature_names)

    cm = confusion_matrix(y_test, y_pred)

    return TrainingResult(
        task=task_name,
        model_name=model_name,
        n_train=len(X_train),
        n_test=len(X_test),
        metrics=metrics,
        feature_importances=fi,
        confusion_matrix=cm,
        class_labels=class_labels,
        y_test=y_test,
        y_pred=y_pred,
        y_pred_proba=y_pred_proba,
        warnings=warnings,
    )


def train_regressor(
    df: pd.DataFrame,
    target_col: str,
    model_name: str,
    numeric_cols: list[str],
    categorical_cols: list[str],
    test_size: float = _DEFAULT_TEST_SIZE,
    random_seed: int = _DEFAULT_RANDOM_SEED,
) -> TrainingResult:
    """Train a regression model and return evaluation results.

    Args:
        df: Full dataset.
        target_col: Continuous target column name.
        model_name: Display name of the regression model.
        numeric_cols: Numeric feature columns from DatasetProfile.
        categorical_cols: Categorical feature columns from DatasetProfile.
        test_size: Test fraction.
        random_seed: Random seed.

    Returns:
        Populated :class:`TrainingResult`.
    """
    warnings: list[str] = []
    num_feats, cat_feats = _select_feature_columns(
        df, target_col, numeric_cols, categorical_cols
    )
    dropped_cat = [
        c for c in categorical_cols if c != target_col and c not in cat_feats
    ]
    if dropped_cat:
        warnings.append(
            f"Dropped high-cardinality columns (>{_MAX_ONEHOT_CARDINALITY} unique values): "
            + ", ".join(dropped_cat)
        )

    X = df[num_feats + cat_feats]
    y = df[target_col].astype(float)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_seed
    )

    preprocessor = _build_preprocessing_pipeline(num_feats, cat_feats)
    estimator = _MODEL_REGISTRY["Regression"][model_name]()

    pipeline = Pipeline([("preprocessor", preprocessor), ("model", estimator)])
    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)

    rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))
    mae = float(mean_absolute_error(y_test, y_pred))
    r2 = float(r2_score(y_test, y_pred))
    # MAPE (guard against zero targets)
    mask = y_test != 0
    mape = (
        float(np.mean(np.abs((y_test[mask] - y_pred[mask]) / y_test[mask])) * 100)
        if mask.any()
        else float("nan")
    )

    metrics: dict[str, float] = {
        "RMSE": rmse,
        "MAE": mae,
        "R²": r2,
        "MAPE (%)": mape,
    }

    fitted_preprocessor = pipeline.named_steps["preprocessor"]
    feature_names = _get_feature_names(fitted_preprocessor, num_feats, cat_feats)
    fitted_model = pipeline.named_steps["model"]
    fi = _extract_feature_importances(fitted_model, feature_names)

    return TrainingResult(
        task="Regression",
        model_name=model_name,
        n_train=len(X_train),
        n_test=len(X_test),
        metrics=metrics,
        feature_importances=fi,
        y_test_reg=np.array(y_test),
        y_pred_reg=y_pred,
        warnings=warnings,
    )


def train_clustering(
    df: pd.DataFrame,
    model_name: str,
    numeric_cols: list[str],
    random_seed: int = _DEFAULT_RANDOM_SEED,
) -> TrainingResult:
    """Fit a K-Means model and return cluster labels + silhouette score.

    Args:
        df: Full dataset.
        model_name: K-Means variant name, e.g. ``"K-Means (k=3)"``.
        numeric_cols: Numeric columns to cluster on (after imputation + scaling).
        random_seed: Random seed.

    Returns:
        Populated :class:`TrainingResult` with ``cluster_labels`` set.
    """
    if not numeric_cols:
        raise ValueError("Clustering requires at least one numeric column.")

    X = df[numeric_cols].copy()
    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()
    X_clean = scaler.fit_transform(imputer.fit_transform(X))

    estimator = _MODEL_REGISTRY["Clustering"][model_name]()
    labels = estimator.fit_predict(X_clean)

    sil = (
        float(silhouette_score(X_clean, labels))
        if len(set(labels)) > 1
        else float("nan")
    )
    inertia = (
        float(estimator.inertia_) if hasattr(estimator, "inertia_") else float("nan")
    )
    n_clusters = len(set(labels))

    metrics = {
        "Silhouette Score": sil,
        "Inertia": inertia,
        "n Clusters": float(n_clusters),
        "n Samples": float(len(labels)),
    }

    return TrainingResult(
        task="Clustering",
        model_name=model_name,
        n_train=len(labels),
        n_test=0,
        metrics=metrics,
        feature_importances=None,
        cluster_labels=labels,
    )


def train_model(
    df: pd.DataFrame,
    task_name: str,
    model_name: str,
    target_col: str | None,
    numeric_cols: list[str],
    categorical_cols: list[str],
    test_size: float = _DEFAULT_TEST_SIZE,
    random_seed: int = _DEFAULT_RANDOM_SEED,
) -> TrainingResult:
    """Unified entry point: route to the appropriate trainer by *task_name*.

    Args:
        df: Full dataset.
        task_name: ML task string (must be in :data:`_MODEL_REGISTRY`).
        model_name: Display name of the model to train.
        target_col: Target column name (not needed for clustering).
        numeric_cols: Numeric feature columns from DatasetProfile.
        categorical_cols: Categorical feature columns from DatasetProfile.
        test_size: Test split fraction (ignored for clustering).
        random_seed: Random seed.

    Returns:
        :class:`TrainingResult`.

    Raises:
        ValueError: If task or model is not supported, or target is missing
            for supervised tasks.
    """
    if task_name not in _MODEL_REGISTRY:
        raise ValueError(
            f"Task '{task_name}' is not trainable. Supported: {list(_MODEL_REGISTRY)}"
        )
    if model_name not in _MODEL_REGISTRY[task_name]:
        raise ValueError(f"Model '{model_name}' not found for task '{task_name}'.")

    if task_name == "Clustering":
        return train_clustering(df, model_name, numeric_cols, random_seed)

    if not target_col:
        raise ValueError(f"target_col is required for task '{task_name}'.")

    if task_name in ("Binary Classification", "Multiclass Classification"):
        return train_classifier(
            df,
            target_col,
            model_name,
            task_name,
            numeric_cols,
            categorical_cols,
            test_size,
            random_seed,
        )

    if task_name == "Regression":
        return train_regressor(
            df,
            target_col,
            model_name,
            numeric_cols,
            categorical_cols,
            test_size,
            random_seed,
        )

    raise ValueError(f"Unhandled task: '{task_name}'")
