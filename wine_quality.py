"""Core data analysis, Tukey outlier detection, and wine quality prediction pipeline."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Sequence, Union

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

DEFAULT_DATA_DIR = Path(__file__).resolve().parent / "data"

DATASET_FILES = {
    "red": "winequality-red.csv",
    "white": "winequality-white.csv",
}

PHYSICOCHEMICAL_FEATURES = [
    "fixed acidity",
    "volatile acidity",
    "citric acid",
    "residual sugar",
    "chlorides",
    "free sulfur dioxide",
    "total sulfur dioxide",
    "density",
    "pH",
    "sulphates",
    "alcohol",
]


@dataclass(frozen=True)
class FeatureOutlierBounds:
    """Tukey IQR bounds and flagged row indices for a single feature."""

    feature: str
    q1: float
    q3: float
    iqr: float
    lower_bound: float
    upper_bound: float
    outlier_indices: list[int]


@dataclass
class OutlierReport:
    """Aggregated Tukey IQR outlier summary across dataset features."""

    per_feature: dict[str, FeatureOutlierBounds]
    row_outlier_counts: pd.Series
    multi_feature_outlier_indices: list[int]
    min_feature_count: int

    def summary_table(self) -> pd.DataFrame:
        """Return a per-feature summary DataFrame of IQR bounds and outlier counts."""
        rows = [
            {
                "feature": b.feature,
                "q1": b.q1,
                "q3": b.q3,
                "iqr": b.iqr,
                "lower_bound": b.lower_bound,
                "upper_bound": b.upper_bound,
                "outlier_count": len(b.outlier_indices),
            }
            for b in self.per_feature.values()
        ]
        return pd.DataFrame(rows)


def load_wine_data(
    wine_type: str = "red",
    data_dir: Optional[Union[str, Path]] = None,
) -> pd.DataFrame:
    """Load the UCI Vinho Verde red, white, or combined wine quality dataset."""
    resolved_dir = Path(data_dir) if data_dir is not None else DEFAULT_DATA_DIR
    normalized = wine_type.strip().lower()

    if normalized == "combined":
        frames = []
        for variant in ("red", "white"):
            df = load_wine_data(variant, data_dir=resolved_dir)
            df["wine_type"] = variant
            frames.append(df)
        return pd.concat(frames, ignore_index=True)

    if normalized not in DATASET_FILES:
        valid = ", ".join([*DATASET_FILES.keys(), "combined"])
        raise ValueError(f"Unsupported wine_type '{wine_type}'. Expected one of: {valid}.")

    csv_path = resolved_dir / DATASET_FILES[normalized]
    if not csv_path.exists():
        raise FileNotFoundError(f"Dataset file not found at {csv_path}")

    return pd.read_csv(csv_path, sep=";")


def summarize_quality_tiers(data: pd.DataFrame) -> dict[str, Union[int, float]]:
    """Compute counts and percentages for Good (>=7), Average (5-6), and Insipid (<5) wines."""
    if "quality" not in data.columns:
        raise KeyError("Expected 'quality' column in wine dataset.")

    n_wines = int(data.shape[0])
    n_above_6 = int((data["quality"] > 6).sum())
    n_below_5 = int((data["quality"] < 5).sum())
    n_between_5 = int(((data["quality"] >= 5) & (data["quality"] <= 6)).sum())
    greater_percent = (n_above_6 * 100.0 / n_wines) if n_wines > 0 else 0.0

    return {
        "total_wines": n_wines,
        "good_count": n_above_6,
        "average_count": n_between_5,
        "insipid_count": n_below_5,
        "good_percentage": round(greater_percent, 2),
        "missing_values": int(data.isnull().sum().sum()),
    }


def detect_tukey_outliers(
    data: pd.DataFrame,
    features: Optional[Sequence[str]] = None,
    multiplier: float = 1.5,
    min_feature_count: int = 2,
) -> OutlierReport:
    """Detect outliers across numeric features using Tukey's IQR fence method."""
    if features is None:
        target_features = [c for c in data.select_dtypes(include=[np.number]).columns if c != "quality"]
    else:
        target_features = list(features)

    if not target_features:
        raise ValueError("No numeric features available for outlier detection.")

    per_feature: dict[str, FeatureOutlierBounds] = {}
    counts = pd.Series(0, index=data.index, dtype=int)

    for feature in target_features:
        values = data[feature]
        q1 = float(np.percentile(values, q=25))
        q3 = float(np.percentile(values, q=75))
        iqr = q3 - q1
        step = multiplier * iqr
        lower = q1 - step
        upper = q3 + step
        mask = ~((values >= lower) & (values <= upper))
        flagged = data.index[mask].tolist()
        counts.loc[mask] += 1
        per_feature[feature] = FeatureOutlierBounds(
            feature=feature,
            q1=q1,
            q3=q3,
            iqr=iqr,
            lower_bound=lower,
            upper_bound=upper,
            outlier_indices=flagged,
        )

    multi_indices = counts[counts >= min_feature_count].index.tolist()
    return OutlierReport(
        per_feature=per_feature,
        row_outlier_counts=counts,
        multi_feature_outlier_indices=multi_indices,
        min_feature_count=min_feature_count,
    )


def remove_outliers(data: pd.DataFrame, outlier_indices: Sequence[int]) -> pd.DataFrame:
    """Drop the specified row indices and return a reset-indexed copy."""
    if not outlier_indices:
        return data.reset_index(drop=True).copy()
    return data.drop(index=list(outlier_indices)).reset_index(drop=True)


def encode_quality_target(quality: pd.Series, target_mode: str = "binary") -> pd.Series:
    """Convert numeric quality scores (0-10) into classification labels."""
    mode = target_mode.strip().lower()
    if mode == "binary":
        return (quality >= 7).astype(int)
    if mode == "tiers":
        return quality.apply(lambda q: 2 if q >= 7 else (1 if q >= 5 else 0)).astype(int)
    raise ValueError("target_mode must be 'binary' or 'tiers'.")


def prepare_modeling_dataset(
    data: pd.DataFrame,
    target_mode: str = "binary",
    filter_outliers: bool = True,
    min_outlier_features: int = 3,
) -> tuple[pd.DataFrame, pd.Series, OutlierReport]:
    """Prepare clean feature matrix X and target vector y for wine quality classification."""
    feature_cols = [c for c in PHYSICOCHEMICAL_FEATURES if c in data.columns]
    if "wine_type" in data.columns:
        working = data.copy()
        working["is_red_wine"] = (working["wine_type"] == "red").astype(int)
        feature_cols.append("is_red_wine")
    else:
        working = data

    report = detect_tukey_outliers(
        working,
        features=[c for c in PHYSICOCHEMICAL_FEATURES if c in working.columns],
        min_feature_count=min_outlier_features,
    )
    cleaned = remove_outliers(working, report.multi_feature_outlier_indices) if filter_outliers else working.copy()
    X = cleaned[feature_cols].copy()
    y = encode_quality_target(cleaned["quality"], target_mode=target_mode)
    return X, y, report


def build_model_pipelines(random_state: int = 42) -> dict[str, Pipeline]:
    """Create candidate scikit-learn classification pipelines for wine quality prediction."""
    return {
        "Logistic Regression": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=random_state)),
            ]
        ),
        "Decision Tree": Pipeline(
            [
                ("clf", DecisionTreeClassifier(max_depth=8, min_samples_leaf=5, random_state=random_state)),
            ]
        ),
        "Random Forest": Pipeline(
            [
                (
                    "clf",
                    RandomForestClassifier(
                        n_estimators=300,
                        max_depth=14,
                        min_samples_leaf=2,
                        class_weight="balanced_subsample",
                        random_state=random_state,
                    ),
                ),
            ]
        ),
        "Gradient Boosting": Pipeline(
            [
                (
                    "clf",
                    GradientBoostingClassifier(
                        n_estimators=200,
                        learning_rate=0.05,
                        max_depth=4,
                        random_state=random_state,
                    ),
                ),
            ]
        ),
        "SVM (RBF)": Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    CalibratedClassifierCV(
                        SVC(C=2.0, gamma="scale", class_weight="balanced", random_state=random_state),
                        ensemble=False,
                    ),
                ),
            ]
        ),
    }


def _extract_feature_importances(
    model: Pipeline,
    feature_names: Sequence[str],
    X_test: Optional[pd.DataFrame] = None,
    y_test: Optional[pd.Series] = None,
    random_state: int = 42,
) -> Optional[pd.Series]:
    """Extract feature importances, standardized coefficients, or permutation importance."""
    clf = model.named_steps["clf"]
    if hasattr(clf, "feature_importances_"):
        return pd.Series(clf.feature_importances_, index=feature_names).sort_values(ascending=False)
    if hasattr(clf, "coef_"):
        coefs = np.abs(clf.coef_).mean(axis=0)
        total = coefs.sum() or 1.0
        return pd.Series(coefs / total, index=feature_names).sort_values(ascending=False)
    if X_test is not None and y_test is not None:
        perm = permutation_importance(model, X_test, y_test, n_repeats=10, random_state=random_state)
        importances = np.maximum(perm.importances_mean, 0.0)
        total = importances.sum() or 1.0
        return pd.Series(importances / total, index=feature_names).sort_values(ascending=False)
    return None


def evaluate_models(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = 0.2,
    random_state: int = 42,
    cv_folds: int = 5,
) -> dict[str, Any]:
    """Train, cross-validate, and evaluate candidate classifiers on a stratified split."""
    is_binary = y.nunique() == 2
    avg_mode = "binary" if is_binary else "weighted"
    scoring_metric = "f1" if is_binary else "f1_weighted"

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        stratify=y,
        random_state=random_state,
    )

    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=random_state)
    pipelines = build_model_pipelines(random_state=random_state)
    fitted_models: dict[str, Pipeline] = {}
    records: list[dict[str, Union[str, float]]] = []

    for name, pipe in pipelines.items():
        cv_scores = cross_val_score(pipe, X_train, y_train, cv=cv, scoring=scoring_metric)
        pipe.fit(X_train, y_train)
        fitted_models[name] = pipe

        y_pred = pipe.predict(X_test)
        row: dict[str, Union[str, float]] = {
            "model": name,
            "cv_f1_mean": float(cv_scores.mean()),
            "cv_f1_std": float(cv_scores.std()),
            "test_accuracy": float(accuracy_score(y_test, y_pred)),
            "test_precision": float(precision_score(y_test, y_pred, average=avg_mode, zero_division=0)),
            "test_recall": float(recall_score(y_test, y_pred, average=avg_mode, zero_division=0)),
            "test_f1": float(f1_score(y_test, y_pred, average=avg_mode, zero_division=0)),
        }
        if is_binary and hasattr(pipe, "predict_proba"):
            y_prob = pipe.predict_proba(X_test)[:, 1]
            row["test_roc_auc"] = float(roc_auc_score(y_test, y_prob))
        records.append(row)

    results_df = pd.DataFrame(records).sort_values("test_f1", ascending=False).reset_index(drop=True)
    best_model_name = str(results_df.iloc[0]["model"])
    best_model = fitted_models[best_model_name]
    best_preds = best_model.predict(X_test)

    return {
        "results": results_df,
        "models": fitted_models,
        "best_model_name": best_model_name,
        "best_model": best_model,
        "X_test": X_test,
        "y_test": y_test,
        "y_pred": best_preds,
        "confusion_matrix": confusion_matrix(y_test, best_preds),
        "classification_report": classification_report(y_test, best_preds, zero_division=0),
        "feature_importances": _extract_feature_importances(
            best_model,
            list(X.columns),
            X_test=X_test,
            y_test=y_test,
            random_state=random_state,
        ),
    }


def predict_wine_samples(
    model: Pipeline,
    samples: Union[pd.DataFrame, Sequence[dict[str, float]]],
    feature_names: Optional[Sequence[str]] = None,
    label_map: Optional[dict[int, str]] = None,
) -> pd.DataFrame:
    """Predict quality class and good-wine probability for new physicochemical wine samples."""
    df = pd.DataFrame(samples) if not isinstance(samples, pd.DataFrame) else samples.copy()
    if feature_names is not None:
        expected_cols = list(feature_names)
    elif hasattr(model, "feature_names_in_"):
        expected_cols = list(model.feature_names_in_)
    else:
        expected_cols = [c for c in PHYSICOCHEMICAL_FEATURES if c in df.columns]

    missing = [c for c in expected_cols if c not in df.columns]
    if missing:
        raise KeyError(f"Missing required features for prediction: {missing}")

    X_input = df[expected_cols]
    preds = model.predict(X_input)
    out = df.copy()
    out["predicted_class"] = preds

    if label_map is not None:
        out["predicted_label"] = [label_map.get(int(p), str(p)) for p in preds]
    elif set(getattr(model, "classes_", [0, 1])) == {0, 1, 2}:
        default_tiers = {0: "Insipid (<5)", 1: "Average (5-6)", 2: "Good (>=7)"}
        out["predicted_label"] = [default_tiers.get(int(p), str(p)) for p in preds]
    else:
        out["predicted_label"] = np.where(preds == 1, "Good (>=7)", "Average/Low (<7)")

    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(X_input)
        out["good_wine_probability"] = np.round(probs[:, -1], 4)

    return out
