"""Unit and integration tests for the wine quality analysis package."""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import visuals as vs  # noqa: E402
import wine_quality as wq  # noqa: E402


@pytest.fixture(scope="module")
def red():
    return wq.load_wine_data("red")


def test_dataset_shapes_and_schema():
    red = wq.load_wine_data("red")
    white = wq.load_wine_data("white")
    combined = wq.load_wine_data("combined")
    assert red.shape == (1599, 12)
    assert white.shape == (4898, 12)
    assert combined.shape == (1599 + 4898, 13)
    assert set(wq.PHYSICOCHEMICAL_FEATURES + ["quality"]) == set(red.columns)
    assert red.isnull().sum().sum() == 0 and white.isnull().sum().sum() == 0
    with pytest.raises(ValueError):
        wq.load_wine_data("rose")
    with pytest.raises(FileNotFoundError):
        wq.load_wine_data("red", data_dir="/nonexistent")


def test_quality_tier_summary(red):
    s = wq.summarize_quality_tiers(red)
    assert s["total_wines"] == 1599
    assert s["good_count"] == 217
    assert s["average_count"] == 1319
    assert s["insipid_count"] == 63
    assert s["good_count"] + s["average_count"] + s["insipid_count"] == s["total_wines"]
    assert s["good_percentage"] == pytest.approx(13.57, abs=0.01)


def test_tukey_outliers_on_synthetic_data():
    # Q1=2, Q3=4 (np.percentile), IQR=2, fences [-1, 7]; only 100 is out.
    df = pd.DataFrame({"a": [1, 2, 3, 4, 5, 100], "b": [1, 2, 3, 4, 5, 6]})
    rep = wq.detect_tukey_outliers(df, features=["a", "b"], min_feature_count=1)
    b = rep.per_feature["a"]
    assert b.q1 == pytest.approx(np.percentile(df["a"], 25))
    assert b.iqr == pytest.approx(b.q3 - b.q1)
    assert b.outlier_indices == [5]
    assert rep.per_feature["b"].outlier_indices == []
    assert rep.multi_feature_outlier_indices == [5]
    assert wq.detect_tukey_outliers(df, features=["a", "b"], min_feature_count=2).multi_feature_outlier_indices == []
    cleaned = wq.remove_outliers(df, [5])
    assert len(cleaned) == 5 and list(cleaned.index) == list(range(5))


def test_encode_quality_target():
    q = pd.Series([3, 4, 5, 6, 7, 8])
    assert wq.encode_quality_target(q, "binary").tolist() == [0, 0, 0, 0, 1, 1]
    assert wq.encode_quality_target(q, "tiers").tolist() == [0, 0, 1, 1, 2, 2]
    with pytest.raises(ValueError):
        wq.encode_quality_target(q, "nope")


def test_prepare_dataset_removes_expected_rows(red):
    X, y, report = wq.prepare_modeling_dataset(red, min_outlier_features=3)
    assert len(report.multi_feature_outlier_indices) == 33
    assert X.shape == (1566, 11) and len(y) == 1566
    assert "quality" not in X.columns


def test_combined_dataset_adds_wine_type_feature():
    X, y, _ = wq.prepare_modeling_dataset(wq.load_wine_data("combined"))
    assert "is_red_wine" in X.columns and "wine_type" not in X.columns


def test_model_training_and_prediction(red):
    X, y, _ = wq.prepare_modeling_dataset(red)
    out = wq.evaluate_models(X, y)
    res = out["results"]
    assert len(res) == 5
    assert res["test_roc_auc"].between(0.5, 1.0).all()
    assert res.iloc[0]["test_f1"] >= res["test_f1"].max() - 1e-12
    assert out["best_model_name"] == res.iloc[0]["model"]
    assert out["feature_importances"] is not None
    assert out["feature_importances"].sum() == pytest.approx(1.0, abs=1e-6)

    good = dict(zip(wq.PHYSICOCHEMICAL_FEATURES, [7.9, 0.32, 0.45, 2.1, 0.068, 16, 38, 0.9958, 3.25, 0.78, 12.6]))
    bad = dict(zip(wq.PHYSICOCHEMICAL_FEATURES, [7.4, 0.78, 0.02, 1.9, 0.088, 11, 34, 0.9978, 3.51, 0.48, 9.4]))
    preds = wq.predict_wine_samples(out["best_model"], [good, bad])
    assert preds["good_wine_probability"].between(0, 1).all()
    assert preds.loc[0, "good_wine_probability"] > preds.loc[1, "good_wine_probability"]
    # predicted label must agree with probability for every model (calibration check)
    for model in out["models"].values():
        p = wq.predict_wine_samples(model, [good, bad])
        agree = (p["good_wine_probability"] >= 0.5) == (p["predicted_class"] == 1)
        assert agree.all()
    with pytest.raises(KeyError):
        wq.predict_wine_samples(out["best_model"], [{"alcohol": 10.0}])


def test_visuals_save_figures(red, tmp_path):
    vs.distribution(red, "quality", save_path=tmp_path / "d.png", show=False)
    vs.distribution(red, ["residual sugar", "chlorides"], transformed=True, save_path=tmp_path / "d2.png", show=False)
    vs.correlation_heatmap(red, save_path=tmp_path / "h.png", show=False)
    vs.joint_regression_plot(red, "fixed acidity", "pH", save_path=tmp_path / "j.png", show=False)
    vs.quality_barplot(red, "alcohol", save_path=tmp_path / "b.png", show=False)
    vs.plot_feature_importance([0.2, 0.8], ["a", "b"], save_path=tmp_path / "f.png", show=False)
    for name in ("d", "d2", "h", "j", "b", "f"):
        assert (tmp_path / f"{name}.png").stat().st_size > 0
    with pytest.raises(KeyError):
        vs.distribution(red, "nope", show=False)