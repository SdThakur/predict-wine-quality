"""End-to-end CLI script for wine quality EDA, Tukey outlier detection, and ML prediction."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import pandas as pd

import visuals as vs
import wine_quality as wq


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for wine quality analysis and prediction."""
    parser = argparse.ArgumentParser(
        description="Analyze Vinho Verde wine physicochemical data and predict wine quality."
    )
    parser.add_argument(
        "--wine",
        choices=("red", "white", "combined"),
        default="red",
        help="Which UCI Vinho Verde dataset to analyze (default: red).",
    )
    parser.add_argument(
        "--target-mode",
        choices=("binary", "tiers"),
        default="binary",
        help="Classification target: binary (Good >=7 vs <7) or 3-tier (Insipid/Average/Good).",
    )
    parser.add_argument(
        "--min-outlier-features",
        type=int,
        default=3,
        help="Minimum outlier features required to drop a wine row (default: 3).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/figures"),
        help="Directory to save generated EDA and modeling figures.",
    )
    parser.add_argument(
        "--no-plots",
        action="store_true",
        help="Skip generating and saving PNG charts.",
    )
    return parser.parse_args()


def _save_eda_plots(data: pd.DataFrame, output_dir: Path, wine_label: str) -> None:
    """Generate and save exploratory visualizations matching the tutorial."""
    vs.distribution(data, "quality", save_path=output_dir / f"{wine_label}_quality_distribution.png", show=False)
    vs.correlation_heatmap(
        data,
        title=f"{wine_label.title()} Wine Feature Correlation Heatmap",
        save_path=output_dir / f"{wine_label}_correlation_heatmap.png",
        show=False,
    )
    vs.joint_regression_plot(
        data,
        x="fixed acidity",
        y="pH",
        save_path=output_dir / f"{wine_label}_ph_vs_fixed_acidity.png",
        show=False,
    )
    vs.joint_regression_plot(
        data,
        x="fixed acidity",
        y="citric acid",
        save_path=output_dir / f"{wine_label}_citric_vs_fixed_acidity.png",
        show=False,
    )
    vs.quality_barplot(
        data,
        y_feature="volatile acidity",
        title=f"{wine_label.title()} Wine: Quality vs. Volatile Acidity",
        save_path=output_dir / f"{wine_label}_quality_vs_volatile_acidity.png",
        show=False,
    )
    vs.quality_barplot(
        data,
        y_feature="alcohol",
        title=f"{wine_label.title()} Wine: Quality vs. Alcohol",
        save_path=output_dir / f"{wine_label}_quality_vs_alcohol.png",
        show=False,
    )


def main() -> None:
    """Run data exploration, outlier detection, visualization, and ML evaluation."""
    args = parse_args()
    data = wq.load_wine_data(args.wine)
    summary = wq.summarize_quality_tiers(data)

    print(f"=== UCI Wine Quality Analysis ({args.wine.upper()}) ===")
    print(f"Dataset shape: {data.shape}")
    print(f"Missing values: {summary['missing_values']}")
    print(f"Total wines: {summary['total_wines']}")
    print(f"Wines with rating 7 and above (Good): {summary['good_count']} ({summary['good_percentage']:.2f}%)")
    print(f"Wines with rating 5 and 6 (Average):   {summary['average_count']}")
    print(f"Wines with rating less than 5 (Insipid): {summary['insipid_count']}")

    numeric_corr = data.select_dtypes(include="number").corr()["quality"].drop("quality").sort_values(ascending=False)
    print("\n=== Top Feature Correlations with Quality ===")
    print(numeric_corr.round(4).to_string())

    X, y, outlier_report = wq.prepare_modeling_dataset(
        data,
        target_mode=args.target_mode,
        filter_outliers=True,
        min_outlier_features=args.min_outlier_features,
    )
    print("\n=== Tukey IQR Outlier Summary ===")
    print(outlier_report.summary_table().round(4).to_string(index=False))
    print(
        f"\nRows flagged in >= {args.min_outlier_features} features (removed): "
        f"{len(outlier_report.multi_feature_outlier_indices)}"
    )
    print(f"Clean modeling dataset shape: {X.shape}")

    eval_out = wq.evaluate_models(X, y)
    print(f"\n=== Classifier Evaluation ({args.target_mode} target) ===")
    print(eval_out["results"].round(4).to_string(index=False))
    print(f"\nBest model: {eval_out['best_model_name']}")
    print(eval_out["classification_report"])

    if eval_out["feature_importances"] is not None:
        print("=== Feature Importances ===")
        print(eval_out["feature_importances"].round(4).to_string())

    sample_profiles = [
        {
            "fixed acidity": 7.9,
            "volatile acidity": 0.32,
            "citric acid": 0.45,
            "residual sugar": 2.1,
            "chlorides": 0.068,
            "free sulfur dioxide": 16.0,
            "total sulfur dioxide": 38.0,
            "density": 0.9958,
            "pH": 3.25,
            "sulphates": 0.78,
            "alcohol": 12.6,
            **({"is_red_wine": 1} if args.wine == "combined" else {}),
        },
        {
            "fixed acidity": 7.4,
            "volatile acidity": 0.78,
            "citric acid": 0.02,
            "residual sugar": 1.9,
            "chlorides": 0.088,
            "free sulfur dioxide": 11.0,
            "total sulfur dioxide": 34.0,
            "density": 0.9978,
            "pH": 3.51,
            "sulphates": 0.48,
            "alcohol": 9.4,
            **({"is_red_wine": 1} if args.wine == "combined" else {}),
        },
    ]
    preds = wq.predict_wine_samples(eval_out["best_model"], sample_profiles)
    print("\n=== Sample Wine Quality Predictions ===")
    cols_to_show = ["alcohol", "volatile acidity", "sulphates", "predicted_label", "good_wine_probability"]
    print(preds[[c for c in cols_to_show if c in preds.columns]].to_string(index=False))

    if not args.no_plots:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        _save_eda_plots(data, args.output_dir, args.wine)
        vs.plot_model_comparison(
            eval_out["results"],
            metric="test_f1",
            save_path=args.output_dir / f"{args.wine}_model_comparison.png",
            show=False,
        )
        if eval_out["feature_importances"] is not None:
            imp = eval_out["feature_importances"]
            vs.plot_feature_importance(
                imp.values,
                imp.index,
                save_path=args.output_dir / f"{args.wine}_feature_importance.png",
                show=False,
            )
        print(f"\nSaved figures to: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
