"""Visualization utilities for the Wine Quality data science tutorial and ML analysis."""

from pathlib import Path
from typing import Iterable, Optional, Sequence, Union

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


def _finalize_figure(fig: plt.Figure, save_path: Optional[Union[str, Path]] = None, show: bool = True) -> plt.Figure:
    """Apply tight layout, optionally save to disk, and display or close cleanly."""
    fig.tight_layout()
    if save_path is not None:
        out_path = Path(save_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)
    return fig


def distribution(
    data: pd.DataFrame,
    features: Union[str, Sequence[str]] = "quality",
    transformed: bool = False,
    save_path: Optional[Union[str, Path]] = None,
    show: bool = True,
) -> plt.Figure:
    """Plot distribution(s) of target or continuous features in the wine dataset.

    Supports calling ``vs.distribution(data, "quality")`` as in the tutorial as
    well as passing a list of skewed continuous feature names.
    """
    feature_list = [features] if isinstance(features, str) else list(features)
    if not feature_list:
        raise ValueError("At least one feature name must be provided.")

    missing = [col for col in feature_list if col not in data.columns]
    if missing:
        raise KeyError(f"Columns not found in dataframe: {missing}")

    n_cols = len(feature_list)
    fig, axes = plt.subplots(1, n_cols, figsize=(7 * n_cols, 5))
    axes_list = [axes] if n_cols == 1 else list(axes)

    for ax, col in zip(axes_list, feature_list):
        series = np.log1p(data[col]) if transformed else data[col]
        is_discrete_quality = col == "quality" and not transformed

        if is_discrete_quality:
            counts = series.value_counts().sort_index()
            colors = [
                "#d95f02" if score < 5 else ("#2b8cbe" if score <= 6 else "#1b9e77")
                for score in counts.index
            ]
            bars = ax.bar(counts.index.astype(str), counts.values, color=colors, edgecolor="black", alpha=0.88)
            for bar, val in zip(bars, counts.values):
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    val + max(counts.values) * 0.015,
                    f"{val}",
                    ha="center",
                    va="bottom",
                    fontsize=9,
                )
            ax.set_ylabel("Number of Wines")
            ax.set_xlabel("Quality Score")
            ax.set_title("Wine Quality Distribution (Insipid <5 | Avg 5-6 | Good >=7)")
        else:
            sns.histplot(series, kde=True, bins=25, color="#00A0A0", edgecolor="white", ax=ax)
            ax.set_ylabel("Number of Wines")
            ax.set_xlabel(f"log(1 + {col})" if transformed else col)
            skew = float(series.skew())
            ax.set_title(f"'{col}' Distribution (skew={skew:.2f})")

        mean_val = float(series.mean())
        median_val = float(series.median())
        if not is_discrete_quality:
            ax.axvline(mean_val, color="#d95f02", linestyle="--", linewidth=1.5, label=f"Mean: {mean_val:.2f}")
            ax.axvline(median_val, color="#7570b3", linestyle=":", linewidth=1.5, label=f"Median: {median_val:.2f}")
            ax.legend(frameon=True)

    prefix = "Log-Transformed " if transformed else ""
    if len(feature_list) > 1:
        fig.suptitle(f"{prefix}Feature Distributions", fontsize=14, y=1.03)

    return _finalize_figure(fig, save_path=save_path, show=show)


def scatter_matrix_plot(
    data: pd.DataFrame,
    alpha: float = 0.3,
    figsize: tuple[int, int] = (24, 24),
    save_path: Optional[Union[str, Path]] = None,
    show: bool = True,
) -> plt.Figure:
    """Plot a pairwise scatter matrix with kernel density diagonals."""
    numeric_data = data.select_dtypes(include=[np.number])
    axes = pd.plotting.scatter_matrix(
        numeric_data,
        alpha=alpha,
        figsize=figsize,
        diagonal="kde",
        color="#2b8cbe",
    )
    for row in axes:
        for ax in row:
            ax.xaxis.label.set_rotation(35)
            ax.yaxis.label.set_rotation(0)
            ax.yaxis.label.set_ha("right")
    fig = axes[0, 0].get_figure()
    fig.suptitle("Pairwise Scatter Matrix of Wine Physicochemical Features", fontsize=16, y=1.01)
    return _finalize_figure(fig, save_path=save_path, show=show)


def correlation_heatmap(
    data: pd.DataFrame,
    title: str = "Feature Correlation Heatmap",
    figsize: tuple[int, int] = (12, 10),
    save_path: Optional[Union[str, Path]] = None,
    show: bool = True,
) -> plt.Figure:
    """Plot an annotated Pearson correlation heatmap across numeric wine features."""
    corr = data.select_dtypes(include=[np.number]).corr()
    fig, ax = plt.subplots(figsize=figsize)
    sns.heatmap(
        corr,
        annot=True,
        fmt=".2f",
        linewidths=0.5,
        vmin=-1,
        vmax=1,
        cmap="RdBu_r",
        square=True,
        ax=ax,
    )
    ax.set_title(title, fontsize=14, pad=12)
    return _finalize_figure(fig, save_path=save_path, show=show)


def joint_regression_plot(
    data: pd.DataFrame,
    x: str,
    y: str,
    height: float = 6.0,
    save_path: Optional[Union[str, Path]] = None,
    show: bool = True,
) -> sns.JointGrid:
    """Plot a JointGrid with linear regression and marginal histograms/KDEs."""
    subset = data[[x, y]].dropna()
    grid = sns.JointGrid(x=x, y=y, data=subset, height=height)
    grid.plot_joint(sns.regplot, scatter_kws={"s": 14, "alpha": 0.55}, line_kws={"color": "#d95f02"})
    grid.plot_marginals(sns.histplot, kde=True, color="#2b8cbe")
    corr_val = subset[x].corr(subset[y])
    grid.fig.suptitle(f"{y} vs. {x} (Pearson r = {corr_val:.3f})", y=1.02, fontsize=12)
    if save_path is not None:
        out_path = Path(save_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        grid.fig.savefig(out_path, dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(grid.fig)
    return grid


def quality_barplot(
    data: pd.DataFrame,
    y_feature: str,
    title: Optional[str] = None,
    figsize: tuple[int, int] = (9, 5),
    save_path: Optional[Union[str, Path]] = None,
    show: bool = True,
) -> plt.Figure:
    """Plot average feature level with 95% CI across wine quality ratings."""
    fig, ax = plt.subplots(figsize=figsize)
    sns.barplot(
        x="quality",
        y=y_feature,
        hue="quality",
        data=data[["quality", y_feature]],
        palette="viridis",
        legend=False,
        ax=ax,
    )
    ax.set_title(title or f"Quality vs. {y_feature.title()}", fontsize=13)
    ax.set_xlabel("Quality Rating")
    ax.set_ylabel(y_feature.title())
    return _finalize_figure(fig, save_path=save_path, show=show)


def plot_model_comparison(
    results_df: pd.DataFrame,
    metric: str = "test_f1",
    save_path: Optional[Union[str, Path]] = None,
    show: bool = True,
) -> plt.Figure:
    """Plot horizontal bar comparison of classifier performance metrics."""
    ordered = results_df.sort_values(metric, ascending=True)
    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.barh(ordered["model"], ordered[metric], color="#2b8cbe", edgecolor="black", alpha=0.88)
    for bar, val in zip(bars, ordered[metric]):
        ax.text(val + 0.01, bar.get_y() + bar.get_height() / 2, f"{val:.3f}", va="center", fontsize=10)
    ax.set_xlim(0, min(1.08, max(ordered[metric].max() + 0.12, 1.0)))
    ax.set_xlabel(metric.replace("_", " ").title())
    ax.set_title(f"Classifier Comparison by {metric.replace('_', ' ').title()}")
    return _finalize_figure(fig, save_path=save_path, show=show)


def plot_feature_importance(
    importances: Sequence[float],
    feature_names: Iterable[str],
    title: str = "Top Features Driving Wine Quality Predictions",
    save_path: Optional[Union[str, Path]] = None,
    show: bool = True,
) -> plt.Figure:
    """Plot sorted feature importances from a tree-based or linear model."""
    imp_series = pd.Series(importances, index=list(feature_names)).sort_values(ascending=True)
    fig, ax = plt.subplots(figsize=(9, 6))
    bars = ax.barh(imp_series.index, imp_series.values, color="#1b9e77", edgecolor="black", alpha=0.88)
    max_val = float(imp_series.max()) if len(imp_series) else 1.0
    for bar, val in zip(bars, imp_series.values):
        ax.text(val + max_val * 0.015, bar.get_y() + bar.get_height() / 2, f"{val:.3f}", va="center", fontsize=9)
    ax.set_xlim(0, max_val * 1.15)
    ax.set_xlabel("Relative Importance")
    ax.set_title(title)
    return _finalize_figure(fig, save_path=save_path, show=show)
