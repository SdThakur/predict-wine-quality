# Project Walkthrough, README Integration & AI Engineer Resume Guide

This guide explains how to position **Predict Wine Quality (`game-of-wines`)** for an **AI Engineer** role, provides ready-to-use README and resume snippets, and walks step by step through what was built and why each engineering decision was made.

---

## 1. How to Add This to Your README (Framed for an AI Engineer Role)

An AI Engineer hiring manager isn't looking for someone who only copied a beginner notebook—they want to see **data integrity checks, leak-free ML pipelines, handling class imbalance, calibration, modular code, CLI automation, and automated tests**.

Frame this project as an **end-to-end tabular ML & data diagnostics system** rather than "a wine tutorial." Highlight these engineering choices in your main GitHub profile `README.md` or in this repo's `README.md`:

1. **Productionized Notebook → Modular Python Package**: Separated reusable data/ML logic (`wine_quality.py`) and visualization utilities (`visuals.py`) from exploratory analysis (`game-of-wines.ipynb`), enabling automated testing and CLI execution.
2. **Leak-Free Cross-Validation & Imbalanced Modeling**: Wrapped feature scaling (`StandardScaler`) inside scikit-learn `Pipeline` objects evaluated with 5-fold stratified CV (note: Tukey fences are computed once on the full dataset before the split — an unsupervised step that doesn't use labels, but a stricter setup would fit them on the training split only), ROC-AUC, and F1 (crucial since only **13.57%** of red wines and **21.64%** of white wines score `>= 7`).
3. **Probability Calibration & Consistency**: Replaced deprecated `SVC(probability=True)` with `CalibratedClassifierCV(..., ensemble=False)` after observing prediction/probability boundary inconsistencies, and applied `class_weight="balanced_subsample"` to improve minority-class recall and F1.
4. **Statistical Outlier Diagnostics**: Implemented Tukey's `1.5 * IQR` fencing across 11 physicochemical features with multi-feature consensus filtering (`>= 3` outlier features) so extreme anomalies are removed without discarding valid domain variance.
5. **Reproducibility & Automated Testing**: Added a parameterized CLI runner (`run_analysis.py`) and a `pytest` suite (`tests/test_wine_quality.py`) verifying data invariants, Tukey math, pipeline metrics, and chart exports.

### Copy-Paste Snippet for Your GitHub Profile README (Portfolio Card)

```markdown
### 🍷 Predict Wine Quality — End-to-End Tabular ML & Data Diagnostics

- **What it does:** Analyzes physicochemical properties of Portuguese _Vinho Verde_ red (1,599) and white (4,898) wines, filters multi-feature statistical outliers using Tukey's IQR method, and benchmarks 5 scikit-learn classification pipelines to predict premium wine quality (`quality >= 7`).
- **Engineering highlights:** Leak-free `Pipeline` + `StratifiedKFold` evaluation, class-imbalance handling (`balanced_subsample` / `CalibratedClassifierCV`), permutation & tree feature-importance attribution, parameterized CLI (`run_analysis.py`), executed Jupyter walkthrough (`game-of-wines.ipynb`), and `pytest` verification.
- **Key results:** Random Forest achieved **92.36% accuracy / 0.9293 ROC-AUC / 0.6571 F1** on red wine and **86.59% accuracy / 0.9043 ROC-AUC / 0.6932 F1** on white wine, identifying alcohol, volatile acidity, and sulphates as primary quality drivers.
- **Stack:** Python, scikit-learn, pandas, NumPy, seaborn, matplotlib, Jupyter (`nbformat`/`nbclient`), pytest
```

### Copy-Paste Upgrade Section for This Project's `README.md`

You can paste this right under the overview in `README.md` to showcase AI engineering rigor:

```markdown
## Engineering Highlights & Benchmark Results

- **Leak-Free Pipelines:** Feature standardization (`StandardScaler`) runs inside scikit-learn `Pipeline` stages during 5-fold `StratifiedKFold` cross-validation to prevent train/test data leakage.
- **Imbalanced Target Handling:** Premium wines (`quality >= 7`) represent **13.57%** (217/1,599) of red samples and **21.64%** (1,060/4,898) of white samples; models are evaluated on F1 and ROC-AUC alongside accuracy, using class weighting and `CalibratedClassifierCV`.
- **Multi-Feature Tukey Outlier Filtering:** Flags per-feature extremes outside $[Q_1 - 1.5 \cdot \text{IQR},\; Q_3 + 1.5 \cdot \text{IQR}]$ and drops only wines extreme across `>= 3` physicochemical features (33 red / 14 white samples).
- **Verified Benchmarks (`Random Forest`):**
  - **Red Wine:** `0.9236` test accuracy, `0.9293` ROC-AUC, `0.6571` F1 (`0.6220` 5-fold CV F1)
  - **White Wine:** `0.8659` test accuracy, `0.9043` ROC-AUC, `0.6932` F1 (`0.6659` 5-fold CV F1)
- **Top Quality Drivers (Red Wine Feature Importance):** `alcohol` (0.2412), `volatile acidity` (0.1335), `sulphates` (0.1265), `citric acid` (0.0942).
```

---

## 2. Resume Bullet Points (Tailored for AI Engineer Roles)

Pick 2–4 bullets depending on the target job description (strongest general-purpose AI Engineer bullets are listed first):

- **Production ML Pipeline & Refactoring:** Engineered an end-to-end tabular ML classification pipeline (`scikit-learn`, `pandas`, `NumPy`) predicting wine quality across 6,497 UCI _Vinho Verde_ samples (1,599 red, 4,898 white), refactoring exploratory notebook workflows into tested, modular Python components (`wine_quality.py`, `visuals.py`) with a parameterized CLI (`run_analysis.py`).
- **Imbalanced Learning & Model Benchmarking:** Evaluated 5 stratified `Pipeline` classifiers (`Random Forest`, `Gradient Boosting`, `Calibrated SVM`, `Decision Tree`, `Logistic Regression`) using 5-fold CV on imbalanced targets (13.57% positive red, 21.64% positive white), achieving **0.9293 ROC-AUC / 92.36% accuracy** (red) and **0.9043 ROC-AUC / 86.59% accuracy** (white) with balanced Random Forests.
- **Probability Calibration & Feature Attribution:** Replaced uncalibrated SVM probability outputs with `CalibratedClassifierCV` to align decision boundaries and predicted probabilities, and surfaced domain-consistent feature drivers (`alcohol`, `volatile acidity`, `sulphates`) via tree importances and permutation-importance fallbacks.
- **Statistical Data Quality & Outlier Detection:** Built a configurable Tukey IQR (`1.5 * IQR`) outlier detection engine (`detect_tukey_outliers`) that diagnoses feature-level anomalies across 11 physicochemical dimensions and filters multi-feature extremes (`>= 3` flagged attributes) without discarding valid domain variance.
- **Testing & Reproducibility:** Authored 8 automated `pytest` unit and integration tests (`tests/test_wine_quality.py`) validating dataset schemas, quartile/IQR bounds, model convergence, and headless `matplotlib`/`seaborn` chart generation alongside a fully executed 16-cell Jupyter walkthrough (`game-of-wines.ipynb`).

---

## 3. Step-by-Step Walkthrough: What Was Done & Why

Here is every step taken to build `predict-wine-quality`, the rationale behind each technical choice, and the issues caught along the way.

### Step 1: Environment Audit & Dependency Setup (`requirements.txt`, `seaborn`)

- **What was done:** Inspected the active Python 3.14 environment (`python --version`, `pip list`), confirmed `numpy`, `pandas`, `matplotlib`, `scikit-learn`, `scipy`, `jupyter`, `nbformat`, `nbclient`, and `pytest` were present, installed `seaborn` (`0.13.2`), and documented dependencies in `requirements.txt`.
- **Why:** The tutorial relies heavily on `seaborn` (`heatmap`, `JointGrid`, `barplot`). Furthermore, modern `seaborn 0.13+` deprecated/removed older 2017 APIs used in the original tutorial (`size=6` in `JointGrid` and `sns.distplot`), so knowing the exact installed version allowed us to modernize the plotting calls cleanly rather than failing with `AttributeError` or `FutureWarning`.

### Step 2: Acquiring & Validating the UCI Datasets (`data/`)

- **What was done:** Created `data/` and downloaded the official UCI Machine Learning Repository files: `winequality-red.csv` (1,599 rows × 12 columns), `winequality-white.csv` (4,898 rows × 12 columns), and `winequality.names`. Verified delimiter parsing (`sep=";"`), column names, and missing-value counts (`0` missing values in both files).
- **Why:** The tutorial uses the UCI _Vinho Verde_ datasets rather than `sklearn.datasets.load_wine()` (which is a completely different 178-sample grape-cultivar dataset). Downloading both red and white files directly from UCI ensured exact schema alignment and enabled red vs. white comparison and combined modeling.

### Step 3: Building the Visualization Module (`visuals.py`)

- **What was done:** Created `visuals.py` implementing:
  - `distribution(data, "quality")` — supports the exact tutorial call signature (`vs.distribution(data, "quality")`), color-codes Insipid (`<5`), Average (`5–6`), and Good (`>=7`) ratings with exact count labels, and also handles continuous/log-transformed feature lists with KDE, mean, median, and skewness annotations.
  - `scatter_matrix_plot`, `correlation_heatmap`, `joint_regression_plot`, `quality_barplot`, `plot_model_comparison`, and `plot_feature_importance`.
- **Why:**
  - The tutorial calls `vs.distribution(data, "quality")` from a `visuals` helper module. Providing `visuals.py` keeps the notebook faithful to the tutorial while eliminating duplicate plotting boilerplate across the notebook, CLI script, and tests.
  - Updated `JointGrid` to use `height=` and `sns.histplot(..., kde=True)` instead of removed `sns.distplot`, and passed `hue="quality", legend=False` to `sns.barplot` to avoid `seaborn 0.13+` deprecation warnings.
  - Centralized figure saving and closing in `_finalize_figure(..., show=False)` so headless CLI runs and tests never leak open `matplotlib` figures in memory or block on GUI windows.

### Step 4: Building Core Data, Outlier & ML Logic (`wine_quality.py`)

- **What was done:** Implemented the full analytical and predictive engine in `wine_quality.py`:
  1. **Unified Data Loader (`load_wine_data`)**: Supports `"red"`, `"white"`, and `"combined"` (adding a `wine_type` indicator) uniformly through a config mapping (`DATASET_FILES`).
  2. **Quality Tier Analysis (`summarize_quality_tiers`)**: Computes exact counts/percentages for Good (`>=7`), Average (`5–6`), and Insipid (`<5`) wines.
  3. **Tukey IQR Outlier Engine (`detect_tukey_outliers`, `remove_outliers`)**: Computes $Q_1$, $Q_3$, $\text{IQR} = Q_3 - Q_1$, and $1.5 \cdot \text{IQR}$ fences per feature, returning a structured `OutlierReport`. Filters rows flagged across `>= min_feature_count` features (default `3`), removing `33` red wines (leaving `1,566`) and `14` white wines (leaving `4,884`).
  4. **Leak-Free ML Pipelines (`build_model_pipelines`, `evaluate_models`)**: Builds 5 `Pipeline` models (`Logistic Regression`, `Decision Tree`, `Random Forest`, `Gradient Boosting`, `SVM (RBF)`), runs stratified 5-fold CV and held-out stratified test evaluation, and extracts feature importances.
  5. **Inference Helper (`predict_wine_samples`)**: Accepts a DataFrame or list of feature dictionaries, validates required columns, and returns predicted labels and probabilities.
- **Why (including key engineering fixes caught during testing):**
  - **Why filter multi-feature outliers (`>= 3` features) instead of single-feature outliers?** Across 11 chemical measurements, dropping every wine with even one Tukey outlier removes hundreds of normal wines (e.g., 155 wines exceed the upper `residual sugar` fence alone in red wine). Filtering only rows extreme across 3+ features removes genuinely anomalous records without starving the classifier.
  - **Why `Pipeline` with `StandardScaler`?** Linear and kernel methods (`Logistic Regression`, `SVM`) are sensitive to feature scale (`total sulfur dioxide` ranges up to hundreds while `chlorides` is around `0.08`). Putting `StandardScaler` inside each `Pipeline` ensures scaling parameters are fit only on each training fold during CV.
  - **Why `CalibratedClassifierCV(SVC(...), ensemble=False)` and `balanced_subsample`?** During the first `pytest` and CLI verification run, scikit-learn 1.9 emitted a `FutureWarning` on `SVC(probability=True)`, AND we observed a boundary inconsistency where `SVC` predicted `Good (>=7)` while its Platt-scaled probability was `0.4703` (`< 0.50`). Switching to `CalibratedClassifierCV(..., ensemble=False)` eliminated all warnings and aligned predicted classes with calibrated probabilities. Adding `class_weight="balanced_subsample"` to `RandomForestClassifier` boosted red-wine minority-class recall (`0.3810 -> 0.5476`) and test F1 (`0.5333 -> 0.6571`, `0.9236` accuracy, `0.9293` ROC-AUC).
  - **Why add `permutation_importance` fallback?** Tree models expose `feature_importances_` and linear models expose `coef_`, whereas kernel `SVC` / `CalibratedClassifierCV` do not. Adding a `permutation_importance` fallback ensures feature attribution never silently returns `None` regardless of which model wins.

### Step 5: Creating & Executing the Interactive Notebook (`game-of-wines.ipynb`)

- **What was done:** Built `game-of-wines.ipynb` programmatically with `nbformat` and executed all cells end-to-end against a live Python 3 kernel using `nbclient`.
- **Why:** Rather than leaving an unexecuted skeleton notebook, executing it with `nbclient` embeds all rendered tables, correlation heatmaps, `JointGrid` regression plots, Tukey outlier inspections, and ML benchmark outputs directly in the `.ipynb` file—and verified that **all 16/16 code cells** executed cleanly with **0 errors** and **0 stderr warnings**.

### Step 6: Adding the Reproducible CLI Runner (`run_analysis.py`) & Docs (`README.md`)

- **What was done:** Wrote `run_analysis.py` using `argparse` and `matplotlib.use("Agg")`, running the full EDA, correlation ranking, Tukey summary, 5-model evaluation, feature importance ranking, sample predictions, and PNG export (`outputs/figures/*.png`). Created `README.md` with setup and usage instructions.
- **Why:** Notebooks are great for interactive storytelling, while AI engineering workflows require deterministic, scriptable CLI entry points that can run headless in CI/CD or scheduled pipelines and save reproducible visual artifacts.

### Step 7: Automated Testing & End-to-End Verification (`tests/test_wine_quality.py`)

- **What was done:**
  - Created `tests/test_wine_quality.py` covering dataset shapes/schemas, quality tier math, synthetic Tukey IQR calculations, full ML training/prediction sanity checks, and `visuals.py` figure generation.
  - Ran `python -m pytest d:\MLprojects\predict-wine-quality\tests -v` (**8 passed**, 0 warnings with `-W error`).
  - Ran `python run_analysis.py --wine red` (verified all 8 exported PNG figures visually) and `python run_analysis.py --wine white --no-plots` (exit code 0, 0 warnings).
  - Re-executed and validated `game-of-wines.ipynb` after the final `wine_quality.py` edit (`16/16` cells executed, `0` errors, `0` stderr streams).
- **Why:** Automated verification after every final edit guarantees that the notebook, CLI runner, visualization helper, and ML pipeline remain synchronized, warning-free, and reproducible from a clean run.
