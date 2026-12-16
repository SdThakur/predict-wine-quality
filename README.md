# Predict Wine Quality (`game-of-wines`)

Exploratory data analysis, wine chemistry feature exploration, Tukey IQR outlier detection, and scikit-learn wine quality prediction built around the tutorial **"How to Use Data Science to Understand What Makes Wine Taste Good"** and the UCI **Vinho Verde** Wine Quality datasets.

## Project Structure

```text
predict-wine-quality/
├── data/
│   ├── winequality-red.csv       # UCI Vinho Verde red wine samples (semicolon-delimited)
│   ├── winequality-white.csv     # UCI Vinho Verde white wine samples (semicolon-delimited)
│   └── winequality.names         # UCI dataset documentation & citation
├── tests/
│   └── test_wine_quality.py      # Unit & integration tests
├── game-of-wines.ipynb           # Complete executed tutorial + ML prediction notebook
├── visuals.py                    # Reusable distribution, correlation, joint, and model plots
├── wine_quality.py               # Data loading, quality tier summary, Tukey IQR & ML pipeline
├── run_analysis.py               # End-to-end CLI script saving EDA & model charts
├── requirements.txt              # Python dependencies
└── README.md
```

## Setup

Install dependencies if needed:

```bash
pip install -r requirements.txt
```

## Usage

### 1. Interactive Jupyter Notebook

Launch Jupyter in the project directory and open `game-of-wines.ipynb`:

```bash
jupyter notebook game-of-wines.ipynb
```

The notebook covers:

- Loading and inspecting `data/winequality-red.csv` and `data/winequality-white.csv`
- Preliminary quality tier analysis (`>= 7` Good, `5–6` Average, `< 5` Insipid)
- `vs.distribution(data, "quality")` target distribution plot
- Wine chemistry domain guide for all 11 physicochemical features
- Scatter matrix, Pearson correlation heatmap, `JointGrid` regression plots (`pH` vs. `fixed acidity`, `fixed acidity` vs. `citric acid`), and quality bar plots (`volatile acidity`, `alcohol`, `sulphates`)
- Tukey IQR (`1.5 * IQR`) outlier detection and multi-feature outlier filtering
- Machine learning classification to predict good wines (`quality >= 7`) and inspect top chemical drivers

### 2. CLI Pipeline Runner

Run the full EDA, outlier report, classifier benchmark, sample predictions, and figure export (`outputs/figures/`):

```bash
python run_analysis.py --wine red
```

Options:

- `--wine {red,white,combined}` — choose dataset variant
- `--target-mode {binary,tiers}` — binary (`>= 7` vs `< 7`) or 3-tier (`< 5`, `5–6`, `>= 7`)
- `--min-outlier-features 3` — minimum feature outlier flags needed to drop a row
- `--output-dir outputs/figures` — figure output folder
- `--no-plots` — print textual reports without writing PNG files

### 3. Tests

```bash
pytest tests -v
```

## Notes & Caveats

- Tukey outlier fences are computed on the full dataset before the train/test split. This step is unsupervised (labels are not used), but a stricter setup would fit the fences on the training split only.
- The red-wine test set has only 42 positive (`>= 7`) wines, so single-split F1 (0.657) is noisy; the 5-fold CV F1 (0.622 ± 0.052) is the more reliable estimate.
