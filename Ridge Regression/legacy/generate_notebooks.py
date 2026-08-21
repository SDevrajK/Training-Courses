"""
Generate Jupyter notebooks from the Ridge Regression Tutorial scripts.
Converts each .py lesson into a .ipynb with inline theory snippets,
math notation, and references to the full theory docs.
"""

import json
import os
import re
import nbformat as nbf

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DOCS_DIR = os.path.join(BASE_DIR, 'docs')
FIGURES_DIR = os.path.join(BASE_DIR, 'figures')
UTILS_DIR = os.path.join(BASE_DIR, 'utils')

os.makedirs(FIGURES_DIR, exist_ok=True)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def md(source):
    """Return a markdown cell."""
    return nbf.v4.new_markdown_cell(source)


def code(source):
    """Return a code cell."""
    cell = nbf.v4.new_code_cell(source)
    return cell


def md_theory(title, body, theory_ref):
    """Build a markdown cell with a theory snippet and a reference to the full doc."""
    return md(f"""## {title}

{body}

> **Full mathematical background:** See [`{theory_ref}`]({theory_ref}) for the complete derivation, including matrix algebra and advanced details.
""")


def new_notebook():
    nb = nbf.v4.new_notebook()
    nb.metadata = {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3"
        },
        "language_info": {
            "name": "python",
            "version": "3.10.0"
        }
    }
    return nb


def save_notebook(nb, filename):
    path = os.path.join(BASE_DIR, filename)
    with open(path, 'w', encoding='utf-8') as f:
        nbf.write(nb, f)
    print(f"  ✓ Saved: {path}")


def setup_cell_imports():
    return code(r"""import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import sys
sys.path.append('..')
from utils.plotting_config import set_plot_style
from utils.data_generators import *
from utils.stats_utils import *

set_plot_style()
np.random.seed(42)""")


# ===========================================================================
# 00_setup.ipynb
# ===========================================================================

def make_00_setup():
    nb = new_notebook()

    cells = []

    cells.append(md(r"""# Setup and Environment Verification

Run this notebook **before** starting Lesson 1 to verify your Python environment has all necessary packages.

**What this checks:**
- Python version (≥ 3.8)
- Required packages (numpy, scipy, sklearn, matplotlib, seaborn, pandas)
- Data loading (sklearn datasets)
- Visualization backend
- Tutorial utility imports
- Ridge regression functionality

> **Prerequisites:** See [`docs/00_PREREQUISITES.md`](docs/00_PREREQUISITES.md) for a review of the matrix algebra and calculus needed for this tutorial series.
"""))

    cells.append(code(r"""import sys
import importlib"""))

    cells.append(code(r"""# ---------------------------------------------------------------------------
# 1. Check Python version
# ---------------------------------------------------------------------------
import sys
print("=" * 70)
print("1. Checking Python Version")
print("=" * 70)
version = sys.version_info
print(f"Python version: {version.major}.{version.minor}.{version.micro}")
if version.major >= 3 and version.minor >= 8:
    print("✓ Python version OK (≥3.8)")
else:
    print("✗ Python version too old (need ≥3.8)")"""))

    cells.append(code(r"""# ---------------------------------------------------------------------------
# 2. Check required packages
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("2. Checking Required Packages")
print("=" * 70)

required_packages = {
    'numpy': '1.21.0',
    'scipy': '1.7.0',
    'sklearn': '1.0.0',
    'matplotlib': '3.4.0',
    'seaborn': '0.11.0',
    'pandas': '1.3.0'
}

all_ok = True
for package, min_version in required_packages.items():
    try:
        if package == 'sklearn':
            mod = importlib.import_module('sklearn')
        else:
            mod = importlib.import_module(package)
        version = mod.__version__
        print(f"✓ {package:15s} {version:10s} (required: {min_version})")
    except ImportError:
        print(f"✗ {package:15s} NOT INSTALLED")
        all_ok = False"""))

    cells.append(code(r"""# ---------------------------------------------------------------------------
# 3. Test data loading
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("3. Testing Data Loading")
print("=" * 70)

try:
    from sklearn.datasets import load_diabetes, load_wine, make_regression
    X, y = load_diabetes(return_X_y=True)
    print(f"✓ Diabetes dataset loaded: {X.shape}")
    X, y = load_wine(return_X_y=True)
    print(f"✓ Wine dataset loaded: {X.shape}")
    X, y = make_regression(n_samples=100, n_features=20, random_state=42)
    print(f"✓ Synthetic data generated: {X.shape}")
except Exception as e:
    print(f"✗ Error loading data: {e}")"""))

    cells.append(code(r"""# ---------------------------------------------------------------------------
# 4. Test visualization
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("4. Testing Visualization")
print("=" * 70)

try:
    import matplotlib
    fig, ax = plt.subplots()
    ax.plot([1, 2, 3], [1, 2, 3])
    plt.close(fig)
    print(f"✓ Matplotlib backend: {matplotlib.get_backend()}")
    print("✓ Visualization working correctly")
except Exception as e:
    print(f"✗ Visualization error: {e}")"""))

    cells.append(code(r"""# ---------------------------------------------------------------------------
# 5. Test tutorial utilities
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("5. Testing Tutorial Utilities")
print("=" * 70)

try:
    from utils.plotting_config import set_plot_style
    from utils.data_generators import generate_high_dimensional_data
    from utils.stats_utils import bootstrap_coefficients
    print("✓ All utility modules imported successfully")
    set_plot_style()
    print("✓ Plotting style configured")
except Exception as e:
    print(f"✗ Error importing utilities: {e}")"""))

    cells.append(code(r"""# ---------------------------------------------------------------------------
# 6. Test ridge regression
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("6. Testing Ridge Regression")
print("=" * 70)

try:
    from sklearn.linear_model import Ridge, RidgeCV
    from sklearn.datasets import make_regression
    from sklearn.preprocessing import StandardScaler
    
    X, y = make_regression(n_samples=100, n_features=20, random_state=42)
    X = StandardScaler().fit_transform(X)
    
    ridge = Ridge(alpha=1.0)
    ridge.fit(X, y)
    predictions = ridge.predict(X[:10])
    print(f"✓ Ridge regression works (coefficient shape: {ridge.coef_.shape})")
    
    ridge_cv = RidgeCV(alphas=[0.1, 1.0, 10.0], cv=5)
    ridge_cv.fit(X, y)
    print(f"✓ RidgeCV works (optimal α: {ridge_cv.alpha_})")
except Exception as e:
    print(f"✗ Ridge regression error: {e}")"""))

    cells.append(md(r"""## Setup Complete

If all checks passed, your environment is ready. Proceed to **Lesson 1**.

If any checks failed:
```bash
pip install -r requirements.txt
```"""))

    nb.cells = cells
    return nb


# ===========================================================================
# 01_ols_vs_ridge_high_dimensional.ipynb
# ===========================================================================

def make_01_ols_vs_ridge():
    nb = new_notebook()
    cells = []

    cells.append(md(r"""# Lesson 1: OLS vs Ridge — The High-Dimensional Data Problem

**Learning Objectives:**
- Understand when OLS regression fails (multicollinearity, $p \gg n$)
- Learn why ridge regression solves these problems
- Visualize coefficient instability in OLS vs stability in Ridge
- Recognize the bias–variance tradeoff

**Estimated time:** 2–3 hours

> **Full theory:** See [`docs/01_THEORY.md`](docs/01_THEORY.md) for the complete derivation.
> **Prerequisites:** See [`docs/00_PREREQUISITES.md`](docs/00_PREREQUISITES.md) for matrix algebra review.
"""))

    cells.append(md_theory(
        r"The Problem: High-Dimensional Data ($p \gg n$)",
        r"""In many real-world scenarios (genomics, neuroimaging, EEG), we have more features than samples ($p \gg n$).
OLS regression fails here because the Gram matrix $X^T X$ becomes **singular** or **ill-conditioned** — it has
small eigenvalues, so its inverse amplifies noise drastically. Ridge regression fixes this by adding a small
penalty $\alpha I$ to the diagonal of $X^T X$, making it invertible and stable.

$$\hat{\beta}_{\text{OLS}} = (X^T X)^{-1} X^T y \quad\text{vs}\quad \hat{\beta}_{\text{Ridge}} = (X^T X + \alpha I)^{-1} X^T y$$""",
        "docs/01_THEORY.md"
    ))

    # Imports
    cells.append(code(r"""import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import Ridge, RidgeCV, LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
import sys
sys.path.append('..')
os.makedirs('figures', exist_ok=True)
from utils.plotting_config import set_plot_style, get_figure_size, get_colorblind_palette

set_plot_style()
np.random.seed(42)"""))

    # Config
    cells.append(code(r"""# Configuration: p >> n scenario with high multicollinearity
N_SAMPLES = 80             # Number of observations
N_FEATURES = 500           # Number of features (p >> n)
N_LATENT = 5               # True underlying factors generating the data
NOISE_STD = 2.0            # Noise standard deviation
CORRELATION_STRENGTH = 0.8  # Inter-feature correlation within each factor group
TEST_SIZE = 0.3
N_BOOTSTRAP_COEFS = 100"""))

    cells.append(md_theory(
        "Step 1: Generating High-Dimensional Data with Multicollinearity",
        r"""We create a synthetic dataset where 500 features arise from only 5 underlying latent factors.
Each factor generates ~100 moderately-to-highly correlated observed features ($\rho = 0.8$). This simulates
the extreme multicollinearity found in neuroscience data (e.g., many EEG channels measuring the
same underlying neural sources). The $p \gg n$ ratio (500 features vs 80 samples) ensures
OLS will be unstable while ridge succeeds.""",
        "docs/01_THEORY.md"
    ))

    cells.append(code(r"""print("=" * 70)
print("LESSON 1: OLS vs Ridge - The High-Dimensional Data Problem")
print("=" * 70)

# Generate data from latent factors: few true sources, many noisy measurements of each
np.random.seed(42)
n_copies_per_factor = N_FEATURES // N_LATENT
X_latent = np.random.randn(N_SAMPLES, N_LATENT)
true_beta = np.random.randn(N_LATENT) * 3
y = X_latent @ true_beta + np.random.randn(N_SAMPLES) * NOISE_STD

X = np.zeros((N_SAMPLES, N_FEATURES))
for factor_idx in range(N_LATENT):
    for copy_idx in range(n_copies_per_factor):
        col = factor_idx * n_copies_per_factor + copy_idx
        if col < N_FEATURES:
            X[:, col] = (X_latent[:, factor_idx] * CORRELATION_STRENGTH
                         + np.random.randn(N_SAMPLES) * (1 - CORRELATION_STRENGTH))

# Standardize features (critical for ridge regression interpretation)
scaler = StandardScaler()
X = scaler.fit_transform(X)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=TEST_SIZE, random_state=42
)

print(f"Data: {X.shape}")
print(f"  Training: {X_train.shape}  Testing: {X_test.shape}")
print(f"  {N_LATENT} latent factors generating {N_FEATURES} observed features")"""))

    cells.append(md_theory(
        "Step 2: Visualizing Multicollinearity",
        r"""Multicollinearity means features are highly correlated. In the $X^T X$ matrix, this produces
very small eigenvalues, making the inverse $(X^T X)^{-1}$ explode. The heatmap below shows
correlations among the first 30 features — strong block structure indicates correlated feature groups.""",
        "docs/01_THEORY.md"
    ))

    cells.append(code(r"""n_show = 30
corr_matrix = np.corrcoef(X_train[:, :n_show].T)

fig, ax = plt.subplots(figsize=get_figure_size('square'))
im = ax.imshow(np.abs(corr_matrix), cmap='YlOrRd', vmin=0, vmax=1)
ax.set_title('Feature Correlation Matrix (first 30 features)\nShowing High Multicollinearity',
             fontsize=14, fontweight='bold', pad=15)
ax.set_xlabel('Feature index', fontweight='bold')
ax.set_ylabel('Feature index', fontweight='bold')
plt.colorbar(im, ax=ax, label='|Correlation|')
fig.tight_layout()
fig.savefig('figures/01_multicollinearity_heatmap.png', dpi=300, bbox_inches='tight')
plt.show()
print(f"  ✓ Saved: figures/01_multicollinearity_heatmap.png")"""))

    cells.append(code(r"""# Correlation statistics
upper_triangle = np.triu(corr_matrix, k=1)
non_zero_corrs = upper_triangle[upper_triangle != 0]
print(f"\nCorrelation Statistics (first {n_show} features):")
print(f"  Mean |r|: {np.mean(np.abs(non_zero_corrs)):.3f}")
print(f"  Max |r|:  {np.max(np.abs(non_zero_corrs)):.3f}")"""))

    cells.append(md_theory(
        "Step 3: Fitting OLS vs Ridge",
        r"""We fit both models on the same data. **Key expectation:** OLS will have low training error but high
test error (overfitting). Ridge will trade slightly higher training error for much better test performance.
The ratio $\text{MSE}_{\text{OLS}} / \text{MSE}_{\text{Ridge}}$ quantifies the improvement.""",
        "docs/01_THEORY.md"
    ))

    cells.append(code(r"""# Fit OLS
print("\nFitting OLS regression...")
ols_model = LinearRegression()
ols_model.fit(X_train, y_train)
y_pred_ols = ols_model.predict(X_test)
mse_ols = mean_squared_error(y_test, y_pred_ols)
r2_ols = r2_score(y_test, y_pred_ols)

# Fit Ridge with cross-validated alpha selection
# RidgeCV tries many alpha values using k-fold CV and picks the best one
print("Fitting Ridge regression with automatic alpha selection (RidgeCV)...")
ridge_cv = RidgeCV(alphas=np.logspace(-1, 3, 50), cv=5)
ridge_cv.fit(X_train, y_train)
optimal_alpha = ridge_cv.alpha_
y_pred_ridge = ridge_cv.predict(X_test)
mse_ridge = mean_squared_error(y_test, y_pred_ridge)
r2_ridge = r2_score(y_test, y_pred_ridge)

print(f"\nPerformance Comparison:")
print(f"  OLS   — MSE: {mse_ols:.3f},  R²: {r2_ols:.3f}")
print(f"  Ridge — MSE: {mse_ridge:.3f},  R²: {r2_ridge:.3f}")
print(f"  (RidgeCV selected optimal α = {optimal_alpha:.2f})")
improvement = (1 - mse_ridge / mse_ols) * 100
if improvement > 0:
    print(f"  Ridge is {improvement:.1f}% better on test set")
else:
    print(f"  OLS is {(-improvement):.1f}% better on test set")"""))

    cells.append(md_theory(
        "Step 4: Comparing Predictions",
        r"""Scatter plots of predicted vs actual values. The diagonal line marks perfect prediction.
Points closer to the line indicate better generalization. Ridge predictions should cluster
more tightly around the diagonal.""",
        "docs/01_THEORY.md"
    ))

    cells.append(code(r"""fig, axes = plt.subplots(1, 2, figsize=get_figure_size('wide'))

axes[0].scatter(y_test, y_pred_ols, alpha=0.6, s=50, color='#EE7733', edgecolors='black', linewidth=0.5)
lims = [min(y_test.min(), y_pred_ols.min()), max(y_test.max(), y_pred_ols.max())]
axes[0].plot(lims, lims, 'k--', alpha=0.5, linewidth=2)
axes[0].set_xlabel('Actual', fontweight='bold')
axes[0].set_ylabel('Predicted', fontweight='bold')
axes[0].set_title(f'OLS Predictions (Test R² = {r2_ols:.3f})', fontweight='bold', fontsize=12)
axes[0].grid(True, alpha=0.3)
axes[0].set_aspect('equal', adjustable='box')

axes[1].scatter(y_test, y_pred_ridge, alpha=0.6, s=50, color='#0077BB', edgecolors='black', linewidth=0.5)
axes[1].plot(lims, lims, 'k--', alpha=0.5, linewidth=2)
axes[1].set_xlabel('Actual', fontweight='bold')
axes[1].set_ylabel('Predicted', fontweight='bold')
axes[1].set_title(f'Ridge Predictions (Test R² = {r2_ridge:.3f})', fontweight='bold', fontsize=12)
axes[1].grid(True, alpha=0.3)
axes[1].set_aspect('equal', adjustable='box')

fig.suptitle('OLS vs Ridge: Prediction Accuracy on Test Set', fontsize=14, fontweight='bold', y=1.00)
fig.tight_layout()
fig.savefig('figures/01_predictions_comparison.png', dpi=300, bbox_inches='tight')
plt.show()
print("  ✓ Saved: figures/01_predictions_comparison.png")"""))

    cells.append(md_theory(
        "Step 5: Coefficient Instability — The Core Insight",
        r"""This is the **key demonstration**. We refit both models on 100 bootstrap samples (resampling with
replacement) and plot the coefficient values across refits. OLS coefficients will swing wildly;
Ridge coefficients will stay stable. The ratio of their standard deviations quantifies the stability gain.

**Why?** Ridge's $\alpha I$ shift ensures all eigenvalues of $X^T X + \alpha I$ are at least $\alpha$, bounding
the inverse and preventing small data changes from being amplified into large coefficient swings.""",
        "docs/01_THEORY.md"
    ))

    cells.append(code(r"""print(f"\nRefitting models on {N_BOOTSTRAP_COEFS} bootstrap samples...")
n_samples = X_train.shape[0]
ols_coefs = np.zeros((N_BOOTSTRAP_COEFS, N_FEATURES))
ridge_coefs = np.zeros((N_BOOTSTRAP_COEFS, N_FEATURES))

for i in range(N_BOOTSTRAP_COEFS):
    indices = np.random.choice(n_samples, size=n_samples, replace=True)
    X_boot, y_boot = X_train[indices], y_train[indices]
    ols_boot = LinearRegression().fit(X_boot, y_boot)
    ols_coefs[i, :] = ols_boot.coef_
    ridge_boot = Ridge(alpha=optimal_alpha).fit(X_boot, y_boot)
    ridge_coefs[i, :] = ridge_boot.coef_
    if (i + 1) % 20 == 0:
        print(f"  Completed {i + 1}/{N_BOOTSTRAP_COEFS}")

ols_std = np.std(ols_coefs, axis=0)
ridge_std = np.std(ridge_coefs, axis=0)
print(f"\nStability ratio: Ridge is {np.mean(ols_std) / np.mean(ridge_std):.1f}x more stable!")"""))

    cells.append(code(r"""n_show = 50
fig, axes = plt.subplots(1, 2, figsize=get_figure_size('wide'))

for i in range(n_show):
    axes[0].plot(ols_coefs[:, i], alpha=0.1, color='#EE7733')
axes[0].plot(np.mean(ols_coefs[:, :n_show], axis=0), linewidth=3, color='#EE7733', label='Mean')
axes[0].set_xlabel('Bootstrap Sample', fontweight='bold')
axes[0].set_ylabel('Coefficient Value', fontweight='bold')
axes[0].set_title(f'OLS: High Variability (first {n_show} features)', fontweight='bold', fontsize=12)
axes[0].grid(True, alpha=0.3)
axes[0].legend()

for i in range(n_show):
    axes[1].plot(ridge_coefs[:, i], alpha=0.1, color='#0077BB')
axes[1].plot(np.mean(ridge_coefs[:, :n_show], axis=0), linewidth=3, color='#0077BB', label='Mean')
axes[1].set_xlabel('Bootstrap Sample', fontweight='bold')
axes[1].set_ylabel('Coefficient Value', fontweight='bold')
axes[1].set_title(f'Ridge: Low Variability (first {n_show} features)', fontweight='bold', fontsize=12)
axes[1].grid(True, alpha=0.3)
axes[1].legend()
axes[1].set_ylim(axes[0].get_ylim())

fig.suptitle('Coefficient Stability Across Bootstrap Samples: OLS vs Ridge', fontsize=14, fontweight='bold', y=1.00)
fig.tight_layout()
fig.savefig('figures/01_coefficient_stability.png', dpi=300, bbox_inches='tight')
plt.show()
print("  ✓ Saved: figures/01_coefficient_stability.png")"""))

    cells.append(md_theory(
        "Step 6: Comparing Coefficient Magnitudes",
        r"""Ridge coefficients are systematically smaller than OLS because the L2 penalty $\alpha \|\beta\|^2$
explicitly penalizes large values. This shrinkage is the mechanism that provides stability.
The histogram, scatter plot, and log-scale distribution all tell the same story.""",
        "docs/01_THEORY.md"
    ))

    cells.append(code(r"""fig, axes = plt.subplots(2, 2, figsize=get_figure_size('default'))

# Histogram
axes[0, 0].hist(np.abs(ols_model.coef_), bins=30, alpha=0.7, color='#EE7733', edgecolor='black', label='OLS')
axes[0, 0].hist(np.abs(ridge_cv.coef_), bins=30, alpha=0.7, color='#0077BB', edgecolor='black', label='Ridge')
axes[0, 0].set_xlabel('|Coefficient|', fontweight='bold')
axes[0, 0].set_ylabel('Frequency', fontweight='bold')
axes[0, 0].set_title('Distribution of Coefficient Magnitudes', fontweight='bold')
axes[0, 0].legend()
axes[0, 0].grid(True, alpha=0.3, axis='y')

# Scatter
axes[0, 1].scatter(ols_model.coef_, ridge_cv.coef_, alpha=0.5, s=30, color='#009988', edgecolors='black', linewidth=0.5)
lims = [min(ols_model.coef_.min(), ridge_cv.coef_.min()), max(ols_model.coef_.max(), ridge_cv.coef_.max())]
axes[0, 1].plot(lims, lims, 'k--', alpha=0.5, linewidth=2, label='OLS = Ridge')
axes[0, 1].set_xlabel('OLS Coefficient', fontweight='bold')
axes[0, 1].set_ylabel('Ridge Coefficient', fontweight='bold')
axes[0, 1].set_title('Coefficient Comparison', fontweight='bold')
axes[0, 1].grid(True, alpha=0.3)
axes[0, 1].legend()

# First 50 features
feature_indices = np.arange(50)
axes[1, 0].plot(feature_indices, np.abs(ols_model.coef_[:50]), 'o-', color='#EE7733', label='OLS', linewidth=2, markersize=5)
axes[1, 0].plot(feature_indices, np.abs(ridge_cv.coef_[:50]), 's-', color='#0077BB', label='Ridge', linewidth=2, markersize=5)
axes[1, 0].set_xlabel('Feature Index', fontweight='bold')
axes[1, 0].set_ylabel('|Coefficient|', fontweight='bold')
axes[1, 0].set_title('Magnitudes (first 50 features)', fontweight='bold')
axes[1, 0].grid(True, alpha=0.3)
axes[1, 0].legend()

# Log-scale histogram
bins = np.logspace(np.log10(1e-5), np.log10(np.max(np.abs(ols_model.coef_))), 15)
axes[1, 1].hist(np.abs(ols_model.coef_), bins=bins, alpha=0.7, color='#EE7733', edgecolor='black', label='OLS')
axes[1, 1].hist(np.abs(ridge_cv.coef_), bins=bins, alpha=0.7, color='#0077BB', edgecolor='black', label='Ridge')
axes[1, 1].set_xscale('log')
axes[1, 1].set_xlabel('|Coefficient| (log scale)', fontweight='bold')
axes[1, 1].set_ylabel('Frequency', fontweight='bold')
axes[1, 1].set_title('Log-Scale Distribution', fontweight='bold')
axes[1, 1].legend()
axes[1, 1].grid(True, alpha=0.3, axis='y')

fig.suptitle('OLS vs Ridge: Coefficient Magnitude Comparison', fontsize=14, fontweight='bold', y=1.00)
fig.tight_layout()
fig.savefig('figures/01_coefficient_magnitudes.png', dpi=300, bbox_inches='tight')
plt.show()
print("  ✓ Saved: figures/01_coefficient_magnitudes.png")"""))

    cells.append(md(r"""## Key Takeaways

1. **THE PROBLEM:** When $p \gg n$, OLS coefficients become unstable — small data changes → huge coefficient swings.
2. **THE SOLUTION:** Ridge adds $\alpha \|\beta\|^2$ to the objective, making $(X^T X + \alpha I)^{-1}$ stable.
3. **THE BENEFIT:** Ridge coefficients are much more stable across bootstrap samples (lower variance).
4. **THE TRADE-OFF:** Ridge accepts small bias (shrinkage) in exchange for large variance reduction → better test performance.

**Next:** Lesson 2 explores **how $\alpha$ controls regularization strength**.
"""))

    nb.cells = cells
    return nb


# ===========================================================================
# 02_alpha_parameter_tuning.ipynb
# ===========================================================================

def make_02_alpha_tuning():
    nb = new_notebook()
    cells = []

    cells.append(md(r"""# Lesson 2: The Regularization Parameter $\alpha$

**Learning Objectives:**
- Understand what $\alpha$ controls in ridge regression
- Interpret coefficient path plots — the primary visualization tool
- Visualize how coefficients change with regularization strength
- Quantify the bias–variance tradeoff

**Estimated time:** 2–3 hours

> **Full theory:** See [`docs/02_THEORY.md`](docs/02_THEORY.md) for complete derivations.
"""))

    cells.append(md_theory(
        "The Ridge Regression Family",
        r"""Ridge regression is not a single model — it's a **continuum** parameterized by $\alpha$:

$$\hat{\beta}(\alpha) = (X^T X + \alpha I)^{-1} X^T y, \quad \alpha \in [0, \infty)$$

- $\alpha = 0$: OLS (no regularization)
- $\alpha \to \infty$: all coefficients $\to 0$ (complete shrinkage)
- Intermediate $\alpha$: the sweet spot balancing fit and simplicity

The **coefficient path plot** (coefficient values vs. $\log \alpha$) reveals everything about how regularization affects each feature.""",
        "docs/02_THEORY.md"
    ))

    cells.append(code(r"""import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_diabetes
from sklearn.linear_model import Ridge, RidgeCV
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
import sys
sys.path.append('..')
os.makedirs('figures', exist_ok=True)
from utils.plotting_config import set_plot_style, get_figure_size, plot_coefficient_path
from utils.data_generators import add_noise_controlled

set_plot_style()
np.random.seed(42)

TEST_SIZE = 0.3
ALPHAS = np.logspace(-3, 5, 200)
N_CV_FOLDS = 5"""))

    cells.append(md_theory(
        "Step 1: Load the Diabetes Dataset",
        r"""The Diabetes dataset (442 samples, 10 features) is a classic for demonstrating regularization.
Features include age, sex, BMI, blood pressure, and six serum measurements.
The target is a quantitative measure of disease progression one year after baseline.

This dataset has a favorable $n/p$ ratio (44:1), so overfitting is subtle — but regularization still helps.""",
        "docs/02_THEORY.md"
    ))

    cells.append(code(r"""print("=" * 70)
print("LESSON 2: Understanding the Regularization Parameter (Alpha)")
print("=" * 70)

X, y = load_diabetes(return_X_y=True)
feature_names = ['Age', 'Sex', 'BMI', 'BP', 'TC', 'LDL', 'HDL', 'TCH', 'LTG', 'Glu']

scaler = StandardScaler()
X = scaler.fit_transform(X)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=TEST_SIZE, random_state=42)

print(f"Data: Training {X_train.shape}, Test {X_test.shape}")"""))

    cells.append(md_theory(
        "Step 2: Computing Coefficient Paths",
        r"""For each of 200 $\alpha$ values (log-spaced from $10^{-3}$ to $10^{5}$), we fit Ridge and store the coefficients.
The resulting matrix has shape $(200, 10)$ — one row per $\alpha$, one column per feature.
Smooth, monotonic shrinkage is expected.""",
        "docs/02_THEORY.md"
    ))

    cells.append(code(r"""print(f"\nComputing ridge coefficients for {len(ALPHAS)} alpha values...")
n_features = X_train.shape[1]
coefs = np.zeros((len(ALPHAS), n_features))

for i, alpha in enumerate(ALPHAS):
    ridge = Ridge(alpha=alpha)
    ridge.fit(X_train, y_train)
    coefs[i, :] = ridge.coef_
    if (i + 1) % 50 == 0:
        print(f"  Computed {i + 1}/{len(ALPHAS)}")

print("  ✓ Coefficients computed")"""))

    cells.append(md_theory(
        "Step 3: The Coefficient Path — Primary Visualization",
        r"""This is the **most important plot** for understanding ridge regression.
- **X-axis:** $\log_{10}(\alpha)$ (reversed: regularization increases left to right)
- **Y-axis:** coefficient value
- **Lines:** one per feature

**Key patterns to look for:**
- **Smooth decay:** regularized coefficients shrink monotonically toward zero
- **Line crossings:** indicate multicollinearity (features compete for predictive signal)
- **Flat lines near zero:** features with minimal predictive power
- **Lines that persist to high $\alpha$:** robust, important features""",
        "docs/02_THEORY.md"
    ))

    cells.append(code(r"""fig, ax = plot_coefficient_path(
    ALPHAS, coefs, feature_names=feature_names,
    title='Ridge Coefficient Path: How Coefficients Change with α'
)
fig.savefig('figures/02_coefficient_path.png', dpi=300, bbox_inches='tight')
plt.show()
print("  ✓ Saved: figures/02_coefficient_path.png")"""))

    cells.append(code(r"""# Print coefficient shrinkage
coef_at_ols = coefs[0, :]
coef_at_high = coefs[-1, :]
print(f"\nCoefficients at α ≈ 0 (OLS):")
for i, name in enumerate(feature_names):
    print(f"  {name:30s}: {coef_at_ols[i]:8.4f}")
print(f"\nCoefficients at α = 10^5 (strong regularization):")
for i, name in enumerate(feature_names):
    print(f"  {name:30s}: {coef_at_high[i]:8.6f}")"""))

    cells.append(md_theory(
        "Step 4: Bias–Variance Tradeoff",
        r"""As $\alpha$ increases:
- **Training MSE increases** (model can't fit the data as well — bias increases)
- **Test MSE initially decreases** (less overfitting — variance decreases), then eventually increases (underfitting)

The minimum of the test MSE curve defines the **optimal $\alpha$**. The shape should be a "U" (or valley).
The zoomed plot focuses on the region around the optimum.""",
        "docs/02_THEORY.md"
    ))

    cells.append(code(r"""print("\nComputing MSE across all alpha values...")
train_mse = np.zeros(len(ALPHAS))
test_mse = np.zeros(len(ALPHAS))

for i, alpha in enumerate(ALPHAS):
    ridge = Ridge(alpha=alpha)
    ridge.fit(X_train, y_train)
    train_mse[i] = mean_squared_error(y_train, ridge.predict(X_train))
    test_mse[i] = mean_squared_error(y_test, ridge.predict(X_test))
    if (i + 1) % 50 == 0:
        print(f"  Computed {i + 1}/{len(ALPHAS)}")

optimal_idx = np.argmin(test_mse)
optimal_alpha = ALPHAS[optimal_idx]
print(f"\nOptimal α: {optimal_alpha:.4f}")
print(f"  Training MSE: {train_mse[optimal_idx]:.4f}")
print(f"  Test MSE:     {test_mse[optimal_idx]:.4f}")
print(f"  Overfitting gap: {train_mse[optimal_idx] - test_mse[optimal_idx]:.4f}")"""))

    cells.append(code(r"""fig = plt.figure(figsize=(14, 6))

ax1 = plt.subplot(1, 2, 1)
ax1.plot(ALPHAS, train_mse, 'o-', color='#0077BB', label='Training MSE', linewidth=2.5, markersize=4, alpha=0.7)
ax1.plot(ALPHAS, test_mse, 's-', color='#EE7733', label='Test MSE', linewidth=2.5, markersize=4, alpha=0.7)
ax1.axvline(optimal_alpha, color='green', linestyle='--', linewidth=2, alpha=0.7, label=f'Optimal α={optimal_alpha:.2f}')
ax1.set_xscale('log')
ax1.set_xlabel('Regularization Strength (α)', fontsize=12, fontweight='bold')
ax1.set_ylabel('Mean Squared Error', fontsize=12, fontweight='bold')
ax1.set_title('Full Range', fontsize=12, fontweight='bold', pad=10)
ax1.grid(True, alpha=0.3)
ax1.legend()

ax2 = plt.subplot(1, 2, 2)
zoom_range = (optimal_alpha / 10, optimal_alpha * 10)
zoom_mask = (ALPHAS >= zoom_range[0]) & (ALPHAS <= zoom_range[1])
ax2.plot(ALPHAS[zoom_mask], train_mse[zoom_mask], 'o-', color='#0077BB', label='Training MSE', linewidth=2.5, markersize=5, alpha=0.7)
ax2.plot(ALPHAS[zoom_mask], test_mse[zoom_mask], 's-', color='#EE7733', label='Test MSE', linewidth=2.5, markersize=5, alpha=0.7)
ax2.axvline(optimal_alpha, color='green', linestyle='--', linewidth=2, alpha=0.7, label=f'Optimal α={optimal_alpha:.2f}')
ax2.scatter([optimal_alpha], [test_mse[optimal_idx]], color='green', s=150, zorder=5, marker='*', edgecolors='darkgreen', linewidth=2)
ax2.set_xscale('log')
ax2.set_xlabel('Regularization Strength (α)', fontsize=12, fontweight='bold')
ax2.set_ylabel('Mean Squared Error', fontsize=12, fontweight='bold')
ax2.set_title(f'Zoomed Around Optimum', fontsize=12, fontweight='bold', pad=10)
ax2.grid(True, alpha=0.3)
ax2.legend()

fig.suptitle('Bias-Variance Tradeoff: Training vs Test Error', fontsize=14, fontweight='bold', y=1.00)
fig.tight_layout()
fig.savefig('figures/02_bias_variance_tradeoff.png', dpi=300, bbox_inches='tight')
plt.show()
print("  ✓ Saved: figures/02_bias_variance_tradeoff.png")"""))

    cells.append(md_theory(
        "Step 5: Shrinkage Rates",
        r"""The **shrinkage rate** $d|\beta_j| / d(\log \alpha)$ answers: *"How sensitive is this feature to regularization?"*

- **High peak at low $\alpha$:** feature's coefficient changes rapidly when regularization starts — weaker / competing signal
- **Peak at high $\alpha$:** strong signal that resists shrinkage (e.g., BMI persists to $\alpha \approx 500$)
- **Near-zero rate:** the feature contributes little regardless of regularization""",
        "docs/02_THEORY.md"
    ))

    cells.append(code(r"""fig, axes = plt.subplots(2, 1, figsize=get_figure_size('wide'))
n_features = len(feature_names)
colors = plt.cm.tab10(np.linspace(0, 1, n_features))

# Coefficient magnitude vs alpha
for i, name in enumerate(feature_names):
    axes[0].plot(ALPHAS, np.abs(coefs[:, i]), label=name, linewidth=2.5, alpha=0.8, color=colors[i])
axes[0].set_xscale('log')
axes[0].set_xlabel('Regularization Strength (α)', fontsize=12, fontweight='bold')
axes[0].set_ylabel('|Coefficient|', fontsize=12, fontweight='bold')
axes[0].set_title('Coefficient Magnitude: How Features are Shrunk', fontsize=12, fontweight='bold')
axes[0].grid(True, alpha=0.3)
axes[0].legend(loc='best', ncol=2, framealpha=0.95, fontsize=9)

# Shrinkage rate
d_coef = np.diff(coefs, axis=0) / np.diff(np.log(ALPHAS))[:, np.newaxis]
alphas_mid = np.sqrt(ALPHAS[:-1] * ALPHAS[1:])

for i, name in enumerate(feature_names):
    axes[1].plot(alphas_mid, -d_coef[:, i], label=name, linewidth=2.5, alpha=0.8, color=colors[i])
axes[1].set_xscale('log')
axes[1].set_xlabel('Regularization Strength (α)', fontsize=12, fontweight='bold')
axes[1].set_ylabel('Shrinkage Rate (-d|coef|/d log α)', fontsize=12, fontweight='bold')
axes[1].set_title('How Fast Coefficients Shrink', fontsize=12, fontweight='bold')
axes[1].grid(True, alpha=0.3)
axes[1].legend(loc='best', ncol=2, framealpha=0.95, fontsize=9)

fig.tight_layout()
fig.savefig('figures/02_shrinkage_rates.png', dpi=300, bbox_inches='tight')
plt.show()
print("  ✓ Saved: figures/02_shrinkage_rates.png")"""))

    cells.append(md_theory(
        "Step 6: Predictions at Different $\alpha$ Values",
        r"""We compare predictions at 5 representative $\alpha$ values spanning the full range.
At very low $\alpha$ (close to OLS), predictions are noisy. At the optimal $\alpha$, they're best.
At very high $\alpha$, predictions are overly conservative (shrunken toward the mean).""",
        "docs/02_THEORY.md"
    ))

    cells.append(code(r"""alpha_indices = [0, 50, 100, 150, 199]
alphas_to_plot = ALPHAS[alpha_indices]

fig, axes = plt.subplots(2, 3, figsize=get_figure_size('default'))
axes = axes.flatten()

for plot_idx, alpha_idx in enumerate(alpha_indices):
    ax = axes[plot_idx]
    alpha = ALPHAS[alpha_idx]
    ridge = Ridge(alpha=alpha)
    ridge.fit(X_test, y_test)
    y_pred = ridge.predict(X_test)
    
    ax.scatter(y_test, y_pred, alpha=0.6, s=30, color='#0077BB', edgecolors='black', linewidth=0.5)
    lims = [y_test.min(), y_test.max()]
    ax.plot(lims, lims, 'k--', alpha=0.5, linewidth=2)
    r2 = r2_score(y_test, y_pred)
    ax.set_xlabel('Actual', fontweight='bold', fontsize=10)
    ax.set_ylabel('Predicted', fontweight='bold', fontsize=10)
    ax.set_title(f'α = {alpha:.2e} (R² = {r2:.3f})', fontweight='bold', fontsize=11)
    ax.grid(True, alpha=0.3)
    ax.set_aspect('equal', adjustable='box')

fig.delaxes(axes[5])
fig.suptitle('Predictions at Different Alpha Values', fontsize=14, fontweight='bold', y=1.00)
fig.tight_layout()
fig.savefig('figures/02_predictions_different_alphas.png', dpi=300, bbox_inches='tight')
plt.show()
print("  ✓ Saved: figures/02_predictions_different_alphas.png")"""))

    cells.append(md(r"""## Key Takeaways

1. **The coefficient path plot** is the primary tool for understanding ridge regression.
2. **Shrinkage is selective:** Ridge preserves strong signals while shrinking weak/noisy ones.
3. **$\alpha$ controls the bias–variance tradeoff** — the optimal $\alpha$ minimizes test MSE.
4. **The U-shaped test error curve** reveals the regularization sweet spot.

**Next:** Lesson 3 shows how **cross-validation** systematically finds the optimal $\alpha$ without a separate test set.
"""))

    nb.cells = cells
    return nb


# ===========================================================================
# 03_cross_validation_alpha.ipynb
# ===========================================================================

def make_03_cv():
    nb = new_notebook()
    cells = []

    cells.append(md(r"""# Lesson 3: Cross-Validation for Optimal $\alpha$ Selection

**Learning Objectives:**
- Implement $k$-fold cross-validation for ridge regression
- Use RidgeCV for automated $\alpha$ selection
- Understand time series cross-validation (foundation for EEG)
- Make principled $\alpha$ decisions without manual tuning

**Estimated time:** 2–3 hours

> **Full theory:** See [`docs/03_THEORY.md`](docs/03_THEORY.md) for complete derivations.
"""))

    cells.append(md_theory(
        "Why Cross-Validation?",
        r"""In practice, we don't have a held-out test set available during model development.
Using the test set to choose $\alpha$ would leak information and give an over-optimistic
performance estimate. **Cross-validation (CV)** uses only training data to estimate test
performance, enabling principled model selection.

$$\text{CV}(\alpha) = \frac{1}{K} \sum_{k=1}^{K} \frac{1}{n_k} \|y_k - X_k \hat{\beta}_{-k}(\alpha)\|^2$$

Where $\hat{\beta}_{-k}(\alpha)$ is the ridge solution trained on all folds except fold $k$.""",
        "docs/03_THEORY.md"
    ))

    cells.append(code(r"""import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_wine
from sklearn.linear_model import Ridge, RidgeCV
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, KFold, TimeSeriesSplit
from sklearn.metrics import mean_squared_error, r2_score
import sys
sys.path.append('..')
os.makedirs('figures', exist_ok=True)
from utils.plotting_config import set_plot_style, get_figure_size

set_plot_style()
np.random.seed(42)

TEST_SIZE = 0.3
N_CV_FOLDS = 5
ALPHAS = np.logspace(-2, 4, 100)"""))

    cells.append(code(r"""print("=" * 70)
print("LESSON 3: Cross-Validation for Optimal Alpha Selection")
print("=" * 70)

data = load_wine()
X, y = data.data, data.target.astype(float) * 10 + np.random.randn(len(data.target)) * 0.5

scaler = StandardScaler()
X = scaler.fit_transform(X)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=TEST_SIZE, random_state=42)

print(f"Data: Training {X_train.shape}, Test {X_test.shape}")"""))

    cells.append(md_theory(
        "Step 2: Manual $k$-Fold CV — Understanding the Mechanics",
        r"""We implement $k$-fold CV by hand to show exactly what happens:
1. Split training data into $k=5$ folds
2. For each $\alpha$ candidate, for each fold: train on $k-1$ folds, validate on the held-out fold
3. Average validation MSE across folds → the CV estimate for that $\alpha$
4. Pick $\alpha$ with minimum CV MSE

This is computationally expensive (we fit $k \times n_{\text{alphas}}$ models) but reveals the inner workings.""",
        "docs/03_THEORY.md"
    ))

    cells.append(code(r"""print(f"\nImplementing {N_CV_FOLDS}-fold cross-validation...")
kf = KFold(n_splits=N_CV_FOLDS, shuffle=True, random_state=42)
cv_scores_per_alpha = []

for alpha_idx, alpha in enumerate(ALPHAS):
    fold_scores = []
    for train_idx, val_idx in kf.split(X_train):
        X_fold_train, X_fold_val = X_train[train_idx], X_train[val_idx]
        y_fold_train, y_fold_val = y_train[train_idx], y_train[val_idx]
        ridge = Ridge(alpha=alpha)
        ridge.fit(X_fold_train, y_fold_train)
        fold_scores.append(mean_squared_error(y_fold_val, ridge.predict(X_fold_val)))
    cv_scores_per_alpha.append(fold_scores)
    if (alpha_idx + 1) % 20 == 0:
        print(f"  Completed {alpha_idx + 1}/{len(ALPHAS)} alpha values")

cv_scores_per_alpha = np.array(cv_scores_per_alpha)
cv_means = np.mean(cv_scores_per_alpha, axis=1)
cv_stds = np.std(cv_scores_per_alpha, axis=1)

optimal_idx = np.argmin(cv_means)
optimal_alpha = ALPHAS[optimal_idx]
print(f"\nOptimal α: {optimal_alpha:.4f}")
print(f"  CV MSE: {cv_means[optimal_idx]:.4f} ± {cv_stds[optimal_idx]:.4f}")"""))

    cells.append(md_theory(
        "Step 3: Visualizing CV Results",
        r"""The CV score curve shows mean MSE across folds with $\pm 1$ standard deviation shading.
The minimum marks the optimal $\alpha$. A U-shaped curve indicates the CV is working properly:
- Left (low $\alpha$): overfitting (high CV error)
- Middle: optimal balance
- Right (high $\alpha$): underfitting (high CV error)""",
        "docs/03_THEORY.md"
    ))

    cells.append(code(r"""fig, ax = plt.subplots(figsize=get_figure_size('default'))
ax.fill_between(ALPHAS, cv_means - cv_stds, cv_means + cv_stds,
                alpha=0.2, color='#0077BB', label='±1 Std Dev')
ax.plot(ALPHAS, cv_means, 'o-', color='#0077BB', linewidth=2.5, markersize=5, label='Mean CV MSE')
ax.axvline(optimal_alpha, color='green', linestyle='--', linewidth=2.5, alpha=0.7,
           label=f'Optimal α = {optimal_alpha:.2f}')
ax.set_xscale('log')
ax.set_xlabel('Regularization Strength (α)', fontsize=12, fontweight='bold')
ax.set_ylabel('Cross-Validation MSE', fontsize=12, fontweight='bold')
ax.set_title(f'{N_CV_FOLDS}-Fold CV: Finding Optimal Alpha', fontsize=14, fontweight='bold', pad=15)
ax.grid(True, alpha=0.3)
ax.legend()
fig.tight_layout()
fig.savefig('figures/03_cv_results.png', dpi=300, bbox_inches='tight')
plt.show()
print("  ✓ Saved: figures/03_cv_results.png")"""))

    cells.append(md_theory(
        "Step 4: Automated $\alpha$ Selection with RidgeCV",
        r"""In practice, use `sklearn.linear_model.RidgeCV`. It internally performs $k$-fold CV
over a grid of $\alpha$ values, selects the best one, and retrains on all training data.
This is the recommended workflow for real research.""",
        "docs/03_THEORY.md"
    ))

    cells.append(code(r"""print("\nAutomated alpha selection with RidgeCV...")
ridgecv = RidgeCV(alphas=ALPHAS, cv=N_CV_FOLDS)
ridgecv.fit(X_train, y_train)
print(f"Optimal α selected: {ridgecv.alpha_:.4f}")

train_mse = mean_squared_error(y_train, ridgecv.predict(X_train))
test_mse = mean_squared_error(y_test, ridgecv.predict(X_test))
print(f"  Training MSE: {train_mse:.4f}")
print(f"  Test MSE:     {test_mse:.4f}")"""))

    cells.append(code(r"""# Visualize the final model chosen by RidgeCV
fig, axes = plt.subplots(1, 2, figsize=get_figure_size('wide'))

# Predictions scatter
y_pred = ridgecv.predict(X_test)
axes[0].scatter(y_test, y_pred, alpha=0.6, s=50, color='#0077BB', edgecolors='black', linewidth=0.5)
lims = [min(y_test.min(), y_pred.min()), max(y_test.max(), y_pred.max())]
axes[0].plot(lims, lims, 'k--', alpha=0.5, linewidth=2)
axes[0].set_xlabel('Actual', fontweight='bold')
axes[0].set_ylabel('Predicted', fontweight='bold')
axes[0].set_title(f'RidgeCV Predictions (R² = {r2_score(y_test, y_pred):.3f})', fontweight='bold')
axes[0].grid(True, alpha=0.3)
axes[0].set_aspect('equal', adjustable='box')

# Coefficients
feature_names = data.feature_names
axes[1].barh(range(len(feature_names)), ridgecv.coef_, color='#0077BB', alpha=0.7, edgecolor='black')
axes[1].set_yticks(range(len(feature_names)))
axes[1].set_yticklabels(feature_names)
axes[1].set_xlabel('Coefficient Value', fontweight='bold')
axes[1].set_title('Ridge Coefficients at Optimal α', fontweight='bold')
axes[1].axvline(0, color='k', linestyle='-', alpha=0.3)
axes[1].grid(True, alpha=0.3, axis='x')

fig.suptitle(f'Final Model: Ridge(α={ridgecv.alpha_:.4f})', fontsize=14, fontweight='bold', y=1.00)
fig.tight_layout()
fig.savefig('figures/03_final_model.png', dpi=300, bbox_inches='tight')
plt.show()
print("  ✓ Saved: figures/03_final_model.png")"""))

    cells.append(md_theory(
        "Step 6: Time Series CV — Why Standard CV Fails for Temporal Data",
        r"""Standard $k$-fold CV **shuffles** the data, which destroys temporal order.
This causes **data leakage**: the model uses future information to predict the past,
giving over-optimistic performance estimates.

**TimeSeriesSplit** maintains temporal order: train on $[1, t_k]$, test on $(t_k, t_k + h]$.
The training set grows with each fold (expanding window). This evaluates the realistic
scenario: predicting the future from the past.""",
        "docs/03_THEORY.md"
    ))

    cells.append(code(r"""print("\nComparing CV strategies for time series...")
n_samples = 200
X_ts = np.random.randn(n_samples, 5)
y_ts = np.sin(np.arange(n_samples) / 20) + np.random.randn(n_samples) * 0.1

kf = KFold(n_splits=5, shuffle=True)
tscv = TimeSeriesSplit(n_splits=5)

fig, axes = plt.subplots(2, 1, figsize=get_figure_size('wide'))
fold_colors = plt.cm.tab10(np.arange(5))

for fold_idx, (train_idx, test_idx) in enumerate(kf.split(X_ts)):
    axes[0].scatter(train_idx, y_ts[train_idx], c=[fold_colors[fold_idx]], alpha=0.6, s=30)
    axes[0].scatter(test_idx, y_ts[test_idx], c=[fold_colors[fold_idx]], marker='X', s=100)

axes[0].set_xlabel('Sample Index', fontweight='bold')
axes[0].set_ylabel('Target Value', fontweight='bold')
axes[0].set_title('Standard K-Fold CV: Shuffles Data (BAD for time series)', fontweight='bold', fontsize=12)
axes[0].grid(True, alpha=0.3)

for fold_idx, (train_idx, test_idx) in enumerate(tscv.split(X_ts)):
    axes[1].scatter(train_idx, y_ts[train_idx], c=[fold_colors[fold_idx]], alpha=0.6, s=30)
    axes[1].scatter(test_idx, y_ts[test_idx], c=[fold_colors[fold_idx]], marker='X', s=100)

axes[1].set_xlabel('Sample Index', fontweight='bold')
axes[1].set_ylabel('Target Value', fontweight='bold')
axes[1].set_title('Time Series CV: Respects Temporal Order (GOOD)', fontweight='bold', fontsize=12)
axes[1].grid(True, alpha=0.3)

fig.suptitle('CV Strategies: Standard vs Time Series', fontsize=14, fontweight='bold', y=1.00)
fig.tight_layout()
fig.savefig('figures/03_cv_strategies_comparison.png', dpi=300, bbox_inches='tight')
plt.show()
print("  ✓ Saved: figures/03_cv_strategies_comparison.png")"""))

    cells.append(md(r"""## Key Takeaways

1. **Cross-validation** provides unbiased performance estimates using only training data.
2. **Manual CV** shows the mechanics; **RidgeCV** provides the automated workflow.
3. **The 1-standard-error rule:** choose the simplest model (largest $\alpha$) within 1 SE of the minimum.
4. **Time series CV** (TimeSeriesSplit) respects temporal order — essential for EEG and neural data.

**Next:** Lesson 4 compares **Ridge vs Lasso vs ElasticNet**.
"""))

    nb.cells = cells
    return nb


# ===========================================================================
# 04_ridge_lasso_elasticnet_comparison.ipynb
# ===========================================================================

def make_04_comparison():
    nb = new_notebook()
    cells = []

    cells.append(md(r"""# Lesson 4: Ridge vs Lasso vs ElasticNet

**Learning Objectives:**
- Compare L2 (Ridge), L1 (Lasso), and combined (ElasticNet) regularization
- Understand when to use each method
- Visualize sparsity vs shrinkage difference

**Estimated time:** 1.5–2 hours

> **Full theory:** See [`docs/04_THEORY.md`](docs/04_THEORY.md) for complete derivations.
"""))

    cells.append(md_theory(
        "Three Regularization Methods",
        r"""All three methods minimize $\|y - X\beta\|^2$ plus a penalty, but the penalty differs:

| Method | Penalty | Closed Form? | Produces Sparsity? |
|--------|---------|:---:|:---:|
| **Ridge** (L2) | $\alpha \sum \beta_j^2$ | ✓ $(X^T X + \alpha I)^{-1}X^T y$ | No |
| **Lasso** (L1) | $\alpha \sum \|\beta_j\|$ | ✗ (coordinate descent) | **Yes** |
| **ElasticNet** | $\alpha\big(\rho \sum \|\beta_j\| + \frac{1-\rho}{2}\sum \beta_j^2\big)$ | ✗ | Yes (+ grouping) |

**Geometric intuition:** The L1 "diamond" constraint has corners at the axes, so optimal solutions
often land on axes → some coefficients exactly zero. The L2 "sphere" is smooth → all coefficients
are non-zero (just shrunk). ElasticNet combines both: the L1 term adds sparsity, the L2 term adds
the **grouping effect** (correlated features are selected together).""",
        "docs/04_THEORY.md"
    ))

    cells.append(code(r"""import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_regression
from sklearn.linear_model import Ridge, Lasso, ElasticNet, RidgeCV, LassoCV, ElasticNetCV
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
import sys
sys.path.append('..')
os.makedirs('figures', exist_ok=True)
from utils.plotting_config import set_plot_style, get_figure_size

set_plot_style()
np.random.seed(42)"""))

    cells.append(code(r"""print("=" * 70)
print("LESSON 4: Ridge vs Lasso vs ElasticNet")
print("=" * 70)

# Sparse data: 50 features, only 10 informative
X, y = make_regression(n_samples=200, n_features=50, n_informative=10,
                       n_targets=1, noise=10, random_state=42)
X = StandardScaler().fit_transform(X)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
print(f"\nData: 200 samples, 50 features, 10 informative")"""))

    cells.append(code(r"""alphas = np.logspace(-2, 2, 100)

print("Fitting RidgeCV...")
ridge_cv = RidgeCV(alphas=alphas, cv=5)
ridge_cv.fit(X_train, y_train)
ridge_coef = ridge_cv.coef_

print("Fitting LassoCV...")
lasso_cv = LassoCV(alphas=alphas, cv=5, random_state=42, max_iter=10000)
lasso_cv.fit(X_train, y_train)
lasso_coef = lasso_cv.coef_

print("Fitting ElasticNetCV...")
elasticnet_cv = ElasticNetCV(alphas=alphas, cv=5, random_state=42, max_iter=10000)
elasticnet_cv.fit(X_train, y_train)
en_coef = elasticnet_cv.coef_

ridge_mse = mean_squared_error(y_test, ridge_cv.predict(X_test))
lasso_mse = mean_squared_error(y_test, lasso_cv.predict(X_test))
en_mse = mean_squared_error(y_test, elasticnet_cv.predict(X_test))

ridge_nonzero = np.sum(ridge_coef != 0)
lasso_nonzero = np.sum(lasso_coef != 0)
en_nonzero = np.sum(en_coef != 0)"""))

    cells.append(code(r"""print(f"\nResults:")
print(f"  Ridge (L2):     MSE={ridge_mse:.2f}, non-zero={ridge_nonzero}/{ridge_coef.shape[0]}")
print(f"  Lasso (L1):     MSE={lasso_mse:.2f}, non-zero={lasso_nonzero}/{lasso_coef.shape[0]}")
print(f"  ElasticNet:     MSE={en_mse:.2f}, non-zero={en_nonzero}/{en_coef.shape[0]}")"""))

    cells.append(md_theory(
        "Visualizing the Comparison",
        r"""Four panels reveal the key differences:

1. **Coefficient comparison:** Ridge keeps all 50 features (many small but non-zero). Lasso drives most to exactly zero. ElasticNet is intermediate.
2. **Magnitude distribution:** Ridge coefficients cluster near zero but rarely hit it. Lasso has a clear spike at zero.
3. **Sparsity bar chart:** The count of non-zero coefficients starkly contrasts the methods.
4. **Test MSE:** All three should perform similarly — the choice depends on whether you need sparsity (interpretability) or the grouping effect.""",
        "docs/04_THEORY.md"
    ))

    cells.append(code(r"""fig, axes = plt.subplots(2, 2, figsize=get_figure_size('default'))
feature_idx = np.arange(50)

# 1. Coefficients
axes[0, 0].plot(feature_idx, ridge_coef, 'o-', label='Ridge', alpha=0.7, linewidth=2)
axes[0, 0].plot(feature_idx, lasso_coef, 's-', label='Lasso', alpha=0.7, linewidth=2)
axes[0, 0].plot(feature_idx, en_coef, '^-', label='ElasticNet', alpha=0.7, linewidth=2)
axes[0, 0].axhline(0, color='k', linestyle='-', alpha=0.3)
axes[0, 0].set_xlabel('Feature Index', fontweight='bold')
axes[0, 0].set_ylabel('Coefficient Value', fontweight='bold')
axes[0, 0].set_title('Coefficient Comparison', fontweight='bold')
axes[0, 0].legend()
axes[0, 0].grid(True, alpha=0.3)

# 2. Magnitude distribution
axes[0, 1].hist(np.abs(ridge_coef), bins=20, alpha=0.5, label='Ridge', color='#0077BB')
axes[0, 1].hist(np.abs(lasso_coef), bins=20, alpha=0.5, label='Lasso', color='#EE7733')
axes[0, 1].hist(np.abs(en_coef), bins=20, alpha=0.5, label='ElasticNet', color='#009988')
axes[0, 1].set_xlabel('|Coefficient|', fontweight='bold')
axes[0, 1].set_ylabel('Frequency', fontweight='bold')
axes[0, 1].set_title('Magnitude Distribution', fontweight='bold')
axes[0, 1].legend()
axes[0, 1].grid(True, alpha=0.3, axis='y')

# 3. Sparsity
methods = ['Ridge', 'Lasso', 'ElasticNet']
nonzero_counts = [ridge_nonzero, lasso_nonzero, en_nonzero]
colors = ['#0077BB', '#EE7733', '#009988']
axes[1, 0].bar(methods, nonzero_counts, color=colors, alpha=0.7, edgecolor='black')
axes[1, 0].set_ylabel('# Non-zero Coefficients', fontweight='bold')
axes[1, 0].set_title('Sparsity Comparison', fontweight='bold')
axes[1, 0].set_ylim(0, 55)
for i, v in enumerate(nonzero_counts):
    axes[1, 0].text(i, v + 1, str(v), ha='center', fontweight='bold')
axes[1, 0].grid(True, alpha=0.3, axis='y')

# 4. MSE
mse_values = [ridge_mse, lasso_mse, en_mse]
axes[1, 1].bar(methods, mse_values, color=colors, alpha=0.7, edgecolor='black')
axes[1, 1].set_ylabel('Test MSE', fontweight='bold')
axes[1, 1].set_title('Test Set Performance', fontweight='bold')
for i, v in enumerate(mse_values):
    axes[1, 1].text(i, v + 1, f'{v:.2f}', ha='center', fontweight='bold')
axes[1, 1].grid(True, alpha=0.3, axis='y')

fig.suptitle('Ridge vs Lasso vs ElasticNet: Method Comparison', fontsize=14, fontweight='bold', y=1.00)
fig.tight_layout()
fig.savefig('figures/04_method_comparison.png', dpi=300, bbox_inches='tight')
plt.show()
print("\n✓ Saved: figures/04_method_comparison.png")"""))

    cells.append(md(r"""## Key Takeaways

| Scenario | Recommended Method |
|----------|------------------|
| Keep all features, dense signal | **Ridge** (L2) |
| Feature selection needed | **Lasso** (L1) |
| Correlated groups + sparsity desired | **ElasticNet** (L1 + L2) |

**Next:** Lesson 5 covers **statistical inference** — how to compute confidence intervals and hypothesis tests for regularized regression.
"""))

    nb.cells = cells
    return nb


# ===========================================================================
# 05_statistical_inference_ridge.ipynb
# ===========================================================================

def make_05_inference():
    nb = new_notebook()
    cells = []

    cells.append(md(r"""# Lesson 5: Statistical Inference with Ridge Regression

**Learning Objectives:**
- Compute bootstrap confidence intervals for ridge coefficients
- Perform permutation testing for model significance
- Understand why inference is harder with regularized models
- Report ridge results in publications

**Estimated time:** 2–3 hours

> **Full theory:** See [`docs/05_THEORY.md`](docs/05_THEORY.md) for complete derivations.
"""))

    cells.append(md_theory(
        "Why Inference is Hard with Ridge",
        r"""In OLS, inference is clean: $\hat{\beta} \sim N(\beta, \sigma^2 (X^T X)^{-1})$, giving exact $t$-tests and $F$-tests.

Ridge introduces **bias** (shrinkage), so standard errors from $t$-distributions are no longer exact.
We need alternative approaches:
- **Bootstrap:** resample data, refit ridge, use empirical distribution for CIs
- **Permutation tests:** shuffle $y$, recompute $R^2$, compare to observed

Both are non-parametric (no distributional assumptions) and work with any estimator.""",
        "docs/05_THEORY.md"
    ))

    cells.append(code(r"""import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_diabetes
from sklearn.linear_model import Ridge, RidgeCV
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score
import sys
sys.path.append('..')
os.makedirs('figures', exist_ok=True)
from utils.plotting_config import set_plot_style, get_figure_size
from utils.stats_utils import bootstrap_coefficients, ridge_confidence_intervals, permutation_test

set_plot_style()
np.random.seed(42)"""))

    cells.append(code(r"""print("=" * 70)
print("LESSON 5: Statistical Inference with Ridge Regression")
print("=" * 70)

# Load Diabetes data
X, y = load_diabetes(return_X_y=True)
feature_names = ['Age', 'Sex', 'BMI', 'BP', 'TC', 'LDL', 'HDL', 'TCH', 'LTG', 'Glu']

X = StandardScaler().fit_transform(X)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# Find optimal alpha via CV
ridge_cv = RidgeCV(alphas=np.logspace(-2, 4, 100), cv=5)
ridge_cv.fit(X_train, y_train)
alpha = ridge_cv.alpha_
print(f"\nOptimal α from CV: {alpha:.4f}\n")"""))

    cells.append(md_theory(
        "Bootstrap Confidence Intervals",
        r"""We resample the training data with replacement $B=1000$ times. For each bootstrap sample,
we refit ridge with fixed $\alpha$ and store the coefficients. The 2.5th and 97.5th percentiles
of the bootstrap distribution give the 95% confidence interval.

If the CI does **not** contain zero, the coefficient is "significant" (in the sense that we're
confident it's not zero). Unlike OLS, this is approximate — it conditions on the estimated $\alpha$.""",
        "docs/05_THEORY.md"
    ))

    cells.append(code(r"""print("Computing bootstrap confidence intervals (1000 samples)...")
coef, ci_lower, ci_upper = ridge_confidence_intervals(
    X_train, y_train, alpha=alpha, confidence_level=0.95,
    method='bootstrap', n_bootstrap=1000, random_state=42
)"""))

    cells.append(code(r"""print(f"\n{'Feature':<20} {'Coef':>10} {'[CI Lower':>12} {'CI Upper]':>12} {'Significant':>12}")
print("-" * 70)

significant_count = 0
for i, name in enumerate(feature_names):
    is_sig = not ((ci_lower[i] <= 0) and (ci_upper[i] >= 0))
    if is_sig:
        significant_count += 1
    print(f"{name:<20} {coef[i]:10.4f} {ci_lower[i]:12.4f} {ci_upper[i]:12.4f} {'Yes' if is_sig else 'No':>12}")

print(f"\nSignificant features (CI excludes 0): {significant_count}/{len(feature_names)}")"""))

    cells.append(code(r"""print("Running permutation test (1000 permutations)...")
obs_stat, p_value, perm_stats = permutation_test(
    X_train, y_train, alpha=alpha, n_permutations=1000, random_state=42
)

print(f"Observed R²: {obs_stat:.4f}")
print(f"P-value: {p_value:.4f}")
if p_value < 0.05:
    print("→ Model is significantly better than chance (p < 0.05)")
else:
    print("→ Model is NOT significantly better than chance (p ≥ 0.05)")"""))

    cells.append(md_theory(
        "Visualizing Inference Results",
        r"""Four panels summarize the inference:
1. **Coefficient estimates with CIs** — error bars show 95% CI; red dashed line at zero
2. **CI width by feature** — wider CI = more uncertain estimate
3. **Permutation distribution** — histogram of $R^2$ under shuffled $y$; vertical line shows observed $R^2$
4. **Feature importance ranking** — $|\hat{\beta}|$ with uncertainty, sorted""",
        "docs/05_THEORY.md"
    ))

    cells.append(code(r"""fig, axes = plt.subplots(2, 2, figsize=get_figure_size('default'))

# 1. Coefficient estimates with CIs
feature_idx = np.arange(len(feature_names))
axes[0, 0].errorbar(feature_idx, coef,
                    yerr=[coef - ci_lower, ci_upper - coef],
                    fmt='o', capsize=5, capthick=2, markersize=8, color='#0077BB')
axes[0, 0].axhline(0, color='r', linestyle='--', alpha=0.5)
axes[0, 0].set_xticks(feature_idx)
axes[0, 0].set_xticklabels(feature_names, rotation=45, ha='right')
axes[0, 0].set_ylabel('Coefficient ± 95% CI', fontweight='bold')
axes[0, 0].set_title('Bootstrap Confidence Intervals', fontweight='bold')
axes[0, 0].grid(True, alpha=0.3, axis='y')

# 2. CI width
ci_width = ci_upper - ci_lower
axes[0, 1].barh(feature_names, ci_width, color='#0077BB', alpha=0.7, edgecolor='black')
axes[0, 1].set_xlabel('CI Width', fontweight='bold')
axes[0, 1].set_title('Confidence Interval Width (Precision)', fontweight='bold')
axes[0, 1].grid(True, alpha=0.3, axis='x')

# 3. Permutation test
axes[1, 0].hist(perm_stats, bins=30, alpha=0.7, color='#EE7733', edgecolor='black')
axes[1, 0].axvline(obs_stat, color='green', linestyle='--', linewidth=2.5, label=f'Observed R²={obs_stat:.3f}')
axes[1, 0].set_xlabel('R² (from permuted data)', fontweight='bold')
axes[1, 0].set_ylabel('Frequency', fontweight='bold')
axes[1, 0].set_title(f'Permutation Test (p={p_value:.4f})', fontweight='bold')
axes[1, 0].legend()
axes[1, 0].grid(True, alpha=0.3, axis='y')

# 4. Feature importance
coef_abs = np.abs(coef)
ci_upper_abs = np.maximum(np.abs(ci_upper), np.abs(ci_lower))
importance_sorted = np.argsort(-coef_abs)

axes[1, 1].barh(range(len(feature_names)), coef_abs[importance_sorted],
                xerr=ci_upper_abs[importance_sorted] - coef_abs[importance_sorted],
                color='#0077BB', alpha=0.7, edgecolor='black')
axes[1, 1].set_yticks(range(len(feature_names)))
axes[1, 1].set_yticklabels([feature_names[i] for i in importance_sorted])
axes[1, 1].set_xlabel('|Coefficient| ± CI', fontweight='bold')
axes[1, 1].set_title('Feature Importance Ranking', fontweight='bold')
axes[1, 1].grid(True, alpha=0.3, axis='x')

fig.suptitle('Statistical Inference for Ridge Regression', fontsize=14, fontweight='bold', y=1.00)
fig.tight_layout()
fig.savefig('figures/05_statistical_inference.png', dpi=300, bbox_inches='tight')
plt.show()
print("\n✓ Saved: figures/05_statistical_inference.png")"""))

    cells.append(md(r"""## Key Takeaways

1. **Bootstrap CI** — non-parametric 95% CIs via the percentile method. CI excludes 0 → "significant".
2. **Permutation test** — tests if model $R^2$ is better than chance, $p$-value from $B$ permutations.
3. **Important caveat:** These inference methods treat $\alpha$ as **fixed**, but it was estimated by CV. This makes our CIs slightly too narrow (they don't account for $\alpha$ uncertainty).
4. **For publications:** report bootstrap CIs and permutation $p$-values alongside coefficient estimates.

**Next:** Lesson 6 applies ridge to **time series data** with lagged features and temporal response functions.
"""))

    nb.cells = cells
    return nb


# ===========================================================================
# 06_time_series_ridge_regression.ipynb
# ===========================================================================

def make_06_time_series():
    nb = new_notebook()
    cells = []

    cells.append(md(r"""# Lesson 6: Time Series Ridge Regression

**Learning Objectives:**
- Create lagged features for temporal prediction
- Implement time series cross-validation
- Apply ridge to temporal data and interpret Temporal Response Functions (TRFs)
- Foundation for EEG analysis (Lesson 7)

**Estimated time:** 2–3 hours

> **Full theory:** See [`docs/06_THEORY.md`](docs/06_THEORY.md) for complete derivations.
"""))

    cells.append(md_theory(
        "Time Series and the Temporal Response Function",
        r"""In time series, the value at time $t$ depends on values at times $t-1, t-2, \dots$.
We model this by expanding each feature into **lagged versions**:

$$y(t) = \sum_{\tau=0}^{L-1} \beta(\tau) s(t-\tau) + \epsilon(t)$$

This is a **convolution**: the current response is a weighted sum of past stimulus values.
The weights $\beta(\tau)$ form the **Temporal Response Function (TRF)** — they show how the
stimulus $\tau$ steps ago affects the current response.

Lagged features are highly correlated (adjacent time points are similar), creating
multicollinearity. **Ridge regression is essential** for stable TRF estimation.""",
        "docs/06_THEORY.md"
    ))

    cells.append(code(r"""import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import Ridge, RidgeCV
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import mean_squared_error
import sys
sys.path.append('..')
os.makedirs('figures', exist_ok=True)
from utils.plotting_config import set_plot_style, get_figure_size
from utils.data_generators import generate_time_series, create_lagged_features

set_plot_style()
np.random.seed(42)"""))

    cells.append(code(r"""print("=" * 70)
print("LESSON 6: Time Series Ridge Regression")
print("=" * 70)

# Generate synthetic time series
print("\nGenerating synthetic time series...")
n_samples = 500
stimulus, response, true_trf = generate_time_series(
    n_samples=n_samples, n_features=3, n_lags=10, noise_std=0.5, random_state=42
)
print(f"  Stimulus: {stimulus.shape}")
print(f"  Response: {response.shape}")
print(f"  True TRF: {true_trf.shape}")"""))

    cells.append(md_theory(
        "Lagged Features and Alignment",
        r"""For each time point $t$, we create a feature vector $[s(t), s(t-1), \dots, s(t-L+1)]$
where $L = 10$ is the maximum lag. The target $y(t)$ is aligned to these features.
The resulting design matrix has dimensions $(T-L+1) \times (P \times L)$ where $P$ is
the number of original features.

**Important:** Time points $0$ through $L-1$ are lost (we don't have enough history to create
their lagged features). This is the "warm-up" period.""",
        "docs/06_THEORY.md"
    ))

    cells.append(code(r"""print("\nCreating lagged features...")
X_lagged, y_aligned = create_lagged_features(stimulus, response, n_lags=10)
print(f"  Lagged features: {X_lagged.shape}")
print(f"  Aligned response: {y_aligned.shape}")

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_lagged)"""))

    cells.append(md_theory(
        "Time Series Cross-Validation",
        r"""We use **TimeSeriesSplit** instead of standard $k$-fold CV. This respects temporal order:
- Fold 1: train on $[0, t_1]$, test on $(t_1, t_2]$
- Fold 2: train on $[0, t_2]$, test on $(t_2, t_3]$
- etc.

The training set grows (expanding window). This prevents **data leakage** — using future
information to predict the past, which would give over-optimistic performance estimates.""",
        "docs/06_THEORY.md"
    ))

    cells.append(code(r"""print("\nFitting ridge with time series CV...")
alphas = np.logspace(-2, 2, 50)
tscv = TimeSeriesSplit(n_splits=5)

cv_scores = []
for alpha in alphas:
    fold_scores = []
    for train_idx, test_idx in tscv.split(X_scaled):
        ridge = Ridge(alpha=alpha)
        ridge.fit(X_scaled[train_idx], y_aligned[train_idx])
        mse = mean_squared_error(y_aligned[test_idx], ridge.predict(X_scaled[test_idx]))
        fold_scores.append(mse)
    cv_scores.append(np.mean(fold_scores))

optimal_idx = np.argmin(cv_scores)
optimal_alpha = alphas[optimal_idx]
print(f"  Optimal α from time series CV: {optimal_alpha:.4f}")

# Fit final model
ridge_final = Ridge(alpha=optimal_alpha)
ridge_final.fit(X_scaled, y_aligned)
estimated_trf = ridge_final.coef_.reshape(10, 3)  # 10 lags × 3 features
print(f"  Estimated TRF shape: {estimated_trf.shape}")"""))

    cells.append(md_theory(
        "Interpreting the Temporal Response Function",
        r"""The TRF $\beta(\tau)$ at lag $\tau$ tells us: *"How does the stimulus $\tau$ time steps ago
affect the current response?"*
- **Peak latency:** the lag with maximum $|\beta(\tau)|$ indicates the neural processing delay
- **Sign:** positive $\beta(\tau)$ = stimulus increases response; negative = suppresses
- **Duration:** the range of lags with non-zero $\beta(\tau)$ is the temporal integration window

Comparing the estimated TRF to the ground truth TRF shows how well ridge recovers the
underlying temporal dynamics.""",
        "docs/06_THEORY.md"
    ))

    cells.append(code(r"""fig, axes = plt.subplots(2, 2, figsize=get_figure_size('default'))

# 1. Time series data
axes[0, 0].plot(response[:100], label='Response', linewidth=2, color='#0077BB')
axes[0, 0].set_xlabel('Sample', fontweight='bold')
axes[0, 0].set_ylabel('Value', fontweight='bold')
axes[0, 0].set_title('Time Series Response Signal', fontweight='bold')
axes[0, 0].legend()
axes[0, 0].grid(True, alpha=0.3)

# 2. CV scores
axes[0, 1].plot(alphas, cv_scores, 'o-', linewidth=2, markersize=5, color='#0077BB')
axes[0, 1].axvline(optimal_alpha, color='green', linestyle='--', linewidth=2, alpha=0.7)
axes[0, 1].set_xscale('log')
axes[0, 1].set_xlabel('Regularization Strength (α)', fontweight='bold')
axes[0, 1].set_ylabel('Time Series CV MSE', fontweight='bold')
axes[0, 1].set_title('Time Series Cross-Validation', fontweight='bold')
axes[0, 1].grid(True, alpha=0.3)

# 3. True vs Estimated TRF (feature 1)
lags = np.arange(10)
axes[1, 0].plot(lags, true_trf[:, 0], 'o-', label='True TRF', linewidth=2, markersize=6, color='#EE7733')
axes[1, 0].plot(lags, estimated_trf[:, 0], 's-', label='Estimated TRF', linewidth=2, markersize=6, color='#0077BB')
axes[1, 0].set_xlabel('Lag (time steps)', fontweight='bold')
axes[1, 0].set_ylabel('TRF Coefficient', fontweight='bold')
axes[1, 0].set_title('Temporal Response Function (Feature 1)', fontweight='bold')
axes[1, 0].legend()
axes[1, 0].grid(True, alpha=0.3)

# 4. All estimated TRFs
for feat_idx in range(3):
    axes[1, 1].plot(lags, estimated_trf[:, feat_idx], 'o-', label=f'Feature {feat_idx}',
                    linewidth=2, markersize=5, alpha=0.8)
axes[1, 1].set_xlabel('Lag (time steps)', fontweight='bold')
axes[1, 1].set_ylabel('TRF Coefficient', fontweight='bold')
axes[1, 1].set_title('All Temporal Response Functions', fontweight='bold')
axes[1, 1].legend()
axes[1, 1].grid(True, alpha=0.3)

fig.suptitle('Time Series Ridge Regression: Temporal Response Functions',
             fontsize=14, fontweight='bold', y=1.00)
fig.tight_layout()
fig.savefig('figures/06_time_series_ridge.png', dpi=300, bbox_inches='tight')
plt.show()
print("✓ Saved: figures/06_time_series_ridge.png")"""))

    cells.append(md(r"""## Key Takeaways

1. **Lagged features** capture temporal dependencies by including past stimulus values as predictors.
2. **Time series CV** (TimeSeriesSplit) maintains temporal order — essential to prevent data leakage.
3. **The TRF** shows the temporal profile of how past stimulus affects current neural activity.
4. **Ridge regression** is critical for stable TRF estimates because lagged features are multicollinear.

**Next:** Lesson 7 applies everything to **EEG analysis with mTRF** — the capstone of this tutorial series.
"""))

    nb.cells = cells
    return nb


# ===========================================================================
# 07_mtrf_eeg_application.ipynb
# ===========================================================================

def make_07_mtrf():
    nb = new_notebook()
    cells = []

    cells.append(md(r"""# Lesson 7: mTRF for EEG Analysis — Complete Neuroscience Application

**Learning Objectives:**
- Complete mTRF (multivariate Temporal Response Function) workflow
- Apply ridge regression to EEG data with multiple channels
- Interpret TRFs in neuroscience context
- Understand stimulus–response temporal relationships

**Estimated time:** 3–4 hours

> **Full theory:** See [`docs/07_THEORY.md`](docs/07_THEORY.md) for complete derivations.
"""))

    cells.append(md_theory(
        "The mTRF Framework",
        r"""The **multivariate Temporal Response Function (mTRF)** extends the TRF to multiple response
channels (e.g., 64 EEG electrodes). For each channel $c$:

$$y_c(t) = \sum_{\tau=0}^{L-1} \beta_c(\tau) s(t-\tau) + \epsilon_c(t)$$

In matrix form: $Y = XB + E$, where $Y$ is $(T-L+1) \times C$, $X$ is $(T-L+1) \times L$ (lagged
stimulus), and $B$ is $L \times C$ (the TRF matrix). Ridge solves:

$$\hat{B} = (X^T X + \alpha I)^{-1} X^T Y$$

With $C=64$ channels and $L=200$ lags, we estimate $64 \times 200 = 12{,}800$ parameters.
The lagged features are highly correlated, making **ridge regression essential** for stable estimation.""",
        "docs/07_THEORY.md"
    ))

    cells.append(code(r"""import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import Ridge, RidgeCV
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import cross_val_score, TimeSeriesSplit
from sklearn.metrics import mean_squared_error, r2_score
import sys
sys.path.append('..')
os.makedirs('figures', exist_ok=True)
from utils.plotting_config import set_plot_style, get_figure_size, plot_eeg_topomap
from utils.data_generators import generate_synthetic_eeg, create_lagged_features

set_plot_style()
np.random.seed(42)"""))

    cells.append(code(r"""print("=" * 70)
print("LESSON 7: mTRF for EEG Analysis - Advanced Application")
print("=" * 70)

# Generate synthetic EEG
print("\nGenerating synthetic EEG data...")
n_channels = 64
n_timepoints = 1000
n_trials = 50
stimulus_length = 200

eeg, stimulus, channel_trf = generate_synthetic_eeg(
    n_channels=n_channels, n_timepoints=n_timepoints, n_trials=n_trials,
    stimulus_length=stimulus_length, noise_std=0.5, random_state=42
)
print(f"  EEG: {eeg.shape}  Stimulus: {stimulus.shape}  True TRF: {channel_trf.shape}")"""))

    cells.append(md_theory(
        "Creating the Lagged Design Matrix",
        r"""The stimulus (1D, the speech envelope) is expanded into a lagged matrix with $L=200$ columns:
each row is $[s(t), s(t-1), \dots, s(t-199)]$. This matrix becomes our design matrix $X$.
The response $Y$ is the EEG data (64 channels). Each column of the coefficient matrix $B$
represents one channel's TRF — how the stimulus history affects activity at that electrode.""",
        "docs/07_THEORY.md"
    ))

    cells.append(code(r"""print("\nCreating lagged features (200 time lags)...")
X_lagged, y_aligned = create_lagged_features(stimulus.reshape(-1, 1), eeg, n_lags=stimulus_length)
print(f"  Lagged features: {X_lagged.shape}")
print(f"  Aligned targets: {y_aligned.shape}")

# Standardize
scaler_X = StandardScaler()
X_scaled = scaler_X.fit_transform(X_lagged)
scaler_y = StandardScaler()
y_aligned = scaler_y.fit_transform(y_aligned)"""))

    cells.append(md_theory(
        "Time Series CV for EEG",
        r"""EEG data has temporal structure (neural responses depend on stimulus history).
We must use **TimeSeriesSplit** — standard $k$-fold would shuffle time points and cause
data leakage. We find the optimal $\alpha$ on one channel (channel 0) using RidgeCV,
then apply it to all channels.""",
        "docs/07_THEORY.md"
    ))

    cells.append(code(r"""print("\nFitting RidgeCV with time series CV...")
tscv = TimeSeriesSplit(n_splits=5)
alphas = np.logspace(-1, 3, 50)

# Find optimal alpha using first channel
ridge_cv = RidgeCV(alphas=alphas, cv=tscv)
ridge_cv.fit(X_scaled, y_aligned[:, 0])
optimal_alpha = ridge_cv.alpha_
print(f"  Optimal α: {optimal_alpha:.4f}")

# Fit on all channels
print("Fitting final model on all channels...")
ridge_final = Ridge(alpha=optimal_alpha)
ridge_final.fit(X_scaled, y_aligned)

# Extract TRF
estimated_trf = ridge_final.coef_.reshape(stimulus_length, n_channels)
print(f"  Estimated TRF: {estimated_trf.shape}")

# Evaluate
y_pred = ridge_final.predict(X_scaled)
overall_r2 = r2_score(y_aligned, y_pred)
print(f"  Overall R²: {overall_r2:.4f}")

channel_r2 = [r2_score(y_aligned[:, ch], y_pred[:, ch]) for ch in range(n_channels)]
print(f"  Mean channel R²: {np.mean(channel_r2):.4f}")
print(f"  Best channel R²: {np.max(channel_r2):.4f}")"""))

    cells.append(md_theory(
        "Visualizing the mTRF Results",
        r"""The comprehensive visualization (8 panels) shows:
1. **Stimulus + neural response** — raw data sample
2. **CV scores** — model selection curve
3. **TRFs for best channels** — temporal profiles of neural processing
4. **Channel R² ranking** — which electrodes are best predicted
5. **Topographic map** — spatial distribution of TRF peak amplitudes across the scalp
6. **TRF recovery** — comparing estimated TRF to ground truth for the best channel
7. **Predictions vs actual** — time series of predicted vs real EEG activity
8. **Summary statistics** — key metrics in a text box""",
        "docs/07_THEORY.md"
    ))

    cells.append(code(r"""fig = plt.figure(figsize=(16, 12))
gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3)

# 1. Stimulus and neural response
ax1 = fig.add_subplot(gs[0, :2])
ax1.plot(stimulus[:500], label='Stimulus', linewidth=2, color='#EE7733', alpha=0.8)
ax1.plot(eeg[:500, 0] * 0.1, label='EEG (Ch1, scaled)', linewidth=2, color='#0077BB', alpha=0.8)
ax1.set_xlabel('Sample', fontweight='bold')
ax1.set_ylabel('Value', fontweight='bold')
ax1.set_title('Stimulus and Neural Response (Sample)', fontweight='bold')
ax1.legend()
ax1.grid(True, alpha=0.3)

# 2. CV scores
ax2 = fig.add_subplot(gs[0, 2])
cv_scores = []
for alpha in alphas:
    scores = cross_val_score(Ridge(alpha=alpha), X_scaled, y_aligned[:, 0],
                            cv=tscv, scoring='r2')
    cv_scores.append(np.mean(scores))
ax2.semilogx(alphas, cv_scores, 'o-', linewidth=2, markersize=5, color='#0077BB')
ax2.axvline(optimal_alpha, color='green', linestyle='--', linewidth=2, alpha=0.7)
ax2.set_xlabel('α', fontweight='bold')
ax2.set_ylabel('CV R²', fontweight='bold')
ax2.set_title('Model Selection', fontweight='bold')
ax2.grid(True, alpha=0.3)

# 3. TRFs for best channels
ax3 = fig.add_subplot(gs[1, 0])
best_channels = np.argsort(-np.array(channel_r2))[:3]
for ch in best_channels:
    ax3.plot(estimated_trf[:, ch], label=f'Channel {ch}', linewidth=2)
ax3.set_xlabel('Lag (ms, ~1ms/sample)', fontweight='bold')
ax3.set_ylabel('TRF Amplitude', fontweight='bold')
ax3.set_title('TRFs: Best Channels', fontweight='bold')
ax3.legend()
ax3.grid(True, alpha=0.3)

# 4. Channel R² ranking
ax4 = fig.add_subplot(gs[1, 1])
sorted_r2 = np.sort(channel_r2)[::-1]
ax4.plot(sorted_r2, linewidth=2, color='#0077BB')
ax4.set_xlabel('Channel Rank', fontweight='bold')
ax4.set_ylabel('R²', fontweight='bold')
ax4.set_title('Model Performance by Channel', fontweight='bold')
ax4.grid(True, alpha=0.3)

# 5. TRF topography (peak amplitudes)
ax5 = fig.add_subplot(gs[1, 2])
peak_lag_idx = np.argmax(np.abs(estimated_trf), axis=0)
peak_amplitudes = [estimated_trf[peak_lag_idx[ch], ch] for ch in range(n_channels)]

# Simple 2D layout for EEG channels (random positions for demonstration)
channel_layout = np.random.randn(n_channels, 2) * 2
scatter = ax5.scatter(channel_layout[:, 0], channel_layout[:, 1],
                      c=peak_amplitudes, cmap='RdBu_r', s=200, edgecolors='black', linewidth=1)
ax5.set_title('TRF Peak Amplitude Topomap', fontweight='bold')
ax5.set_xlabel('Position X', fontweight='bold')
ax5.set_ylabel('Position Y', fontweight='bold')
plt.colorbar(scatter, ax=ax5, label='Amplitude')

# 6. True vs estimated TRF
ax6 = fig.add_subplot(gs[2, 0])
ch_demo = best_channels[0]
ax6.plot(channel_trf[:, ch_demo], 'o-', label='True TRF', linewidth=2, markersize=4, alpha=0.8)
ax6.plot(estimated_trf[:, ch_demo], 's-', label='Estimated TRF', linewidth=2, markersize=4, alpha=0.8)
ax6.set_xlabel('Lag', fontweight='bold')
ax6.set_ylabel('Amplitude', fontweight='bold')
ax6.set_title(f'TRF Recovery: Channel {ch_demo}', fontweight='bold')
ax6.legend()
ax6.grid(True, alpha=0.3)

# 7. Predictions vs actual
ax7 = fig.add_subplot(gs[2, 1])
ch_demo = best_channels[0]
sample_range = slice(0, 100)
ax7.plot(y_aligned[sample_range, ch_demo], label='Actual', linewidth=2, alpha=0.8)
ax7.plot(y_pred[sample_range, ch_demo], label='Predicted', linewidth=2, alpha=0.8, linestyle='--')
ax7.set_xlabel('Sample', fontweight='bold')
ax7.set_ylabel('Normalized Activity', fontweight='bold')
ax7.set_title(f'Predictions: Channel {ch_demo}', fontweight='bold')
ax7.legend()
ax7.grid(True, alpha=0.3)

# 8. Summary stats
ax8 = fig.add_subplot(gs[2, 2])
ax8.axis('off')
summary_text = (
    "\nMODEL SUMMARY\n\nDataset:\n"
    "  * {} EEG channels\n".format(n_channels)
    + "  * {} total samples\n".format(eeg.shape[0])
    + "  * {} trials x {} timepoints\n".format(n_trials, n_timepoints)
    + "\nRegularization:\n"
    + "  * Method: Ridge Regression (L2)\n"
    + "  * Optimal alpha: {:.4f}\n".format(optimal_alpha)
    + "  * CV: Time Series Split\n"
    + "\nPerformance:\n"
    + "  * Overall R2: {:.4f}\n".format(overall_r2)
    + "  * Mean channel R2: {:.4f}\n".format(np.mean(channel_r2))
    + "  * Best channel R2: {:.4f}\n".format(np.max(channel_r2))
    + "\nHigh-Dimensional:\n"
    + "  * Features: {}\n".format(X_scaled.shape[1])
    + "  * Samples: {}\n".format(X_scaled.shape[0])
    + "  * Ratio: {:.2f}\n".format(X_scaled.shape[1] / X_scaled.shape[0])
    + "  -> Ridge handles this!\n"
)
ax8.text(0.1, 0.5, summary_text, transform=ax8.transAxes,
         fontfamily='monospace', fontsize=10, verticalalignment='center',
         bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

fig.suptitle('Complete mTRF for EEG Analysis: Stimulus-Response Modeling with Ridge Regression',
             fontsize=14, fontweight='bold', y=0.995)
fig.savefig('figures/07_mtrf_eeg_complete.png', dpi=300, bbox_inches='tight')
plt.show()
print("\n✓ Saved: figures/07_mtrf_eeg_complete.png")"""))

    cells.append(md(r"""## Congratulations!

You have completed the Ridge Regression Tutorial Series!

**You now understand:**
1. **Why** ridge regression — the $p \gg n$ problem and coefficient instability
2. **How** regularization works — the coefficient path and $\alpha$'s role
3. **How to select parameters** — cross-validation for principled $\alpha$ selection
4. **Which method to use** — Ridge vs Lasso vs ElasticNet
5. **How to infer** — bootstrap CIs and permutation tests for regularized models
6. **Time series applications** — lagged features and temporal response functions
7. **Complete neuroscience workflow** — mTRF for EEG analysis

**Key references:**
- Crosse et al. (2016) — "The multivariate temporal response function toolbox" — *Frontiers in Human Neuroscience*
- Hoerl & Kennard (1970) — "Ridge Regression: Biased Estimation for Nonorthogonal Problems" — *Technometrics*
- Hastie, Tibshirani & Friedman — "The Elements of Statistical Learning" (Ch. 3–4)
- James, Witten, Hastie & Tibshirani — "An Introduction to Statistical Learning" (Ch. 6)
"""))

    nb.cells = cells
    return nb


# ===========================================================================
# Main: generate all notebooks
# ===========================================================================

if __name__ == '__main__':
    print("Generating Ridge Regression Tutorial Notebooks...")
    print("=" * 70)

    notebooks = [
        ('00_setup.ipynb', make_00_setup()),
        ('01_ols_vs_ridge_high_dimensional.ipynb', make_01_ols_vs_ridge()),
        ('02_alpha_parameter_tuning.ipynb', make_02_alpha_tuning()),
        ('03_cross_validation_alpha.ipynb', make_03_cv()),
        ('04_ridge_lasso_elasticnet_comparison.ipynb', make_04_comparison()),
        ('05_statistical_inference_ridge.ipynb', make_05_inference()),
        ('06_time_series_ridge_regression.ipynb', make_06_time_series()),
        ('07_mtrf_eeg_application.ipynb', make_07_mtrf()),
    ]

    for filename, nb in notebooks:
        save_notebook(nb, filename)

    print("\n" + "=" * 70)
    print("All notebooks generated successfully!")
    print("=" * 70)
    print("\nNext steps:")
    print("  1. Move original .py files to legacy/ (done separately)")
    print("  2. Update README.md to reference notebooks")
    print("  3. Open notebooks with: jupyter notebook <filename>.ipynb")
