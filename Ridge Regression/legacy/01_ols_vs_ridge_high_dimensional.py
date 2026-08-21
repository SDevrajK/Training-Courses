"""
Lesson 1: OLS vs Ridge - The High-Dimensional Data Problem

Learning Objectives:
- Understand when OLS regression fails (multicollinearity, high-dimensional data)
- Learn why ridge regression solves these problems
- Visualize coefficient instability in OLS vs stability in Ridge
- Recognize the bias-variance tradeoff

Prerequisites: Basic understanding of linear regression and matrix algebra
Estimated time: 2-3 hours

Scientific Context:
Many real-world datasets have more features than samples (p >> n), especially
in neuroscience, genomics, and signal processing. OLS regression becomes unstable
in these scenarios because the feature matrix approaches singularity. Ridge
regression adds a small penalty to the solution, making it stable and improving
generalization. This lesson demonstrates that fundamental advantage.
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import Ridge, LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
import sys
sys.path.append('..')
os.makedirs('figures', exist_ok=True)
from utils.plotting_config import set_plot_style, get_figure_size, get_colorblind_palette
from utils.data_generators import generate_high_dimensional_data, add_correlated_features

# Set plotting style for consistent visualizations
set_plot_style()

# Fixed random seed for reproducibility
RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)

# Configuration parameters with scientific rationale
# p >> n (200 features, 100 samples): reflects real neuroscience data
# This scenario causes OLS to become unstable and ridge to shine
N_SAMPLES = 100
N_FEATURES = 200
N_INFORMATIVE = 15
ALPHA = 100.0  # Ridge regularization parameter to start with
CORRELATION_STRENGTH = 0.95  # High correlation simulates multicollinearity
TEST_SIZE = 0.3
N_BOOTSTRAP_COEFS = 100  # For visualizing coefficient variability


def generate_data() -> tuple:
    """
    Generate high-dimensional data with multicollinearity.

    Returns
    -------
    X_train : np.ndarray
        Training features (high-dimensional)
    X_test : np.ndarray
        Testing features
    y_train : np.ndarray
        Training target
    y_test : np.ndarray
        Testing target

    Scientific Rationale:
    - p >> n scenario (200 features, 100 samples)
    - Multicollinearity through correlated feature groups
    - These conditions make OLS unstable but ridge robust
    """
    print("="*70)
    print("LESSON 1: OLS vs Ridge - The High-Dimensional Data Problem")
    print("="*70)
    print("\nStep 1: Generating high-dimensional data (p >> n scenario)")
    print(f"  - Samples: {N_SAMPLES}, Features: {N_FEATURES}, Informative: {N_INFORMATIVE}")
    print(f"  - This is typical for EEG (many channels) or genomics (many genes)")

    # Generate base high-dimensional data
    X, y = generate_high_dimensional_data(
        n_samples=N_SAMPLES,
        n_features=N_FEATURES,
        n_informative=N_INFORMATIVE,
        noise_std=1.0,
        correlation_strength=CORRELATION_STRENGTH,
        random_state=RANDOM_SEED
    )

    # Standardize features (critical for ridge regression interpretation)
    # Ridge penalty applies equally to all features, so scaling matters
    scaler = StandardScaler()
    X = scaler.fit_transform(X)

    # Split into train/test
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_SEED
    )

    print(f"\nData generated successfully!")
    print(f"  - Training set: {X_train.shape}")
    print(f"  - Test set: {X_test.shape}")

    return X_train, X_test, y_train, y_test


def visualize_multicollinearity(X_train: np.ndarray) -> None:
    """
    Visualize multicollinearity in the feature matrix.

    Shows correlation heatmap of first 30 features (full heatmap would be too large).

    Scientific Rationale:
    - Multicollinearity (high correlations between features) makes OLS coefficients
      unstable: small changes in data lead to large coefficient changes
    - Ridge regression handles this by shrinking related coefficients together
    """
    print("\n" + "="*70)
    print("Step 2: Visualizing Multicollinearity")
    print("="*70)

    # Compute correlation matrix (subset for visualization)
    n_show = 30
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
    print(f"  ✓ Saved: figures/01_multicollinearity_heatmap.png")

    # Print correlation statistics
    upper_triangle = np.triu(corr_matrix, k=1)
    non_zero_corrs = upper_triangle[upper_triangle != 0]
    print(f"\nCorrelation Statistics (first 30 features):")
    print(f"  - Mean |correlation|: {np.mean(np.abs(non_zero_corrs)):.3f}")
    print(f"  - Max |correlation|: {np.max(np.abs(non_zero_corrs)):.3f}")
    print(f"  - % of pairs with |r| > 0.5: {100*np.mean(np.abs(non_zero_corrs) > 0.5):.1f}%")


def fit_models(X_train: np.ndarray, y_train: np.ndarray,
               X_test: np.ndarray, y_test: np.ndarray) -> tuple:
    """
    Fit OLS and Ridge regression models.

    Returns
    -------
    ols_model : LinearRegression
        Fitted OLS model
    ridge_model : Ridge
        Fitted Ridge model
    y_pred_ols : np.ndarray
        OLS predictions on test set
    y_pred_ridge : np.ndarray
        Ridge predictions on test set
    """
    print("\n" + "="*70)
    print("Step 3: Fitting OLS and Ridge Regression Models")
    print("="*70)

    # Fit OLS
    print(f"\nFitting OLS regression...")
    ols_model = LinearRegression()
    ols_model.fit(X_train, y_train)
    y_pred_ols = ols_model.predict(X_test)
    mse_ols = mean_squared_error(y_test, y_pred_ols)
    r2_ols = r2_score(y_test, y_pred_ols)

    print(f"  ✓ OLS fitted")
    print(f"    - Test MSE: {mse_ols:.3f}")
    print(f"    - Test R²: {r2_ols:.3f}")

    # Fit Ridge
    print(f"\nFitting Ridge regression (α={ALPHA})...")
    ridge_model = Ridge(alpha=ALPHA)
    ridge_model.fit(X_train, y_train)
    y_pred_ridge = ridge_model.predict(X_test)
    mse_ridge = mean_squared_error(y_test, y_pred_ridge)
    r2_ridge = r2_score(y_test, y_pred_ridge)

    print(f"  ✓ Ridge fitted")
    print(f"    - Test MSE: {mse_ridge:.3f}")
    print(f"    - Test R²: {r2_ridge:.3f}")

    print(f"\nPerformance Comparison:")
    print(f"  - OLS MSE / Ridge MSE: {mse_ols/mse_ridge:.2f}x")
    if mse_ridge < mse_ols:
        print(f"  → Ridge is {(1 - mse_ridge/mse_ols)*100:.1f}% better on test set")
    else:
        print(f"  → OLS is {(1 - mse_ols/mse_ridge)*100:.1f}% better on test set")

    return ols_model, ridge_model, y_pred_ols, y_pred_ridge


def visualize_predictions(y_test: np.ndarray, y_pred_ols: np.ndarray,
                         y_pred_ridge: np.ndarray) -> None:
    """
    Compare predictions: OLS vs Ridge.

    Scientific Rationale:
    - Ridge predictions are more stable and often better on test data
    - OLS can overfit in high dimensions, Ridge prevents this
    """
    print("\n" + "="*70)
    print("Step 4: Comparing Predictions")
    print("="*70)

    fig, axes = plt.subplots(1, 2, figsize=get_figure_size('wide'))

    # OLS predictions
    axes[0].scatter(y_test, y_pred_ols, alpha=0.6, s=50, color='#EE7733', edgecolors='black', linewidth=0.5)
    lims = [min(y_test.min(), y_pred_ols.min()), max(y_test.max(), y_pred_ols.max())]
    axes[0].plot(lims, lims, 'k--', alpha=0.5, linewidth=2)
    axes[0].set_xlabel('Actual', fontweight='bold')
    axes[0].set_ylabel('Predicted', fontweight='bold')
    axes[0].set_title(f'OLS Predictions\n(Test R² = {r2_score(y_test, y_pred_ols):.3f})',
                      fontweight='bold', fontsize=12)
    axes[0].grid(True, alpha=0.3)
    axes[0].set_aspect('equal', adjustable='box')

    # Ridge predictions
    axes[1].scatter(y_test, y_pred_ridge, alpha=0.6, s=50, color='#0077BB', edgecolors='black', linewidth=0.5)
    lims = [min(y_test.min(), y_pred_ridge.min()), max(y_test.max(), y_pred_ridge.max())]
    axes[1].plot(lims, lims, 'k--', alpha=0.5, linewidth=2)
    axes[1].set_xlabel('Actual', fontweight='bold')
    axes[1].set_ylabel('Predicted', fontweight='bold')
    axes[1].set_title(f'Ridge Predictions\n(Test R² = {r2_score(y_test, y_pred_ridge):.3f})',
                      fontweight='bold', fontsize=12)
    axes[1].grid(True, alpha=0.3)
    axes[1].set_aspect('equal', adjustable='box')

    fig.suptitle('OLS vs Ridge: Prediction Accuracy on Test Set', fontsize=14, fontweight='bold', y=1.00)
    fig.tight_layout()
    fig.savefig('figures/01_predictions_comparison.png', dpi=300, bbox_inches='tight')
    print(f"  ✓ Saved: figures/01_predictions_comparison.png")


def visualize_coefficient_instability(X_train: np.ndarray, y_train: np.ndarray,
                                      ols_coef: np.ndarray, ridge_coef: np.ndarray) -> None:
    """
    Demonstrate coefficient instability in OLS vs stability in Ridge.

    This is the KEY insight: by refitting on bootstrap samples (subsets with
    replacement), we see how much coefficients vary. OLS has high variance,
    ridge has low variance.

    Scientific Rationale:
    - OLS coefficients are unstable: small data changes → large coefficient changes
    - Ridge coefficients are stable: regularization dampens this sensitivity
    - This is the bias-variance tradeoff: ridge adds bias (shrinkage) but reduces variance
    """
    print("\n" + "="*70)
    print("Step 5: Demonstrating Coefficient Instability")
    print("="*70)
    print(f"\nRefitting models on {N_BOOTSTRAP_COEFS} bootstrap samples to show stability...")

    n_samples = X_train.shape[0]
    ols_coefs = np.zeros((N_BOOTSTRAP_COEFS, N_FEATURES))
    ridge_coefs = np.zeros((N_BOOTSTRAP_COEFS, N_FEATURES))

    for i in range(N_BOOTSTRAP_COEFS):
        # Resample with replacement
        indices = np.random.choice(n_samples, size=n_samples, replace=True)
        X_boot = X_train[indices, :]
        y_boot = y_train[indices]

        # Fit OLS and Ridge
        ols_boot = LinearRegression()
        ols_boot.fit(X_boot, y_boot)
        ols_coefs[i, :] = ols_boot.coef_

        ridge_boot = Ridge(alpha=ALPHA)
        ridge_boot.fit(X_boot, y_boot)
        ridge_coefs[i, :] = ridge_boot.coef_

        if (i + 1) % 20 == 0:
            print(f"  Completed {i + 1}/{N_BOOTSTRAP_COEFS} bootstrap samples")

    print(f"  ✓ Completed bootstrap resampling")

    # Compute coefficient variability
    ols_coef_std = np.std(ols_coefs, axis=0)
    ridge_coef_std = np.std(ridge_coefs, axis=0)

    print(f"\nCoefficient Stability Analysis:")
    print(f"  OLS Coefficient Std Dev:")
    print(f"    - Mean: {np.mean(ols_coef_std):.4f}")
    print(f"    - Median: {np.median(ols_coef_std):.4f}")
    print(f"    - Max: {np.max(ols_coef_std):.4f}")
    print(f"  Ridge Coefficient Std Dev:")
    print(f"    - Mean: {np.mean(ridge_coef_std):.4f}")
    print(f"    - Median: {np.median(ridge_coef_std):.4f}")
    print(f"    - Max: {np.max(ridge_coef_std):.4f}")
    print(f"\n  → Ridge coefficients are {np.mean(ols_coef_std)/np.mean(ridge_coef_std):.1f}x more stable!")

    # Visualize first 50 features with matched y-axis for comparison
    n_show = 50
    fig, axes = plt.subplots(1, 2, figsize=get_figure_size('wide'))

    # OLS coefficient distributions
    for i in range(n_show):
        axes[0].plot(ols_coefs[:, i], alpha=0.1, color='#EE7733')
    axes[0].plot(np.mean(ols_coefs[:, :n_show], axis=0), linewidth=3, color='#EE7733', label='Mean')
    axes[0].set_xlabel('Bootstrap Sample', fontweight='bold')
    axes[0].set_ylabel('Coefficient Value', fontweight='bold')
    axes[0].set_title(f'OLS: High Coefficient Variability\n(first {n_show} features)', fontweight='bold', fontsize=12)
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    # Get y-axis range from OLS (larger range)
    ols_ylim = axes[0].get_ylim()

    # Ridge coefficient distributions
    for i in range(n_show):
        axes[1].plot(ridge_coefs[:, i], alpha=0.1, color='#0077BB')
    axes[1].plot(np.mean(ridge_coefs[:, :n_show], axis=0), linewidth=3, color='#0077BB', label='Mean')
    axes[1].set_xlabel('Bootstrap Sample', fontweight='bold')
    axes[1].set_ylabel('Coefficient Value', fontweight='bold')
    axes[1].set_title(f'Ridge: Low Coefficient Variability\n(first {n_show} features)', fontweight='bold', fontsize=12)
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    # Match y-axis range to OLS so we can see the smaller Ridge coefficients
    axes[1].set_ylim(ols_ylim)

    fig.suptitle('Coefficient Stability Across Bootstrap Samples: OLS vs Ridge',
                 fontsize=14, fontweight='bold', y=1.00)
    fig.tight_layout()
    fig.savefig('figures/01_coefficient_stability.png', dpi=300, bbox_inches='tight')
    print(f"  ✓ Saved: figures/01_coefficient_stability.png")


def visualize_coefficient_magnitudes(ols_coef: np.ndarray, ridge_coef: np.ndarray) -> None:
    """
    Compare coefficient magnitudes: OLS vs Ridge.

    Ridge shrinks coefficients toward zero, while OLS doesn't.
    This shrinkage is the mechanism that provides stability.

    Scientific Rationale:
    - Large coefficients indicate sensitivity to small changes
    - Shrinking coefficients reduces this sensitivity
    - OLS coefficients are often much larger and more varied
    """
    print("\n" + "="*70)
    print("Step 6: Comparing Coefficient Magnitudes")
    print("="*70)

    fig, axes = plt.subplots(2, 2, figsize=get_figure_size('default'))

    # Histogram of coefficient magnitudes
    axes[0, 0].hist(np.abs(ols_coef), bins=30, alpha=0.7, color='#EE7733', edgecolor='black', label='OLS')
    axes[0, 0].hist(np.abs(ridge_coef), bins=30, alpha=0.7, color='#0077BB', edgecolor='black', label='Ridge')
    axes[0, 0].set_xlabel('|Coefficient|', fontweight='bold')
    axes[0, 0].set_ylabel('Frequency', fontweight='bold')
    axes[0, 0].set_title('Distribution of Coefficient Magnitudes', fontweight='bold')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3, axis='y')

    # Scatter: OLS vs Ridge coefficients
    axes[0, 1].scatter(ols_coef, ridge_coef, alpha=0.5, s=30, color='#009988', edgecolors='black', linewidth=0.5)
    lims = [min(ols_coef.min(), ridge_coef.min()), max(ols_coef.max(), ridge_coef.max())]
    axes[0, 1].plot(lims, lims, 'k--', alpha=0.5, linewidth=2, label='OLS = Ridge')
    axes[0, 1].set_xlabel('OLS Coefficient', fontweight='bold')
    axes[0, 1].set_ylabel('Ridge Coefficient', fontweight='bold')
    axes[0, 1].set_title('Coefficient Comparison: All Features', fontweight='bold')
    axes[0, 1].grid(True, alpha=0.3)
    axes[0, 1].legend()

    # Coefficient magnitudes for first 50 features
    feature_indices = np.arange(50)
    axes[1, 0].plot(feature_indices, np.abs(ols_coef[:50]), 'o-', color='#EE7733', label='OLS', linewidth=2, markersize=5)
    axes[1, 0].plot(feature_indices, np.abs(ridge_coef[:50]), 's-', color='#0077BB', label='Ridge', linewidth=2, markersize=5)
    axes[1, 0].set_xlabel('Feature Index', fontweight='bold')
    axes[1, 0].set_ylabel('|Coefficient|', fontweight='bold')
    axes[1, 0].set_title('Coefficient Magnitudes (first 50 features)', fontweight='bold')
    axes[1, 0].grid(True, alpha=0.3)
    axes[1, 0].legend()

    # Histogram of coefficient counts by magnitude
    bins = np.logspace(np.log10(1e-5), np.log10(np.max([np.abs(ols_coef).max(), np.abs(ridge_coef).max()])), 15)
    axes[1, 1].hist(np.abs(ols_coef), bins=bins, alpha=0.7, color='#EE7733', edgecolor='black', label='OLS')
    axes[1, 1].hist(np.abs(ridge_coef), bins=bins, alpha=0.7, color='#0077BB', edgecolor='black', label='Ridge')
    axes[1, 1].set_xscale('log')
    axes[1, 1].set_xlabel('|Coefficient| (log scale)', fontweight='bold')
    axes[1, 1].set_ylabel('Frequency', fontweight='bold')
    axes[1, 1].set_title('Log-Scale Coefficient Magnitude Distribution', fontweight='bold')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3, axis='y')

    fig.suptitle('OLS vs Ridge: Coefficient Magnitude Comparison', fontsize=14, fontweight='bold', y=1.00)
    fig.tight_layout()
    fig.savefig('figures/01_coefficient_magnitudes.png', dpi=300, bbox_inches='tight')
    print(f"  ✓ Saved: figures/01_coefficient_magnitudes.png")

    print(f"\nCoefficient Magnitude Summary:")
    print(f"  OLS:")
    print(f"    - Mean |coef|: {np.mean(np.abs(ols_coef)):.4f}")
    print(f"    - Max |coef|: {np.max(np.abs(ols_coef)):.4f}")
    print(f"  Ridge:")
    print(f"    - Mean |coef|: {np.mean(np.abs(ridge_coef)):.4f}")
    print(f"    - Max |coef|: {np.max(np.abs(ridge_coef)):.4f}")


def main() -> None:
    """Execute complete Lesson 1 workflow."""

    # Step 1: Generate data
    X_train, X_test, y_train, y_test = generate_data()

    # Step 2: Visualize multicollinearity
    visualize_multicollinearity(X_train)

    # Step 3: Fit models
    ols_model, ridge_model, y_pred_ols, y_pred_ridge = fit_models(
        X_train, y_train, X_test, y_test
    )

    # Step 4: Compare predictions
    visualize_predictions(y_test, y_pred_ols, y_pred_ridge)

    # Step 5: Demonstrate coefficient instability
    visualize_coefficient_instability(X_train, y_train, ols_model.coef_, ridge_model.coef_)

    # Step 6: Visualize coefficient magnitudes
    visualize_coefficient_magnitudes(ols_model.coef_, ridge_model.coef_)

    # Print key takeaways
    print("\n" + "="*70)
    print("KEY TAKEAWAYS")
    print("="*70)
    print("""
1. THE PROBLEM: High-Dimensional Data (p >> n)
   - With more features than samples, OLS coefficients become highly unstable
   - Small changes in training data → large changes in coefficients
   - Leads to poor generalization to test data

2. THE SOLUTION: Ridge Regression
   - Adds L2 penalty: minimize ||y - Xβ||² + α||β||²
   - Penalty term shrinks coefficients toward zero
   - Prevents extreme coefficient values

3. THE BENEFIT: Coefficient Stability
   - Ridge coefficients are much more stable across different data samples
   - Reduced variance despite adding small amount of bias
   - Better test performance due to reduced overfitting

4. THE TRADE-OFF: Bias-Variance Tradeoff
   - OLS: Low bias, high variance (unstable, overfit)
   - Ridge: Low bias + small bias penalty, low variance (stable, generalizes better)

5. MULTICOLLINEARITY: Features are Correlated
   - In high-dimensional data, features are often highly correlated
   - OLS struggles with correlated features (coefficients can become huge)
   - Ridge handles multicollinearity naturally through shrinkage

NEXT STEPS:
   → Lesson 2: How does α (alpha) control regularization strength?
   → Lesson 3: How do we find the optimal α using cross-validation?
    """)

    print("\nAll visualizations saved to current directory (01_*.png)")
    print("\n" + "="*70)


if __name__ == "__main__":
    main()
