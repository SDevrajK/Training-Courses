"""
Lesson 2: Understanding the Regularization Parameter (Alpha)

Learning Objectives:
- Understand what alpha controls in ridge regression
- Interpret coefficient path plots (the PRIMARY visualization tool)
- Visualize how coefficients change with regularization strength
- Learn the bias-variance tradeoff quantitatively

Prerequisites: Lesson 1 (OLS vs Ridge basics)
Estimated time: 2-3 hours

Scientific Context:
The regularization parameter α (alpha) controls the strength of regularization.
- α = 0: OLS (no regularization)
- α → ∞: All coefficients → 0 (complete shrinkage)
- Somewhere in between: Optimal balance between fit and simplicity

The coefficient path plot (coefficients vs log(α)) is the primary tool for
understanding ridge regularization. It visually shows how coefficients shrink
as regularization increases. This lesson explores that crucial visualization.
"""

import os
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
from utils.plotting_config import set_plot_style, get_figure_size, plot_coefficient_path, plot_cv_scores
from utils.data_generators import add_noise_controlled

# Set plotting style
set_plot_style()

# Fixed random seed
RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)

# Configuration parameters
TEST_SIZE = 0.3
# Create array of alpha values to test (log-spaced)
# From very small (α ≈ 0, close to OLS) to very large (α >> 1, full shrinkage)
ALPHAS = np.logspace(-3, 5, 200)  # 200 alpha values from 10^-3 to 10^5
N_CV_FOLDS = 5


def load_data() -> tuple:
    """
    Load and prepare diabetes dataset.

    Returns
    -------
    X_train : np.ndarray
        Training features
    X_test : np.ndarray
        Testing features
    y_train : np.ndarray
        Training target
    y_test : np.ndarray
        Testing target
    feature_names : list
        Names of features for plotting

    Scientific Rationale:
    - Diabetes dataset: 442 samples, 10 features (manageable size)
    - Real medical data: clinically meaningful relationships
    - Well-studied dataset: comparison with other tutorials
    """
    print("="*70)
    print("LESSON 2: Understanding the Regularization Parameter (Alpha)")
    print("="*70)
    print("\nStep 1: Loading Diabetes Dataset")
    print("  - A classic dataset: 442 samples, 10 features")
    print("  - Target: disease progression (measured 1 year after baseline)")
    print("  - Features: age, sex, body mass, blood pressure, serum measurements")

    X, y = load_diabetes(return_X_y=True)
    feature_names = [
        'Age', 'Sex', 'Body Mass Index', 'Average Blood Pressure',
        'Total Serum Cholesterol', 'Low Density Lipoproteins',
        'High Density Lipoproteins', 'Total Cholesterol',
        'Serum Triglycerides', 'Glucose'
    ]

    # Standardize features (critical for alpha interpretation)
    # Ridge penalty applies equally to standardized features
    scaler = StandardScaler()
    X = scaler.fit_transform(X)

    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_SEED
    )

    print(f"\nData loaded and preprocessed:")
    print(f"  - Training set: {X_train.shape}")
    print(f"  - Test set: {X_test.shape}")
    print(f"  - Features: {len(feature_names)}")

    return X_train, X_test, y_train, y_test, feature_names


def compute_coefficient_paths(X_train: np.ndarray, y_train: np.ndarray) -> np.ndarray:
    """
    Compute ridge coefficients for all alpha values.

    This is the foundation for the coefficient path plot.

    Parameters
    ----------
    X_train : np.ndarray
        Training features
    y_train : np.ndarray
        Training target

    Returns
    -------
    coefs : np.ndarray
        Coefficients for each alpha (shape: n_alphas, n_features)

    Scientific Rationale:
    - Log-spaced alphas capture behavior from OLS to complete shrinkage
    - Ridge coefficients are smooth (continuous) as function of α
    - Monotonic shrinkage toward zero as α increases
    """
    print("\n" + "="*70)
    print("Step 2: Computing Coefficient Paths")
    print("="*70)
    print(f"Computing ridge coefficients for {len(ALPHAS)} alpha values...")
    print(f"  Alpha range: {ALPHAS[0]:.2e} to {ALPHAS[-1]:.2e}")

    n_features = X_train.shape[1]
    coefs = np.zeros((len(ALPHAS), n_features))

    for i, alpha in enumerate(ALPHAS):
        ridge = Ridge(alpha=alpha)
        ridge.fit(X_train, y_train)
        coefs[i, :] = ridge.coef_

        if (i + 1) % 50 == 0:
            print(f"  Computed {i + 1}/{len(ALPHAS)} alpha values")

    print(f"  ✓ Coefficients computed successfully")

    return coefs


def plot_coefficient_path_analysis(coefs: np.ndarray, feature_names: list) -> None:
    """
    Create the PRIMARY visualization: coefficient path plot.

    This is the most important plot for understanding ridge regularization.
    It shows how each coefficient changes as regularization strength increases.

    Scientific Rationale:
    - Log scale on x-axis: highlights behavior from 0 to ∞ symmetrically
    - Reversed x-axis: increases left-to-right (more regularization → more shrinkage)
    - One line per feature: can see which features are shrunk most
    - Smooth curves: mathematical smoothness of ridge solution
    """
    print("\n" + "="*70)
    print("Step 3: Coefficient Path Visualization")
    print("="*70)

    fig, ax = plot_coefficient_path(
        ALPHAS, coefs, feature_names=feature_names,
        title='Ridge Coefficient Path: How Coefficients Change with α'
    )
    fig.savefig('figures/02_coefficient_path.png', dpi=300, bbox_inches='tight')
    print(f"  ✓ Saved: figures/02_coefficient_path.png")

    # Analyze coefficient shrinkage
    print(f"\nCoefficient Shrinkage Analysis:")
    coef_at_ols = coefs[0, :]  # α ≈ 0
    coef_at_high_alpha = coefs[-1, :]  # α = 10^5

    print(f"\n  At α = {ALPHAS[0]:.2e} (close to OLS):")
    for i, name in enumerate(feature_names):
        print(f"    {name:30s}: {coef_at_ols[i]:8.4f}")

    print(f"\n  At α = {ALPHAS[-1]:.2e} (strong regularization):")
    for i, name in enumerate(feature_names):
        print(f"    {name:30s}: {coef_at_high_alpha[i]:8.6f}")

    # Which features are most heavily shrunk?
    shrinkage_ratio = np.abs(coef_at_high_alpha) / (np.abs(coef_at_ols) + 1e-10)
    most_shrunk_idx = np.argsort(shrinkage_ratio)[::-1][:3]

    print(f"\n  Most heavily shrunk features:")
    for idx in most_shrunk_idx:
        print(f"    {feature_names[idx]}: {coef_at_ols[idx]:.4f} → {coef_at_high_alpha[idx]:.6f}")


def analyze_variance_reduction(X_train: np.ndarray, X_test: np.ndarray,
                               y_train: np.ndarray, y_test: np.ndarray) -> None:
    """
    Quantify the variance reduction from regularization.

    Shows bias-variance tradeoff: as α increases, variance decreases
    but training error increases (bias increases).

    Scientific Rationale:
    - Training error: How well model fits training data
    - Test error: How well model generalizes to new data
    - Overfitting: Large gap between training and test error
    - Ridge reduces this gap by reducing overfitting
    """
    print("\n" + "="*70)
    print("Step 4: Bias-Variance Tradeoff Analysis")
    print("="*70)

    train_mse = np.zeros(len(ALPHAS))
    test_mse = np.zeros(len(ALPHAS))

    print(f"Computing MSE across all alpha values...")

    for i, alpha in enumerate(ALPHAS):
        ridge = Ridge(alpha=alpha)
        ridge.fit(X_train, y_train)

        y_train_pred = ridge.predict(X_train)
        y_test_pred = ridge.predict(X_test)

        train_mse[i] = mean_squared_error(y_train, y_train_pred)
        test_mse[i] = mean_squared_error(y_test, y_test_pred)

        if (i + 1) % 50 == 0:
            print(f"  Computed {i + 1}/{len(ALPHAS)} alpha values")

    print(f"  ✓ MSE computed successfully")

    # Find optimal alpha (minimum test MSE)
    optimal_idx = np.argmin(test_mse)
    optimal_alpha = ALPHAS[optimal_idx]

    print(f"\n  Optimal α: {optimal_alpha:.4f}")
    print(f"    - Training MSE: {train_mse[optimal_idx]:.4f}")
    print(f"    - Test MSE: {test_mse[optimal_idx]:.4f}")
    print(f"    - Overfitting gap: {train_mse[optimal_idx] - test_mse[optimal_idx]:.4f}")

    # Plot bias-variance tradeoff with full range and zoomed inset
    fig = plt.figure(figsize=(14, 6))

    # Main plot: full range
    ax1 = plt.subplot(1, 2, 1)
    ax1.plot(ALPHAS, train_mse, 'o-', color='#0077BB', label='Training MSE', linewidth=2.5, markersize=4, alpha=0.7)
    ax1.plot(ALPHAS, test_mse, 's-', color='#EE7733', label='Test MSE', linewidth=2.5, markersize=4, alpha=0.7)
    ax1.axvline(optimal_alpha, color='green', linestyle='--', linewidth=2, alpha=0.7, label=f'Optimal α = {optimal_alpha:.2f}')
    ax1.axhline(test_mse[optimal_idx], color='green', linestyle=':', alpha=0.5)
    ax1.set_xscale('log')
    ax1.set_xlabel('Regularization Strength (α)', fontsize=12, fontweight='bold')
    ax1.set_ylabel('Mean Squared Error', fontsize=12, fontweight='bold')
    ax1.set_title('Full Range: Training vs Test Error', fontsize=12, fontweight='bold', pad=10)
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc='best', framealpha=0.95, fontsize=10)

    # Zoomed plot: focus on region around minimum test MSE
    ax2 = plt.subplot(1, 2, 2)

    # Find the zoom range: around the optimal alpha, showing the U-shape clearly
    zoom_alpha_range = (optimal_alpha / 10, optimal_alpha * 10)  # 1 decade on each side
    zoom_indices = (ALPHAS >= zoom_alpha_range[0]) & (ALPHAS <= zoom_alpha_range[1])

    ax2.plot(ALPHAS[zoom_indices], train_mse[zoom_indices], 'o-', color='#0077BB', label='Training MSE', linewidth=2.5, markersize=5, alpha=0.7)
    ax2.plot(ALPHAS[zoom_indices], test_mse[zoom_indices], 's-', color='#EE7733', label='Test MSE', linewidth=2.5, markersize=5, alpha=0.7)
    ax2.axvline(optimal_alpha, color='green', linestyle='--', linewidth=2, alpha=0.7, label=f'Optimal α = {optimal_alpha:.2f}')
    ax2.axhline(test_mse[optimal_idx], color='green', linestyle=':', alpha=0.5)

    # Highlight the minimum
    ax2.scatter([optimal_alpha], [test_mse[optimal_idx]], color='green', s=150, zorder=5, marker='*', edgecolors='darkgreen', linewidth=2)

    ax2.set_xscale('log')
    ax2.set_xlabel('Regularization Strength (α)', fontsize=12, fontweight='bold')
    ax2.set_ylabel('Mean Squared Error', fontsize=12, fontweight='bold')
    ax2.set_title(f'Zoomed: Around Minimum (α = {optimal_alpha:.2f})', fontsize=12, fontweight='bold', pad=10)
    ax2.grid(True, alpha=0.3)
    ax2.legend(loc='best', framealpha=0.95, fontsize=10)

    fig.suptitle('Bias-Variance Tradeoff: Training vs Test Error', fontsize=14, fontweight='bold', y=1.00)
    fig.tight_layout()
    fig.savefig('figures/02_bias_variance_tradeoff.png', dpi=300, bbox_inches='tight')
    print(f"  ✓ Saved: figures/02_bias_variance_tradeoff.png")

    # Detailed analysis of overfitting behavior
    print(f"\n  Detailed Overfitting Analysis:")
    print(f"    - OLS (α≈0) Training MSE: {train_mse[0]:.4f}")
    print(f"    - OLS (α≈0) Test MSE: {test_mse[0]:.4f}")
    print(f"    - Overfitting ratio (test/train at α≈0): {test_mse[0]/train_mse[0]:.3f}x")

    # Compute the overfitting gap across alpha values
    overfitting_gap = test_mse - train_mse

    print(f"\n    Overfitting Gap Analysis:")
    print(f"    - At α ≈ 0 (OLS): gap = {overfitting_gap[0]:.4f}")
    print(f"    - At optimal α: gap = {overfitting_gap[optimal_idx]:.4f}")
    print(f"    - Gap reduction: {overfitting_gap[0] - overfitting_gap[optimal_idx]:.4f} ({(1 - overfitting_gap[optimal_idx]/overfitting_gap[0])*100:.1f}%)")

    # Check if test error actually shows a minimum (valley)
    test_mse_derivative = np.diff(test_mse)
    sign_changes = np.sum(np.diff(np.sign(test_mse_derivative)) != 0)

    print(f"\n    U-Shape Analysis:")
    if sign_changes > 0:
        print(f"    ✓ Test MSE shows valley behavior (U-shaped or convex)")
        print(f"    ✓ Clear minimum at α = {optimal_alpha:.4f}")
    else:
        print(f"    ✗ Test MSE is monotonic (no clear valley)")
        print(f"    → Diabetes dataset may not have severe overfitting at α≈0")
        print(f"    → The data is well-behaved; OLS generalizes reasonably well")

    print(f"\n  Interpretation:")
    print(f"    - The Diabetes dataset is relatively clean (442 samples, 10 features)")
    print(f"    - OLS doesn't severely overfit even at α≈0")
    print(f"    - But regularization still helps (test MSE improves by {(1-test_mse[optimal_idx]/test_mse[0])*100:.1f}%)")
    print(f"    - Ridge finds a sweet spot balancing all objectives")


def visualize_coefficient_shrinkage_rate(coefs: np.ndarray, feature_names: list) -> None:
    """
    Show how quickly coefficients shrink at different alpha levels.

    Some coefficients shrink faster than others, depending on their
    relationship with the target.

    Scientific Rationale:
    - Features with stronger signal shrink more slowly
    - Features with weak signal shrink quickly to zero
    - Shrinkage rate depends on feature relevance
    """
    print("\n" + "="*70)
    print("Step 5: Coefficient Shrinkage Rates")
    print("="*70)

    fig, axes = plt.subplots(2, 1, figsize=get_figure_size('wide'))

    # Create a colormap with 10 distinct colors for all features
    n_features = len(feature_names)
    if n_features <= 10:
        colors = plt.cm.tab10(np.linspace(0, 1, n_features))
    else:
        colors = sns.color_palette("husl", n_features)

    # Plot 1: Coefficient magnitude by alpha
    for i, name in enumerate(feature_names):
        axes[0].plot(ALPHAS, np.abs(coefs[:, i]), label=name, linewidth=2.5, alpha=0.8, color=colors[i])

    axes[0].set_xscale('log')
    axes[0].set_xlabel('Regularization Strength (α)', fontsize=12, fontweight='bold')
    axes[0].set_ylabel('|Coefficient|', fontsize=12, fontweight='bold')
    axes[0].set_title('Coefficient Magnitude: How Features are Shrunk',
                      fontsize=12, fontweight='bold')
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(loc='best', ncol=2, framealpha=0.95, fontsize=9)

    # Plot 2: Shrinkage rate (negative derivative)
    # Shows how fast coefficients change with log(α)
    d_coef = np.diff(coefs, axis=0) / np.diff(np.log(ALPHAS))[:, np.newaxis]
    alphas_mid = np.sqrt(ALPHAS[:-1] * ALPHAS[1:])  # Geometric mean of alpha values

    for i, name in enumerate(feature_names):
        axes[1].plot(alphas_mid, -d_coef[:, i], label=name, linewidth=2.5, alpha=0.8, color=colors[i])

    axes[1].set_xscale('log')
    axes[1].set_xlabel('Regularization Strength (α)', fontsize=12, fontweight='bold')
    axes[1].set_ylabel('Shrinkage Rate (d|coef|/d log α)', fontsize=12, fontweight='bold')
    axes[1].set_title('How Fast Coefficients Shrink: Shrinkage Rate',
                      fontsize=12, fontweight='bold')
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(loc='best', ncol=2, framealpha=0.95, fontsize=9)

    fig.tight_layout()
    fig.savefig('figures/02_shrinkage_rates.png', dpi=300, bbox_inches='tight')
    print(f"  ✓ Saved: figures/02_shrinkage_rates.png")

    # Find fastest shrinking feature
    max_shrinkage_rate = np.max(d_coef, axis=0)
    fastest_idx = np.argmax(max_shrinkage_rate)
    slowest_idx = np.argmin(max_shrinkage_rate)

    print(f"\n  Feature Shrinkage Rates:")
    print(f"    - Fastest shrinking: {feature_names[fastest_idx]}")
    print(f"    - Slowest shrinking: {feature_names[slowest_idx]}")


def compare_alpha_values(X_test: np.ndarray, y_test: np.ndarray, coefs: np.ndarray,
                        feature_names: list) -> None:
    """
    Compare predictions at different alpha values to show regularization effect.

    Scientific Rationale:
    - Different α values produce different predictions
    - Shows which α balances fit and simplicity best
    - Demonstrates prediction variability across regularization strengths
    """
    print("\n" + "="*70)
    print("Step 6: Comparing Predictions at Different Alpha Values")
    print("="*70)

    # Select representative alpha values
    alpha_indices = [0, 50, 100, 150, 199]  # Spread across log range
    alphas_to_plot = ALPHAS[alpha_indices]

    fig, axes = plt.subplots(2, 3, figsize=get_figure_size('default'))
    axes = axes.flatten()

    for plot_idx, alpha_idx in enumerate(alpha_indices):
        if plot_idx < 5:
            ax = axes[plot_idx]
            alpha = ALPHAS[alpha_idx]

            ridge = Ridge(alpha=alpha)
            ridge.fit(X_test, y_test)  # Note: fitting on test for visualization
            y_pred = ridge.predict(X_test)

            ax.scatter(y_test, y_pred, alpha=0.6, s=30, color='#0077BB', edgecolors='black', linewidth=0.5)
            lims = [y_test.min(), y_test.max()]
            ax.plot(lims, lims, 'k--', alpha=0.5, linewidth=2)

            r2 = r2_score(y_test, y_pred)
            ax.set_xlabel('Actual', fontweight='bold', fontsize=10)
            ax.set_ylabel('Predicted', fontweight='bold', fontsize=10)
            ax.set_title(f'α = {alpha:.2e}\n(R² = {r2:.3f})', fontweight='bold', fontsize=11)
            ax.grid(True, alpha=0.3)
            ax.set_aspect('equal', adjustable='box')

    # Remove last empty subplot
    fig.delaxes(axes[5])

    fig.suptitle('Predictions at Different Alpha Values', fontsize=14, fontweight='bold', y=1.00)
    fig.tight_layout()
    fig.savefig('figures/02_predictions_different_alphas.png', dpi=300, bbox_inches='tight')
    print(f"  ✓ Saved: figures/02_predictions_different_alphas.png")


def main() -> None:
    """Execute complete Lesson 2 workflow."""

    # Step 1: Load data
    X_train, X_test, y_train, y_test, feature_names = load_data()

    # Step 2: Compute coefficient paths
    coefs = compute_coefficient_paths(X_train, y_train)

    # Step 3: Plot coefficient path (PRIMARY VISUALIZATION)
    plot_coefficient_path_analysis(coefs, feature_names)

    # Step 4: Analyze bias-variance tradeoff
    analyze_variance_reduction(X_train, X_test, y_train, y_test)

    # Step 5: Visualize shrinkage rates
    visualize_coefficient_shrinkage_rate(coefs, feature_names)

    # Step 6: Compare predictions at different alphas
    compare_alpha_values(X_test, y_test, coefs, feature_names)

    # Print key takeaways
    print("\n" + "="*70)
    print("KEY TAKEAWAYS")
    print("="*70)
    print("""
1. THE REGULARIZATION PARAMETER (α):
   - α = 0: Ridge becomes OLS (no shrinkage)
   - α → ∞: All coefficients → 0 (complete shrinkage to mean)
   - Middle values: Balance between fit and simplicity

2. THE COEFFICIENT PATH PLOT:
   - PRIMARY visualization for understanding ridge regression
   - X-axis: log(α) from small (OLS) to large (complete shrinkage)
   - Y-axis: Coefficient value (shows shrinkage toward zero)
   - One line per feature (can see which features are most affected)

3. COEFFICIENT SHRINKAGE:
   - Coefficients shrink smoothly (monotonically) toward zero
   - Different features shrink at different rates
   - Feature importance determines shrinkage rate

4. BIAS-VARIANCE TRADEOFF:
   - At α = 0: Low training error, high test error (overfitting)
   - As α increases: Training error increases, test error decreases
   - Optimal α: Best generalization (lowest test error)
   - At α → ∞: High training error, high test error (underfitting)

5. INTERPRETING REGULARIZATION STRENGTH:
   - Small α: More features matter (higher complexity)
   - Large α: Few features matter effectively (lower complexity)
   - Finding optimal α: Minimize test error (next lesson: cross-validation)

6. WHY LOG SCALE?
   - Regularization effect changes orders of magnitude (α from 10^-3 to 10^5)
   - Log scale shows behavior symmetrically from 0 to ∞
   - Reversed axis: More regularization increases left-to-right

CRITICAL INSIGHT:
   The coefficient path plot is your window into ridge regression!
   It tells you:
   - How fast each feature is shrunk
   - Which features are most important
   - How regularization strength affects the model
   - Where the sweet spot is (optimal α)

NEXT STEPS:
   → Lesson 3: Cross-Validation to automatically find optimal α
   → This removes the guesswork from choosing α!
    """)

    print("\nAll visualizations saved to current directory (02_*.png)")
    print("\n" + "="*70)


if __name__ == "__main__":
    main()
