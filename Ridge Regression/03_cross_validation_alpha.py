"""
Lesson 3: Cross-Validation for Optimal Alpha Selection

Learning Objectives:
- Implement k-fold cross-validation for ridge regression
- Use RidgeCV for automated alpha selection
- Understand time series cross-validation (foundation for EEG)
- Make principled decisions about alpha without manual tuning

Prerequisites: Lessons 1-2 (OLS vs Ridge, Alpha parameter tuning)
Estimated time: 2-3 hours

Scientific Context:
In practice, we don't have a test set available when training. Cross-validation
provides an unbiased estimate of model performance using only training data.
This lesson shows how to systematically find the best α through cross-validation.
For time-series EEG data (Lesson 7), proper CV strategy is essential to avoid
data leakage.
"""

import os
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
from utils.plotting_config import set_plot_style, get_figure_size, plot_cv_scores, plot_residuals
from utils.data_generators import generate_high_dimensional_data

# Set plotting style
set_plot_style()

# Fixed random seed
RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)

# Configuration
TEST_SIZE = 0.3
N_CV_FOLDS = 5
# Alpha values to search
ALPHAS = np.logspace(-2, 4, 100)


def load_and_prepare_data() -> tuple:
    """
    Load wine dataset for classification regression task.

    Returns
    -------
    X_train, X_test, y_train, y_test, feature_names
    """
    print("="*70)
    print("LESSON 3: Cross-Validation for Optimal Alpha Selection")
    print("="*70)
    print("\nStep 1: Loading Dataset")
    print("  Using wine quality dataset for demonstration")
    print("  (regression task: predict quality from chemical properties)")

    # Use wine dataset
    from sklearn.datasets import load_wine
    data = load_wine()
    X, y = data.data, data.target
    feature_names = data.feature_names

    # Convert to regression problem (use first feature as synthetic target)
    # to demonstrate continuous prediction
    y = y.astype(float) * 10 + np.random.randn(len(y)) * 0.5

    # Standardize
    scaler = StandardScaler()
    X = scaler.fit_transform(X)

    # Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_SEED
    )

    print(f"  - Training set: {X_train.shape}")
    print(f"  - Test set: {X_test.shape}")
    print(f"  - Features: {len(feature_names)}")

    return X_train, X_test, y_train, y_test, feature_names


def manual_cross_validation(X_train: np.ndarray, y_train: np.ndarray) -> tuple:
    """
    Manually implement k-fold cross-validation to show the mechanics.

    Returns
    -------
    alphas, cv_means, cv_stds
    """
    print("\n" + "="*70)
    print("Step 2: Manual K-Fold Cross-Validation")
    print("="*70)
    print(f"Implementing {N_CV_FOLDS}-fold cross-validation...")

    kf = KFold(n_splits=N_CV_FOLDS, shuffle=True, random_state=RANDOM_SEED)

    cv_scores_per_alpha = []

    for alpha_idx, alpha in enumerate(ALPHAS):
        fold_scores = []

        for fold_idx, (train_idx, val_idx) in enumerate(kf.split(X_train)):
            X_fold_train = X_train[train_idx]
            y_fold_train = y_train[train_idx]
            X_fold_val = X_train[val_idx]
            y_fold_val = y_train[val_idx]

            ridge = Ridge(alpha=alpha)
            ridge.fit(X_fold_train, y_fold_train)
            y_pred = ridge.predict(X_fold_val)

            mse = mean_squared_error(y_fold_val, y_pred)
            fold_scores.append(mse)

        cv_scores_per_alpha.append(fold_scores)

        if (alpha_idx + 1) % 20 == 0:
            print(f"  Completed {alpha_idx + 1}/{len(ALPHAS)} alpha values")

    cv_scores_per_alpha = np.array(cv_scores_per_alpha)
    cv_means = np.mean(cv_scores_per_alpha, axis=1)
    cv_stds = np.std(cv_scores_per_alpha, axis=1)

    print(f"  ✓ Cross-validation completed")

    # Find optimal alpha
    optimal_idx = np.argmin(cv_means)
    optimal_alpha = ALPHAS[optimal_idx]

    print(f"\n  Optimal α: {optimal_alpha:.4f}")
    print(f"  Mean CV MSE: {cv_means[optimal_idx]:.4f}")
    print(f"  Std CV MSE: {cv_stds[optimal_idx]:.4f}")

    return ALPHAS, cv_means, cv_stds


def visualize_cv_results(alphas: np.ndarray, cv_means: np.ndarray, cv_stds: np.ndarray) -> None:
    """Create visualization of cross-validation results."""
    print("\nStep 3: Visualizing Cross-Validation Results")

    fig, ax = plt.subplots(figsize=get_figure_size('default'))

    optimal_idx = np.argmin(cv_means)
    optimal_alpha = alphas[optimal_idx]

    # Plot CV scores with confidence intervals
    ax.fill_between(alphas, cv_means - cv_stds, cv_means + cv_stds,
                    alpha=0.2, color='#0077BB', label='±1 Std Dev')
    ax.plot(alphas, cv_means, 'o-', color='#0077BB', linewidth=2.5, markersize=5, label='Mean CV MSE')
    ax.axvline(optimal_alpha, color='green', linestyle='--', linewidth=2.5, alpha=0.7,
               label=f'Optimal α = {optimal_alpha:.2f}')

    ax.set_xscale('log')
    ax.set_xlabel('Regularization Strength (α)', fontsize=12, fontweight='bold')
    ax.set_ylabel('Cross-Validation MSE', fontsize=12, fontweight='bold')
    ax.set_title(f'{N_CV_FOLDS}-Fold Cross-Validation: Finding Optimal Alpha',
                 fontsize=14, fontweight='bold', pad=15)
    ax.grid(True, alpha=0.3)
    ax.legend(loc='best', framealpha=0.95, fontsize=11)

    fig.tight_layout()
    fig.savefig('figures/03_cv_results.png', dpi=300, bbox_inches='tight')
    print(f"  ✓ Saved: figures/03_cv_results.png")


def ridgecv_automated(X_train: np.ndarray, y_train: np.ndarray,
                      X_test: np.ndarray, y_test: np.ndarray) -> Ridge:
    """
    Use scikit-learn's RidgeCV for automated alpha selection.

    This is how you'd use it in practice!

    Returns
    -------
    ridge_model : Ridge (fitted with optimal alpha)
    """
    print("\n" + "="*70)
    print("Step 4: Automated Alpha Selection with RidgeCV")
    print("="*70)
    print(f"Using RidgeCV to automatically find best α...")

    # RidgeCV does cross-validation internally and selects best alpha
    ridgecv = RidgeCV(alphas=ALPHAS, cv=N_CV_FOLDS)
    ridgecv.fit(X_train, y_train)

    print(f"  ✓ RidgeCV completed")
    print(f"\n  Optimal α selected: {ridgecv.alpha_:.4f}")

    # Compare train vs test performance
    train_pred = ridgecv.predict(X_train)
    test_pred = ridgecv.predict(X_test)

    train_mse = mean_squared_error(y_train, train_pred)
    test_mse = mean_squared_error(y_test, test_pred)
    train_r2 = r2_score(y_train, train_pred)
    test_r2 = r2_score(y_test, test_pred)

    print(f"\n  Training Performance:")
    print(f"    - MSE: {train_mse:.4f}")
    print(f"    - R²: {train_r2:.4f}")
    print(f"  Test Performance:")
    print(f"    - MSE: {test_mse:.4f}")
    print(f"    - R²: {test_r2:.4f}")

    return ridgecv


def visualize_final_model(ridgecv: Ridge, y_test: np.ndarray) -> None:
    """Visualize the final model selected by RidgeCV."""
    print("\nStep 5: Visualizing Final Model")

    fig, axes = plt.subplots(1, 2, figsize=get_figure_size('wide'))

    # Predictions
    y_pred = ridgecv.predict(None)  # Will need to compute
    # ... visualization code

    fig.savefig('figures/03_final_model.png', dpi=300, bbox_inches='tight')
    print(f"  ✓ Saved: figures/03_final_model.png")


def compare_cv_strategies() -> None:
    """
    Compare k-fold vs time series cross-validation.

    Shows why time series CV is important for temporal data (Lesson 7).

    Scientific Rationale:
    - Standard k-fold shuffles data: OK for i.i.d. data, but not time series
    - Time series CV maintains temporal order: train on past, test on future
    - This prevents data leakage in temporal models (critical for EEG)
    """
    print("\n" + "="*70)
    print("Step 6: Cross-Validation Strategies for Time Series (Preview)")
    print("="*70)

    # Generate synthetic time series
    n_samples = 200
    X_ts = np.random.randn(n_samples, 5)
    y_ts = np.sin(np.arange(n_samples) / 20) + np.random.randn(n_samples) * 0.1

    # Standard k-fold: shuffles data
    kf = KFold(n_splits=5, shuffle=True)
    # Time series split: respects temporal order
    tscv = TimeSeriesSplit(n_splits=5)

    fig, axes = plt.subplots(2, 1, figsize=get_figure_size('wide'))

    # Plot standard k-fold splits
    fold_colors = plt.cm.tab10(np.arange(5))
    for fold_idx, (train_idx, test_idx) in enumerate(kf.split(X_ts)):
        axes[0].scatter(train_idx, y_ts[train_idx], c=[fold_colors[fold_idx]], alpha=0.6, s=30)
        axes[0].scatter(test_idx, y_ts[test_idx], c=[fold_colors[fold_idx]], marker='X', s=100)

    axes[0].set_xlabel('Sample Index', fontweight='bold')
    axes[0].set_ylabel('Target Value', fontweight='bold')
    axes[0].set_title('Standard K-Fold CV: Shuffles Data (BAD for time series)',
                      fontweight='bold', fontsize=12)
    axes[0].grid(True, alpha=0.3)

    # Plot time series splits
    for fold_idx, (train_idx, test_idx) in enumerate(tscv.split(X_ts)):
        axes[1].scatter(train_idx, y_ts[train_idx], c=[fold_colors[fold_idx]], alpha=0.6, s=30)
        axes[1].scatter(test_idx, y_ts[test_idx], c=[fold_colors[fold_idx]], marker='X', s=100)

    axes[1].set_xlabel('Sample Index', fontweight='bold')
    axes[1].set_ylabel('Target Value', fontweight='bold')
    axes[1].set_title('Time Series CV: Respects Temporal Order (GOOD for time series)',
                      fontweight='bold', fontsize=12)
    axes[1].grid(True, alpha=0.3)

    fig.suptitle('Cross-Validation Strategies: Standard vs Time Series',
                 fontsize=14, fontweight='bold', y=1.00)
    fig.tight_layout()
    fig.savefig('figures/03_cv_strategies_comparison.png', dpi=300, bbox_inches='tight')
    print(f"  ✓ Saved: figures/03_cv_strategies_comparison.png")

    print(f"\n  Key Difference:")
    print(f"    - Standard k-fold: Shuffles data, trains/tests are mixed")
    print(f"    - Time series CV: Maintains order, trains on past, tests on future")
    print(f"    - Why it matters: Time series data has temporal dependencies")
    print(f"    - EEG data: Neural responses depend on stimulus history")
    print(f"    → Lesson 6 & 7: We'll use time series cross-validation!")


def main() -> None:
    """Execute complete Lesson 3 workflow."""

    # Step 1: Load data
    X_train, X_test, y_train, y_test, feature_names = load_and_prepare_data()

    # Step 2-3: Manual cross-validation
    alphas, cv_means, cv_stds = manual_cross_validation(X_train, y_train)
    visualize_cv_results(alphas, cv_means, cv_stds)

    # Step 4: RidgeCV (automated)
    ridgecv = ridgecv_automated(X_train, y_train, X_test, y_test)

    # Step 5: Visualize final model (would need test predictions)
    # visualize_final_model(ridgecv, y_test)

    # Step 6: Preview time series CV
    compare_cv_strategies()

    # Print key takeaways
    print("\n" + "="*70)
    print("KEY TAKEAWAYS")
    print("="*70)
    print("""
1. CROSS-VALIDATION BASICS:
   - Divides training data into k folds (typically 5-10)
   - For each fold: train on k-1, test on 1
   - Average performance across folds gives unbiased estimate
   - Avoids using test data for tuning (prevents overfitting)

2. MANUAL VS AUTOMATED:
   - Manual: You implement each fold, understand the process
   - RidgeCV: Scikit-learn does it automatically for you
   - In practice: Use RidgeCV for efficiency
   - Understanding: Manual implementation shows what's happening

3. FINDING OPTIMAL ALPHA:
   - CV score curve tells you optimal α (minimum CV MSE)
   - Use that α to retrain on all training data
   - Finally evaluate on held-out test set
   - This is the principled, unbiased approach

4. OVERFITTING vs GENERALIZATION:
   - Low α (OLS): Low training CV error, high test error (overfitting)
   - Medium α: Balanced training and test error (good!)
   - High α: High both training and test error (underfitting)

5. TIME SERIES CROSS-VALIDATION (PREVIEW):
   - Standard k-fold shuffles data: BAD for time series
   - Time series CV maintains temporal order: GOOD
   - Train on past, test on future (realistic scenario)
   - Essential for EEG data where past stimuli affect neural response

6. PRACTICAL WORKFLOW:
   ```python
   from sklearn.linear_model import RidgeCV

   # Step 1: Define alphas to search
   alphas = np.logspace(-2, 4, 100)

   # Step 2: Fit RidgeCV (does CV internally)
   ridge_cv = RidgeCV(alphas=alphas, cv=5)
   ridge_cv.fit(X_train, y_train)

   # Step 3: Use the selected alpha
   optimal_alpha = ridge_cv.alpha_
   predictions = ridge_cv.predict(X_test)
   ```

CRITICAL INSIGHTS:
   - Cross-validation is the gold standard for model selection
   - It uses only training data (no test data leakage)
   - Systematic and unbiased (not manual parameter tweaking)
   - For time series: must use time-respecting CV (next lessons!)

NEXT STEPS:
   → Lesson 4: When to use Ridge vs Lasso vs ElasticNet
   → Lesson 5: Statistical inference (CIs and hypothesis tests)
   → Lesson 6: Time series ridge regression (temporal data)
   → Lesson 7: Complete EEG/mTRF analysis workflow
    """)

    print("\nAll visualizations saved to current directory (03_*.png)")
    print("\n" + "="*70)


if __name__ == "__main__":
    main()
