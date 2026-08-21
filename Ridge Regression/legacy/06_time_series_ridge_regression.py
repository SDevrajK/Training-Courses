"""
Lesson 6: Time Series Ridge Regression

Learning Objectives:
- Create lagged features for temporal prediction
- Implement time series cross-validation
- Apply ridge regression to temporal data
- Foundation for EEG analysis (Lesson 7)

Prerequisites: Lessons 1-3
Estimated time: 2-3 hours
"""

import os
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
RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)

def main():
    print("="*70)
    print("LESSON 6: Time Series Ridge Regression")
    print("="*70)

    # Generate time series data
    print("\nGenerating synthetic time series with temporal dependencies...")
    n_samples = 500
    stimulus, response, true_trf = generate_time_series(
        n_samples=n_samples, n_features=3, n_lags=10, noise_std=0.5, random_state=RANDOM_SEED
    )

    print(f"  - Stimulus shape: {stimulus.shape}")
    print(f"  - Response shape: {response.shape}")
    print(f"  - True TRF (temporal response function) shape: {true_trf.shape}")

    # Create lagged features
    print("\nCreating lagged features for temporal regression...")
    X_lagged, y_aligned = create_lagged_features(stimulus, response, n_lags=10)
    print(f"  - Lagged features shape: {X_lagged.shape}")
    print(f"  - Aligned response shape: {y_aligned.shape}")

    # Standardize
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_lagged)

    # Time series cross-validation (critical for temporal data!)
    print("\nFitting ridge with time series cross-validation...")
    alphas = np.logspace(-2, 2, 50)
    tscv = TimeSeriesSplit(n_splits=5)

    # Manual CV for time series
    cv_scores = []
    for alpha in alphas:
        fold_scores = []
        for train_idx, test_idx in tscv.split(X_scaled):
            X_train = X_scaled[train_idx]
            y_train = y_aligned[train_idx]
            X_test = X_scaled[test_idx]
            y_test = y_aligned[test_idx]

            ridge = Ridge(alpha=alpha)
            ridge.fit(X_train, y_train)
            mse = mean_squared_error(y_test, ridge.predict(X_test))
            fold_scores.append(mse)

        cv_scores.append(np.mean(fold_scores))

    optimal_idx = np.argmin(cv_scores)
    optimal_alpha = alphas[optimal_idx]

    print(f"  ✓ Optimal α from time series CV: {optimal_alpha:.4f}")

    # Fit final model
    ridge_final = Ridge(alpha=optimal_alpha)
    ridge_final.fit(X_scaled, y_aligned)

    # Extract temporal response function (TRF)
    print("\nExtracting Temporal Response Functions...")
    estimated_trf = ridge_final.coef_.reshape(10, 3)  # 10 lags, 3 features
    print(f"  - Estimated TRF shape: {estimated_trf.shape}")

    # Visualizations
    fig, axes = plt.subplots(2, 2, figsize=get_figure_size('default'))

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

    # 3. True vs Estimated TRF (first feature)
    lags = np.arange(10)
    axes[1, 0].plot(lags, true_trf[:, 0], 'o-', label='True TRF', linewidth=2, markersize=6, color='#EE7733')
    axes[1, 0].plot(lags, estimated_trf[:, 0], 's-', label='Estimated TRF', linewidth=2, markersize=6, color='#0077BB')
    axes[1, 0].set_xlabel('Lag (time steps)', fontweight='bold')
    axes[1, 0].set_ylabel('TRF Coefficient', fontweight='bold')
    axes[1, 0].set_title('Temporal Response Function (Feature 1)', fontweight='bold')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)

    # 4. All TRFs
    for feat_idx in range(3):
        axes[1, 1].plot(lags, estimated_trf[:, feat_idx], 'o-', label=f'Feature {feat_idx}',
                       linewidth=2, markersize=5, alpha=0.8)
    axes[1, 1].set_xlabel('Lag (time steps)', fontweight='bold')
    axes[1, 1].set_ylabel('TRF Coefficient', fontweight='bold')
    axes[1, 1].set_title('All Temporal Response Functions', fontweight='bold')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)

    fig.suptitle('Time Series Ridge Regression: Temporal Response Functions', fontsize=14, fontweight='bold', y=1.00)
    fig.tight_layout()
    fig.savefig('figures/06_time_series_ridge.png', dpi=300, bbox_inches='tight')
    print("✓ Saved: figures/06_time_series_ridge.png")

    print("\nKEY TAKEAWAYS:")
    print("  - Lagged features capture temporal dependencies")
    print("  - Time series CV: train on past, test on future (prevents data leakage)")
    print("  - TRF shows how past stimulus values affect current response")
    print("  - Ridge regression stabilizes TRF estimates from noisy data")
    print("  - Foundation for EEG/mTRF analysis where temporal lags are crucial")

if __name__ == "__main__":
    main()
