"""
Lesson 4: Ridge vs Lasso vs ElasticNet Comparison

Learning Objectives:
- Compare L2 (Ridge), L1 (Lasso), and combined (ElasticNet) regularization
- Understand when to use each method
- Visualize sparsity vs shrinkage difference

Prerequisites: Lessons 1-3
Estimated time: 1.5-2 hours
"""

import os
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
RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)

def main():
    print("="*70)
    print("LESSON 4: Ridge vs Lasso vs ElasticNet")
    print("="*70)

    # Generate sparse data (many features, only some matter)
    X, y = make_regression(n_samples=200, n_features=50, n_informative=10,
                           n_targets=1, noise=10, random_state=RANDOM_SEED)
    X = StandardScaler().fit_transform(X)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=RANDOM_SEED)

    print("\nDataset: 200 samples, 50 features, 10 informative")
    print("Task: Compare regularization methods\n")

    # Fit all three methods with CV for alpha/lambda selection
    alphas = np.logspace(-2, 2, 100)

    print("Fitting Ridge...")
    ridge_cv = RidgeCV(alphas=alphas, cv=5)
    ridge_cv.fit(X_train, y_train)
    ridge_coef = ridge_cv.coef_
    ridge_mse = mean_squared_error(y_test, ridge_cv.predict(X_test))
    ridge_nonzero = np.sum(ridge_coef != 0)

    print("Fitting Lasso...")
    lasso_cv = LassoCV(alphas=alphas, cv=5, random_state=RANDOM_SEED, max_iter=10000)
    lasso_cv.fit(X_train, y_train)
    lasso_coef = lasso_cv.coef_
    lasso_mse = mean_squared_error(y_test, lasso_cv.predict(X_test))
    lasso_nonzero = np.sum(lasso_coef != 0)

    print("Fitting ElasticNet...")
    elasticnet_cv = ElasticNetCV(alphas=alphas, cv=5, random_state=RANDOM_SEED, max_iter=10000)
    elasticnet_cv.fit(X_train, y_train)
    en_coef = elasticnet_cv.coef_
    en_mse = mean_squared_error(y_test, elasticnet_cv.predict(X_test))
    en_nonzero = np.sum(en_coef != 0)

    # Print results
    print(f"\nResults:")
    print(f"  Ridge (L2):")
    print(f"    - Test MSE: {ridge_mse:.4f}")
    print(f"    - Non-zero coefficients: {ridge_nonzero}/{len(ridge_coef)}")
    print(f"    - Max |coef|: {np.max(np.abs(ridge_coef)):.4f}")
    print(f"  Lasso (L1):")
    print(f"    - Test MSE: {lasso_mse:.4f}")
    print(f"    - Non-zero coefficients: {lasso_nonzero}/{len(lasso_coef)}")
    print(f"    - Max |coef|: {np.max(np.abs(lasso_coef)):.4f}")
    print(f"  ElasticNet (L1+L2):")
    print(f"    - Test MSE: {en_mse:.4f}")
    print(f"    - Non-zero coefficients: {en_nonzero}/{len(en_coef)}")
    print(f"    - Max |coef|: {np.max(np.abs(en_coef)):.4f}")

    # Visualizations
    fig, axes = plt.subplots(2, 2, figsize=get_figure_size('default'))

    # 1. Coefficient comparison
    feature_idx = np.arange(50)
    axes[0, 0].plot(feature_idx, ridge_coef, 'o-', label='Ridge', alpha=0.7, linewidth=2)
    axes[0, 0].plot(feature_idx, lasso_coef, 's-', label='Lasso', alpha=0.7, linewidth=2)
    axes[0, 0].plot(feature_idx, en_coef, '^-', label='ElasticNet', alpha=0.7, linewidth=2)
    axes[0, 0].axhline(0, color='k', linestyle='-', alpha=0.3)
    axes[0, 0].set_xlabel('Feature Index', fontweight='bold')
    axes[0, 0].set_ylabel('Coefficient Value', fontweight='bold')
    axes[0, 0].set_title('Coefficient Comparison', fontweight='bold')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)

    # 2. Coefficient magnitude distribution
    axes[0, 1].hist(np.abs(ridge_coef), bins=20, alpha=0.5, label='Ridge', color='#0077BB')
    axes[0, 1].hist(np.abs(lasso_coef), bins=20, alpha=0.5, label='Lasso', color='#EE7733')
    axes[0, 1].hist(np.abs(en_coef), bins=20, alpha=0.5, label='ElasticNet', color='#009988')
    axes[0, 1].set_xlabel('|Coefficient|', fontweight='bold')
    axes[0, 1].set_ylabel('Frequency', fontweight='bold')
    axes[0, 1].set_title('Coefficient Magnitude Distribution', fontweight='bold')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3, axis='y')

    # 3. Sparsity comparison
    methods = ['Ridge', 'Lasso', 'ElasticNet']
    nonzero_counts = [ridge_nonzero, lasso_nonzero, en_nonzero]
    colors = ['#0077BB', '#EE7733', '#009988']
    axes[1, 0].bar(methods, nonzero_counts, color=colors, alpha=0.7, edgecolor='black')
    axes[1, 0].set_ylabel('# Non-zero Coefficients', fontweight='bold')
    axes[1, 0].set_title('Sparsity: Ridge keeps all vs Lasso zeros out', fontweight='bold')
    axes[1, 0].set_ylim(0, 50)
    for i, v in enumerate(nonzero_counts):
        axes[1, 0].text(i, v + 1, str(v), ha='center', fontweight='bold')
    axes[1, 0].grid(True, alpha=0.3, axis='y')

    # 4. MSE comparison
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
    print("\n✓ Saved: figures/04_method_comparison.png")

    print("\nKEY TAKEAWAYS:")
    print("  - Ridge (L2): Shrinks all coefficients, keeps all features")
    print("  - Lasso (L1): Shrinks + zeros out features (feature selection)")
    print("  - ElasticNet: Combines both (stability of Ridge + sparsity of Lasso)")
    print("  - Use Ridge: When you want to keep all features")
    print("  - Use Lasso: When you want feature selection")
    print("  - Use ElasticNet: When you have many correlated features and want selection")

if __name__ == "__main__":
    main()
