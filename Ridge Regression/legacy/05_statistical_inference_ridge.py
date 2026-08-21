"""
Lesson 5: Statistical Inference with Ridge Regression

Learning Objectives:
- Compute bootstrap confidence intervals for coefficients
- Perform permutation testing for significance
- Understand inference challenges with regularization
- Report results for publications

Prerequisites: Lessons 1-3
Estimated time: 2-3 hours
"""

import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_diabetes
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import sys
sys.path.append('..')
os.makedirs('figures', exist_ok=True)
from utils.plotting_config import set_plot_style, get_figure_size
from utils.stats_utils import bootstrap_coefficients, ridge_confidence_intervals, permutation_test

set_plot_style()
RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)

def main():
    print("="*70)
    print("LESSON 5: Statistical Inference with Ridge Regression")
    print("="*70)

    # Load data
    X, y = load_diabetes(return_X_y=True)
    feature_names = ['Age', 'Sex', 'BMI', 'BP', 'TC', 'LDL', 'HDL', 'TCH', 'LTG', 'Glu']

    X = StandardScaler().fit_transform(X)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=RANDOM_SEED)

    # Fit ridge model with optimal alpha
    from sklearn.linear_model import RidgeCV
    alpha_search = np.logspace(-2, 4, 100)
    ridge_cv = RidgeCV(alphas=alpha_search, cv=5)
    ridge_cv.fit(X_train, y_train)
    alpha = ridge_cv.alpha_

    print(f"\nOptimal α from CV: {alpha:.4f}\n")

    # Bootstrap confidence intervals
    print("Computing bootstrap confidence intervals (1000 samples)...")
    coef, ci_lower, ci_upper = ridge_confidence_intervals(
        X_train, y_train, alpha=alpha, confidence_level=0.95,
        method='bootstrap', n_bootstrap=1000, random_state=RANDOM_SEED
    )

    # Permutation test
    print("Running permutation test (1000 permutations)...")
    obs_stat, p_value, perm_stats = permutation_test(
        X_train, y_train, alpha=alpha, n_permutations=1000, random_state=RANDOM_SEED
    )

    # Results
    print(f"\nBOOTSTRAP CONFIDENCE INTERVALS (95%):")
    print(f"{'Feature':<20} {'Coef':>10} {'[CI Lower':>12} {'CI Upper]':>12} {'Significant':>12}")
    print("-" * 70)

    significant_count = 0
    for i, name in enumerate(feature_names):
        is_sig = not ((ci_lower[i] <= 0) and (ci_upper[i] >= 0))
        if is_sig:
            significant_count += 1
        print(f"{name:<20} {coef[i]:10.4f} {ci_lower[i]:12.4f} {ci_upper[i]:12.4f} {'Yes' if is_sig else 'No':>12}")

    print(f"\nSignificant features (CI doesn't contain 0): {significant_count}/{len(feature_names)}")
    print(f"\nPERMUTATION TEST:")
    print(f"  Observed R² on training data: {obs_stat:.4f}")
    print(f"  P-value (from {1000} permutations): {p_value:.4f}")
    if p_value < 0.05:
        print(f"  → Model is significantly better than chance (p < 0.05)")
    else:
        print(f"  → Model is NOT significantly better than chance (p ≥ 0.05)")

    # Visualizations
    fig, axes = plt.subplots(2, 2, figsize=get_figure_size('default'))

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

    # 2. CI width by feature
    ci_width = ci_upper - ci_lower
    axes[0, 1].barh(feature_names, ci_width, color='#0077BB', alpha=0.7, edgecolor='black')
    axes[0, 1].set_xlabel('CI Width', fontweight='bold')
    axes[0, 1].set_title('Confidence Interval Width (Precision)', fontweight='bold')
    axes[0, 1].grid(True, alpha=0.3, axis='x')

    # 3. Permutation test histogram
    axes[1, 0].hist(perm_stats, bins=30, alpha=0.7, color='#EE7733', edgecolor='black')
    axes[1, 0].axvline(obs_stat, color='green', linestyle='--', linewidth=2.5, label=f'Observed R² = {obs_stat:.3f}')
    axes[1, 0].set_xlabel('R² (from permuted data)', fontweight='bold')
    axes[1, 0].set_ylabel('Frequency', fontweight='bold')
    axes[1, 0].set_title(f'Permutation Test Distribution (p = {p_value:.4f})', fontweight='bold')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3, axis='y')

    # 4. Feature importance with uncertainty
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
    print("\n✓ Saved: figures/05_statistical_inference.png")

    print("\nKEY TAKEAWAYS:")
    print("  - Bootstrap provides non-parametric confidence intervals")
    print("  - CI not containing 0 indicates significance (roughly)")
    print("  - Permutation testing shows model better than chance")
    print("  - Ridge regularization complicates traditional inference")
    print("  - Use bootstrap or permutation tests with regularized models")

if __name__ == "__main__":
    main()
