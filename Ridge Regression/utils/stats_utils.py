"""
Statistical Inference Utilities

Functions for computing confidence intervals, hypothesis tests,
and other statistical measures for ridge regression coefficients.
"""

import numpy as np
from scipy import stats as scipy_stats
from typing import Tuple, Optional


def bootstrap_coefficients(
    X: np.ndarray,
    y: np.ndarray,
    alpha: float = 1.0,
    n_bootstrap: int = 1000,
    random_state: int = 42
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute bootstrap samples of ridge regression coefficients.

    Estimates confidence intervals by resampling the data with replacement
    and refitting the model. This non-parametric approach doesn't assume
    normality of residuals.

    Parameters
    ----------
    X : np.ndarray
        Feature matrix (n_samples, n_features)
    y : np.ndarray
        Target vector (n_samples,)
    alpha : float
        Ridge regularization parameter
    n_bootstrap : int
        Number of bootstrap samples
    random_state : int
        Random seed

    Returns
    -------
    coef_mean : np.ndarray
        Mean coefficient estimates across bootstraps
    coef_std : np.ndarray
        Standard deviation of coefficients
    coef_samples : np.ndarray
        All bootstrap coefficient samples (n_bootstrap, n_features)

    Notes
    -----
    Scientific Rationale:
    - Bootstrap provides non-parametric confidence intervals
    - Works without assumptions about error distribution
    - Computationally intensive but conceptually clean
    - Industry standard for statistical inference in ML
    """
    from sklearn.linear_model import Ridge

    np.random.seed(random_state)
    n_samples, n_features = X.shape

    coef_samples = np.zeros((n_bootstrap, n_features))

    for i in range(n_bootstrap):
        # Resample with replacement
        indices = np.random.choice(n_samples, size=n_samples, replace=True)
        X_boot = X[indices, :]
        y_boot = y[indices]

        # Fit ridge regression on bootstrap sample
        ridge = Ridge(alpha=alpha)
        ridge.fit(X_boot, y_boot)
        coef_samples[i, :] = ridge.coef_

    coef_mean = coef_samples.mean(axis=0)
    coef_std = coef_samples.std(axis=0)

    return coef_mean, coef_std, coef_samples


def ridge_confidence_intervals(
    X: np.ndarray,
    y: np.ndarray,
    alpha: float = 1.0,
    confidence_level: float = 0.95,
    method: str = 'bootstrap',
    n_bootstrap: int = 1000,
    random_state: int = 42
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute confidence intervals for ridge regression coefficients.

    Parameters
    ----------
    X : np.ndarray
        Feature matrix
    y : np.ndarray
        Target vector
    alpha : float
        Ridge regularization parameter
    confidence_level : float
        Confidence level (e.g., 0.95 for 95% CI)
    method : str
        'bootstrap' (default) or 'analytical'
    n_bootstrap : int
        Number of bootstrap samples (if method='bootstrap')
    random_state : int
        Random seed

    Returns
    -------
    coef : np.ndarray
        Point estimates of coefficients
    ci_lower : np.ndarray
        Lower confidence interval bounds
    ci_upper : np.ndarray
        Upper confidence interval bounds

    Notes
    -----
    Scientific Rationale:
    - CIs quantify uncertainty in coefficient estimates
    - Bootstrap method is robust and makes fewer assumptions
    - Allows hypothesis testing: CI excludes 0 → significant effect
    - Critical for publication-quality inference
    """
    from sklearn.linear_model import Ridge

    # Point estimate
    ridge = Ridge(alpha=alpha)
    ridge.fit(X, y)
    coef = ridge.coef_

    if method == 'bootstrap':
        coef_mean, coef_std, coef_samples = bootstrap_coefficients(
            X, y, alpha=alpha, n_bootstrap=n_bootstrap, random_state=random_state
        )

        # Percentile method
        alpha_level = (1 - confidence_level) / 2
        ci_lower = np.percentile(coef_samples, alpha_level * 100, axis=0)
        ci_upper = np.percentile(coef_samples, (1 - alpha_level) * 100, axis=0)

    elif method == 'analytical':
        # Analytical CIs using residual variance
        n_samples, n_features = X.shape
        y_pred = ridge.predict(X)
        residuals = y - y_pred
        mse = np.sum(residuals ** 2) / (n_samples - n_features)

        # Effective degrees of freedom for ridge
        edf = np.sum(np.linalg.svd(X)[1] ** 2 / (np.linalg.svd(X)[1] ** 2 + alpha))

        # Approximate standard errors
        try:
            X_inv = np.linalg.inv(X.T @ X + alpha * np.eye(n_features))
            se = np.sqrt(np.diag(X_inv) * mse)
        except np.linalg.LinAlgError:
            # Fallback if matrix is singular
            se = np.ones(n_features) * np.sqrt(mse)

        # t-distribution CIs
        t_crit = scipy_stats.t.ppf((1 + confidence_level) / 2, n_samples - edf)
        ci_lower = coef - t_crit * se
        ci_upper = coef + t_crit * se

    else:
        raise ValueError(f"Unknown method: {method}")

    return coef, ci_lower, ci_upper


def permutation_test(
    X: np.ndarray,
    y: np.ndarray,
    alpha: float = 1.0,
    n_permutations: int = 1000,
    test_statistic: str = 'r2',
    random_state: int = 42
) -> Tuple[float, float, np.ndarray]:
    """
    Permutation test for ridge regression significance.

    Tests whether model performance is significantly better than chance
    by permuting the target and comparing to the original performance.

    Parameters
    ----------
    X : np.ndarray
        Feature matrix
    y : np.ndarray
        Target vector
    alpha : float
        Ridge regularization parameter
    n_permutations : int
        Number of permutations
    test_statistic : str
        'r2' or 'mse' - which statistic to test
    random_state : int
        Random seed

    Returns
    -------
    observed_stat : float
        Test statistic on original data
    p_value : float
        P-value (proportion of permutations >= observed)
    permutation_stats : np.ndarray
        Test statistics from all permutations

    Notes
    -----
    Scientific Rationale:
    - Permutation test makes no distributional assumptions
    - P-value directly interpretable as proportion of random results >= observed
    - More conservative than parametric tests
    - Ideal for regularized models where inference is complicated
    """
    from sklearn.linear_model import Ridge
    from sklearn.metrics import r2_score

    np.random.seed(random_state)

    ridge = Ridge(alpha=alpha)
    ridge.fit(X, y)
    y_pred_original = ridge.predict(X)

    # Compute test statistic on original data
    if test_statistic == 'r2':
        observed_stat = r2_score(y, y_pred_original)
    elif test_statistic == 'mse':
        observed_stat = -np.mean((y - y_pred_original) ** 2)
    else:
        raise ValueError(f"Unknown test_statistic: {test_statistic}")

    # Permutation test
    permutation_stats = np.zeros(n_permutations)
    for i in range(n_permutations):
        y_permuted = np.random.permutation(y)
        ridge.fit(X, y_permuted)
        y_pred_perm = ridge.predict(X)

        if test_statistic == 'r2':
            permutation_stats[i] = r2_score(y_permuted, y_pred_perm)
        else:  # mse
            permutation_stats[i] = -np.mean((y_permuted - y_pred_perm) ** 2)

    # Compute p-value
    p_value = np.mean(permutation_stats >= observed_stat)

    return observed_stat, p_value, permutation_stats


def effective_degrees_of_freedom(
    X: np.ndarray,
    alpha: float = 1.0
) -> float:
    """
    Compute effective degrees of freedom for ridge regression.

    Ridge regression has fewer effective degrees of freedom than OLS
    because of the regularization penalty. This affects:
    - Standard error calculations
    - Hypothesis tests
    - Model complexity metrics (AIC, BIC)

    Parameters
    ----------
    X : np.ndarray
        Feature matrix (n_samples, n_features)
    alpha : float
        Ridge regularization parameter

    Returns
    -------
    edf : float
        Effective degrees of freedom

    Notes
    -----
    Scientific Rationale:
    - trace(X(X'X + αI)⁻¹X') gives effective df
    - α=0 → edf=p (OLS)
    - α→∞ → edf→0 (all predictions shrink to mean)
    - Needed for proper inference and model comparison
    """
    # Singular Value Decomposition
    _, s, _ = np.linalg.svd(X, full_matrices=False)

    # Effective degrees of freedom: sum of s²/(s²+α)
    edf = np.sum(s ** 2 / (s ** 2 + alpha))

    return edf


def ridge_significance_test(
    coef: np.ndarray,
    ci_lower: np.ndarray,
    ci_upper: np.ndarray,
    confidence_level: float = 0.95
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Test which coefficients are significantly different from zero.

    Parameters
    ----------
    coef : np.ndarray
        Coefficient estimates
    ci_lower : np.ndarray
        Lower confidence interval bounds
    ci_upper : np.ndarray
        Upper confidence interval bounds
    confidence_level : float
        Confidence level used (for reporting)

    Returns
    -------
    significant : np.ndarray
        Boolean array indicating significant coefficients
    p_values : np.ndarray
        Approximate p-values (interpolated from CI)

    Notes
    -----
    - Coefficient is significant if its CI doesn't contain 0
    - P-value estimated from CI overlap with [0, 0]
    """
    # Check if zero is in confidence interval
    significant = ~((ci_lower <= 0) & (ci_upper >= 0))

    # Approximate p-value from CI overlap
    # If coef is more extreme, p-value is smaller
    z_scores = np.abs(coef) / np.maximum(np.abs(ci_upper), np.abs(ci_lower) + 1e-10)
    p_values = 2 * (1 - scipy_stats.norm.cdf(z_scores))

    return significant, p_values


def feature_importance_ranking(
    coef: np.ndarray,
    coef_std: np.ndarray,
    feature_names: Optional[list] = None,
    top_n: int = 10
) -> Tuple[np.ndarray, np.ndarray, list]:
    """
    Rank features by importance based on coefficient magnitude and uncertainty.

    Parameters
    ----------
    coef : np.ndarray
        Coefficient estimates
    coef_std : np.ndarray
        Standard deviation of coefficients (from bootstrap or analytical)
    feature_names : list, optional
        Names of features. If None, uses F0, F1, ...
    top_n : int
        Number of top features to return

    Returns
    -------
    importance_scores : np.ndarray
        Importance score (|coef| / std, higher = more important)
    sorted_indices : np.ndarray
        Indices sorted by importance (highest first)
    feature_names_sorted : list
        Feature names in importance order

    Notes
    -----
    Scientific Rationale:
    - |coef| / std combines effect size with precision
    - High coefficient with low uncertainty = important
    - High coefficient with high uncertainty = uncertain importance
    - Similar to t-statistic in traditional inference
    """
    if feature_names is None:
        feature_names = [f'F{i}' for i in range(len(coef))]

    # Avoid division by zero
    coef_std_safe = np.maximum(coef_std, 1e-10)

    # Importance: absolute coefficient relative to uncertainty
    importance_scores = np.abs(coef) / coef_std_safe

    # Sort by importance
    sorted_indices = np.argsort(-importance_scores)[:top_n]
    feature_names_sorted = [feature_names[i] for i in sorted_indices]

    return importance_scores[sorted_indices], sorted_indices, feature_names_sorted
