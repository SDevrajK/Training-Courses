"""
Correlation computation utilities for the Correlation Analysis tutorial.

All functions use manual implementations (no statsmodels dependency)
unless otherwise noted, to keep the tutorial self-contained.
"""

import numpy as np
from typing import Tuple


def compute_acf(signal: np.ndarray, max_lag: int) -> np.ndarray:
    """Compute the autocorrelation function at lags 0 through max_lag.

    Parameters
    ----------
    signal : np.ndarray
        1-D input time series.
    max_lag : int
        Maximum lag to compute. Must be < len(signal).

    Returns
    -------
    np.ndarray
        ACF values at lags 0, 1, ..., max_lag. ACF[0] = 1.0 by definition.

    Scientific Rationale
    --------------------
    The ACF is normalized by the variance at lag 0 (the signal variance),
    ensuring ACF[0] = 1 regardless of signal amplitude. This is the
    standard "biased" estimator (divides by N, not N-k), which is preferred
    for stability when max_lag is a substantial fraction of N.
    """
    n = len(signal)
    mean = np.mean(signal)
    var = np.var(signal)  # biased variance (ddof=0)
    if var == 0:
        return np.zeros(max_lag + 1)

    acf = np.zeros(max_lag + 1)
    for k in range(max_lag + 1):
        acf[k] = np.mean((signal[:n - k] - mean) * (signal[k:] - mean)) / var
    return acf


def compute_ccf(x: np.ndarray, y: np.ndarray, max_lag: int) -> Tuple[np.ndarray, np.ndarray]:
    """Compute the normalized cross-correlation function at lags -max_lag to +max_lag.

    Positive lag means Y follows X (i.e., X leads).

    Parameters
    ----------
    x : np.ndarray
        1-D reference signal.
    y : np.ndarray
        1-D signal to slide relative to x. Must be same length as x.
    max_lag : int
        Maximum absolute lag to compute.

    Returns
    -------
    Tuple[np.ndarray, np.ndarray]
        (lags, ccf_values) where lags runs from -max_lag to +max_lag.

    Scientific Rationale
    --------------------
    Normalization divides by sqrt(var(x) * var(y)) * N, producing values
    bounded in [-1, 1]. The sign convention (positive lag = Y follows X)
    matches the neuroscience convention where we ask "does X drive Y?"
    """
    n = len(x)
    x_centered = x - np.mean(x)
    y_centered = y - np.mean(y)
    denom = np.sqrt(np.sum(x_centered**2) * np.sum(y_centered**2))

    if denom == 0:
        lags = np.arange(-max_lag, max_lag + 1)
        return lags, np.zeros_like(lags, dtype=float)

    lags = np.arange(-max_lag, max_lag + 1)
    ccf_values = np.zeros(len(lags))

    for i, k in enumerate(lags):
        if k >= 0:
            # Positive lag: Y follows X → correlate x[0:n-k] with y[k:n]
            ccf_values[i] = np.sum(x_centered[:n - k] * y_centered[k:]) / denom
        else:
            # Negative lag: X follows Y → correlate x[-k:n] with y[0:n+k]
            ccf_values[i] = np.sum(x_centered[-k:] * y_centered[:n + k]) / denom

    return lags, ccf_values


def estimate_n_eff(signal: np.ndarray, max_lag: int = None) -> float:
    """Estimate the effective sample size accounting for autocorrelation.

    N_eff = N / (1 + 2 * sum(ACF[1:max_lag]))

    Parameters
    ----------
    signal : np.ndarray
        1-D input time series.
    max_lag : int, optional
        Maximum lag for ACF summation. Defaults to min(40, N // 3) if None.
        Truncating at ~40 lags balances bias (too short misses long-range
        correlation) vs variance (too long includes noise).

    Returns
    -------
    float
        Effective sample size. Always >= 1 and <= len(signal).

    Scientific Rationale
    --------------------
    The formula derives from the variance of the sample mean under
    autocorrelation: Var(x̄) = σ² / N_eff. Negative ACF values are clipped
    to zero — the standard practice (see Brockwell & Davis, 1991) because
    including them can push N_eff above N, which is physically meaningless.

    This approach was developed by Bartlett (1946), generalized by Quenouille
    (1949), and empirically validated by Pyper & Peterman (1998), who showed
    it outperforms prewhitening and first-differencing for preserving
    statistical power while controlling Type I error rates.

    References
    ----------
    Pyper, B.J. & Peterman, R.M. (1998). Comparison of methods to account
    for autocorrelation in correlation analyses of fish data. Canadian
    Journal of Fisheries and Aquatic Sciences, 55(9), 2127-2140.
    """
    n = len(signal)
    if max_lag is None:
        max_lag = min(40, n // 3)  # Truncate to avoid including noise from long lags

    acf = compute_acf(signal, max_lag)
    # Clip negative values to 0 (standard practice)
    acf_clipped = np.clip(acf[1:], 0, None)
    n_eff = n / (1 + 2 * np.sum(acf_clipped))
    # Clamp to [1, N]
    return float(np.clip(n_eff, 1.0, n))


def permutation_test(
    x: np.ndarray,
    y: np.ndarray,
    n_perms: int = 10000,
    method: str = 'naive',
    block_size: int = 10,
    seed: int = 42
) -> dict:
    """Run a permutation test for the Pearson correlation between x and y.

    Parameters
    ----------
    x : np.ndarray
        1-D reference signal (not shuffled).
    y : np.ndarray
        1-D signal to permute. Must be same length as x.
    n_perms : int, optional
        Number of permutation iterations, by default 10000.
    method : str, optional
        'naive' for element-wise shuffle; 'block' for circular block shuffle.
        By default 'naive'.
    block_size : int, optional
        Block length for method='block'. Ignored when method='naive'.
        By default 10.
    seed : int, optional
        Random seed for reproducibility, by default 42.

    Returns
    -------
    dict
        Keys:
        - 'observed_r': float, Pearson r on the original (x, y) pair.
        - 'null_distribution': np.ndarray of shape (n_perms,), r values under H0.
        - 'p_value': float, two-tailed p-value.

    Scientific Rationale
    --------------------
    Naive permutation destroys temporal structure in y, making it appropriate
    only when samples are independent. Block permutation shuffles contiguous
    blocks, preserving within-block autocorrelation while still breaking the
    x–y pairing. Circular blocking (wrapping) avoids edge artifacts and is
    the standard approach (Kunsch, 1989; Liu & Singh, 1992).
    """
    rng = np.random.default_rng(seed)
    n = len(y)

    # Observed correlation
    observed_r = float(np.corrcoef(x, y)[0, 1])

    null_dist = np.zeros(n_perms)
    for i in range(n_perms):
        if method == 'naive':
            y_perm = rng.permutation(y)
        elif method == 'block':
            y_perm = _circular_block_shuffle(y, block_size, rng)
        else:
            raise ValueError(f"method must be 'naive' or 'block', got '{method}'")
        null_dist[i] = np.corrcoef(x, y_perm)[0, 1]

    # Two-tailed p-value
    p_value = float(np.mean(np.abs(null_dist) >= np.abs(observed_r)))
    # Ensure p is never exactly 0 (Monte Carlo correction)
    p_value = max(p_value, 1.0 / (n_perms + 1))

    return {
        'observed_r': observed_r,
        'null_distribution': null_dist,
        'p_value': p_value
    }


def _circular_block_shuffle(y: np.ndarray, block_size: int, rng: np.random.Generator) -> np.ndarray:
    """Circular block bootstrap shuffle of a 1-D array.

    Parameters
    ----------
    y : np.ndarray
        Input array.
    block_size : int
        Length of each block.
    rng : np.random.Generator
        Pre-seeded random number generator.

    Returns
    -------
    np.ndarray
        Shuffled array of same length as y, built from circular blocks.
    """
    n = len(y)
    n_blocks = int(np.ceil(n / block_size))
    # Sample block start indices (circular: indices mod n)
    starts = rng.integers(0, n, size=n_blocks)
    shuffled = np.empty(n)
    pos = 0
    for start in starts:
        remaining = n - pos
        length = min(block_size, remaining)
        for j in range(length):
            shuffled[pos + j] = y[(start + j) % n]
        pos += length
    return shuffled


def fisher_z(r: np.ndarray) -> np.ndarray:
    """Fisher z-transform: z = arctanh(r).

    Parameters
    ----------
    r : np.ndarray
        Pearson correlation coefficient(s). Values must be in (-1, 1).

    Returns
    -------
    np.ndarray
        Fisher z-transformed value(s).

    Scientific Rationale
    --------------------
    The Fisher z-transform stabilizes the variance of r so that it becomes
    approximately normal with variance 1/(N-3), regardless of the population
    rho. This enables combining correlations across subjects using simple
    averaging in z-space (Fisher, 1921).
    """
    return np.arctanh(np.clip(r, -0.9999, 0.9999))


def fisher_z_inv(z: np.ndarray) -> np.ndarray:
    """Inverse Fisher z-transform: r = tanh(z).

    Parameters
    ----------
    z : np.ndarray
        Fisher z-transformed value(s).

    Returns
    -------
    np.ndarray
        Pearson correlation coefficient(s).
    """
    return np.tanh(z)
