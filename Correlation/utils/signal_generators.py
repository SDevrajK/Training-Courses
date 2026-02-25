"""
Signal generation utilities for the Correlation Analysis tutorial.

All generators accept a seed parameter for reproducibility.
"""

import numpy as np
from typing import Tuple


def generate_ar_process(n: int, phi: float, noise_std: float = 1.0, seed: int = 42) -> np.ndarray:
    """Generate an AR(1) process: x[t] = phi * x[t-1] + noise.

    Parameters
    ----------
    n : int
        Number of time points to generate.
    phi : float
        Autoregressive coefficient. |phi| < 1 for stationarity.
    noise_std : float, optional
        Standard deviation of the driving white noise, by default 1.0.
    seed : int, optional
        Random seed for reproducibility, by default 42.

    Returns
    -------
    np.ndarray
        AR(1) time series of length n.

    Scientific Rationale
    --------------------
    AR(1) is the simplest model capturing temporal autocorrelation.
    The parameter phi controls the decay rate of the autocorrelation function:
    ACF(k) = phi^k. Values near 1 produce slowly varying, highly correlated
    signals similar to physiological time series (e.g., EEG power, HRV).
    """
    rng = np.random.default_rng(seed)
    noise = rng.normal(0, noise_std, n)
    x = np.zeros(n)
    x[0] = noise[0]
    for t in range(1, n):
        x[t] = phi * x[t - 1] + noise[t]
    return x


def generate_random_walk(n: int, drift: float = 0.0, noise_std: float = 1.0, seed: int = 42) -> np.ndarray:
    """Generate a random walk (cumulative sum of Gaussian noise + optional drift).

    Parameters
    ----------
    n : int
        Number of time points.
    drift : float, optional
        Deterministic trend added per step, by default 0.0.
    noise_std : float, optional
        Standard deviation of per-step noise, by default 1.0.
    seed : int, optional
        Random seed for reproducibility, by default 42.

    Returns
    -------
    np.ndarray
        Random walk time series of length n.

    Scientific Rationale
    --------------------
    Random walks are non-stationary by construction. Two independent random
    walks can produce a spurious Pearson r near ±1 because both share a
    common upward/downward trend structure. First-differencing recovers
    stationarity and removes this artifact.
    """
    rng = np.random.default_rng(seed)
    steps = rng.normal(drift, noise_std, n)
    return np.cumsum(steps)


def generate_lagged_pair(
    n: int,
    lag: int,
    r_target: float,
    ar_phi: float = 0.8,
    noise_std: float = 1.0,
    seed: int = 42
) -> Tuple[np.ndarray, np.ndarray]:
    """Generate two autocorrelated signals where Y is a noisy, lagged, scaled copy of X.

    Parameters
    ----------
    n : int
        Number of time points per signal.
    lag : int
        Number of samples by which Y lags X (positive = Y follows X).
    r_target : float
        Approximate target correlation strength at the true lag (0 < r_target <= 1).
    ar_phi : float, optional
        AR(1) coefficient for the base signal X, by default 0.8.
    noise_std : float, optional
        Standard deviation of the additive noise on Y, by default 1.0.
    seed : int, optional
        Random seed for reproducibility, by default 42.

    Returns
    -------
    Tuple[np.ndarray, np.ndarray]
        (X, Y) signal pair, each of length n.

    Scientific Rationale
    --------------------
    Coupling strength is controlled by the ratio of signal to noise in Y.
    Higher r_target → less noise → stronger correlation at the true lag.
    The noise amplitude is scaled so that the expected r at the optimal lag
    approximates r_target. ar_phi controls intra-signal autocorrelation,
    mimicking physiological signals.
    """
    rng = np.random.default_rng(seed)
    x = generate_ar_process(n, ar_phi, noise_std=1.0, seed=seed)

    # Scale noise so that correlation at the true lag approximates r_target
    # r ≈ signal_var / sqrt(signal_var^2 + noise_var^2) → solve for noise_var
    signal_var = np.var(x)
    if r_target >= 1.0:
        added_noise_std = 0.0
    else:
        added_noise_std = np.sqrt(signal_var * (1 - r_target**2) / r_target**2)

    noise = rng.normal(0, added_noise_std, n) if added_noise_std > 0 else np.zeros(n)

    # Build Y: shifted copy of X + noise
    y = np.zeros(n)
    for t in range(n):
        src = t - lag
        if 0 <= src < n:
            y[t] = x[src] + noise[t]
        else:
            # Fill edges with independent AR-like noise
            y[t] = noise[t]

    return x, y


def generate_multi_subject_data(
    n_subjects: int,
    n_timepoints: int,
    true_lag: int,
    n_coupled: int = 3,
    r_target: float = 0.6,
    ar_phi: float = 0.8,
    seed: int = 42
) -> dict:
    """Generate multi-subject data where only some subjects have a true X–Y relationship.

    Parameters
    ----------
    n_subjects : int
        Total number of subjects to simulate.
    n_timepoints : int
        Number of time points per subject.
    true_lag : int
        Lag (in samples) for the coupled subjects' relationship.
    n_coupled : int, optional
        Number of subjects with a real X–Y relationship, by default 3.
    r_target : float, optional
        Target correlation strength for coupled subjects, by default 0.6.
    ar_phi : float, optional
        AR(1) coefficient for all signals, by default 0.8.
    seed : int, optional
        Random seed for reproducibility, by default 42.

    Returns
    -------
    dict
        Keys:
        - 'per_subject': list of (X, Y) tuples, one per subject.
        - 'concatenated': (pooled_X, pooled_Y) arrays.
        - 'coupled_indices': list of int indices for subjects with true coupling.

    Scientific Rationale
    --------------------
    In neuroscience and psychophysiology, effect sizes vary across participants.
    Concatenating all subjects into one vector inflates N and treats between-subject
    variance as within-subject variance — a classic methodological error.
    Only n_coupled subjects carry the effect; the rest are independent pairs.
    """
    rng = np.random.default_rng(seed)
    coupled_indices = list(range(n_coupled))
    per_subject = []

    for i in range(n_subjects):
        subj_seed = seed + i + 1  # Unique seed per subject
        if i in coupled_indices:
            x, y = generate_lagged_pair(
                n=n_timepoints, lag=true_lag, r_target=r_target,
                ar_phi=ar_phi, seed=subj_seed
            )
        else:
            # Independent AR(1) processes — no real relationship
            x = generate_ar_process(n_timepoints, ar_phi, seed=subj_seed)
            y = generate_ar_process(n_timepoints, ar_phi, seed=subj_seed + 1000)
        per_subject.append((x, y))

    # Concatenate all subjects
    pooled_x = np.concatenate([pair[0] for pair in per_subject])
    pooled_y = np.concatenate([pair[1] for pair in per_subject])

    return {
        'per_subject': per_subject,
        'concatenated': (pooled_x, pooled_y),
        'coupled_indices': coupled_indices
    }
