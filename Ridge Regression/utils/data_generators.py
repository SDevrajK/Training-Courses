"""
Data Generation Utilities

Functions for generating synthetic datasets with controlled properties
for ridge regression tutorials.
"""

import numpy as np
from sklearn.datasets import make_regression, make_sparse_uncorrelated
from typing import Tuple, Optional


def generate_high_dimensional_data(
    n_samples: int = 100,
    n_features: int = 200,
    n_informative: int = 15,
    noise_std: float = 1.0,
    correlation_strength: float = 0.8,
    random_state: int = 42
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generate high-dimensional data with multicollinearity.

    This dataset demonstrates the p >> n scenario common in genomics,
    neuroimaging, and EEG analysis where the number of features
    greatly exceeds the number of samples.

    Parameters
    ----------
    n_samples : int
        Number of samples (n)
    n_features : int
        Number of features (p)
    n_informative : int
        Number of features with signal (rest are noise)
    noise_std : float
        Standard deviation of Gaussian noise
    correlation_strength : float
        Strength of correlation between feature groups (0-1)
    random_state : int
        Random seed for reproducibility

    Returns
    -------
    X : np.ndarray
        Feature matrix (n_samples, n_features)
    y : np.ndarray
        Target vector (n_samples,)

    Notes
    -----
    Scientific Rationale:
    - p >> n design reflects real-world neuroscience data
    - Multicollinearity tests ridge's stability advantage
    - Informative features allow us to compare signal recovery
    """
    np.random.seed(random_state)

    # Generate base high-dimensional data
    X, y = make_regression(
        n_samples=n_samples,
        n_features=n_features,
        n_informative=n_informative,
        n_targets=1,
        noise=noise_std,
        random_state=random_state
    )

    # Add multicollinearity through feature groups
    # Create correlated feature groups to simulate real multicollinearity
    n_groups = max(1, n_informative // 3)
    group_size = n_informative // n_groups

    for group_idx in range(n_groups):
        start_idx = group_idx * group_size
        end_idx = start_idx + group_size
        if end_idx <= n_informative:
            # Add correlated copies of these features
            base_features = X[:, start_idx:end_idx]
            n_copies = min(3, (n_features - n_informative) // max(1, n_groups))
            for copy_idx in range(n_copies):
                noise = np.random.randn(n_samples, end_idx - start_idx) * (1 - correlation_strength)
                correlated = base_features * correlation_strength + noise
                X[:, n_informative + group_idx * n_copies + copy_idx] = correlated[:, 0] if correlated.shape[1] > 0 else 0

    return X, y


def generate_sparse_data(
    n_samples: int = 200,
    n_features: int = 50,
    n_informative: int = 10,
    noise_std: float = 0.1,
    random_state: int = 42
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generate sparse data with many irrelevant features.

    This dataset is useful for comparing ridge (shrinkage) vs lasso (selection)
    methods. Ridge will shrink irrelevant features but keep them, while
    Lasso will set many to exactly zero.

    Parameters
    ----------
    n_samples : int
        Number of samples
    n_features : int
        Total number of features
    n_informative : int
        Number of truly informative features
    noise_std : float
        Standard deviation of Gaussian noise
    random_state : int
        Random seed

    Returns
    -------
    X : np.ndarray
        Feature matrix
    y : np.ndarray
        Target vector

    Notes
    -----
    Scientific Rationale:
    - Tests ability to handle irrelevant features
    - Demonstrates when Lasso (feature selection) outperforms Ridge (shrinkage)
    - Only a small subset of features drive the target
    """
    np.random.seed(random_state)

    X, y = make_sparse_uncorrelated(
        n_samples=n_samples,
        n_features=n_features,
        random_state=random_state
    )

    # Add signal for informative features
    signal_strength = 5.0
    for i in range(n_informative):
        y += signal_strength * X[:, i]

    # Add noise
    y += np.random.randn(n_samples) * noise_std

    return X, y


def generate_time_series(
    n_samples: int = 500,
    n_features: int = 3,
    n_lags: int = 10,
    noise_std: float = 0.5,
    random_state: int = 42
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Generate time series data with temporal dynamics.

    Creates a multivariate time series where the target depends on
    lagged values of predictor features. This is the basis for
    temporal models used in EEG analysis and mTRF.

    Parameters
    ----------
    n_samples : int
        Total number of time points
    n_features : int
        Number of input features (e.g., stimulus properties)
    n_lags : int
        Number of time lags to include
    noise_std : float
        Standard deviation of Gaussian noise
    random_state : int
        Random seed

    Returns
    -------
    stimulus : np.ndarray
        Stimulus/input signals (n_samples, n_features)
    response : np.ndarray
        Response signal (n_samples,)
    true_impulse_response : np.ndarray
        True impulse response function (n_lags, n_features)

    Notes
    -----
    Scientific Rationale:
    - Models stimulus-response relationships with temporal lag
    - True impulse response shows how past stimulus values affect response
    - Time series cross-validation needed to avoid data leakage
    - Foundation for mTRF and EEG analysis (Lesson 7)
    """
    np.random.seed(random_state)

    # Generate stimulus signal
    stimulus = np.random.randn(n_samples, n_features)

    # Create true impulse response (temporal filters)
    true_impulse_response = np.zeros((n_lags, n_features))
    for lag in range(n_lags):
        # Exponential decay with feature-specific rates
        decay_rate = 0.3 + np.random.rand(n_features) * 0.4
        true_impulse_response[lag, :] = decay_rate ** lag

    # Generate response from stimulus convolution with impulse response
    response = np.zeros(n_samples)
    for feature_idx in range(n_features):
        for lag_idx in range(n_lags):
            if lag_idx < n_samples:
                response[lag_idx:] += (
                    true_impulse_response[lag_idx, feature_idx] *
                    stimulus[:-lag_idx if lag_idx > 0 else None, feature_idx]
                )

    # Add noise
    response += np.random.randn(n_samples) * noise_std

    return stimulus, response, true_impulse_response


def generate_synthetic_eeg(
    n_channels: int = 64,
    n_timepoints: int = 1000,
    n_trials: int = 50,
    stimulus_length: int = 500,
    noise_std: float = 0.5,
    random_state: int = 42
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Generate synthetic EEG data with stimulus-response relationship.

    Creates realistic EEG-like data with:
    - Multiple channels (scalp electrodes)
    - Multiple trials
    - Stimulus-response temporal relationship
    - Channel-specific and global noise

    Parameters
    ----------
    n_channels : int
        Number of EEG channels (electrodes)
    n_timepoints : int
        Time points per trial
    n_trials : int
        Number of trials/repetitions
    stimulus_length : int
        Length of stimulus (how far back in time does stimulus affect response)
    noise_std : float
        Standard deviation of channel-specific noise
    random_state : int
        Random seed

    Returns
    -------
    eeg : np.ndarray
        EEG data (n_trials * n_timepoints, n_channels)
    stimulus : np.ndarray
        Stimulus envelope/envelope (n_trials * n_timepoints,)
    channel_trf : np.ndarray
        True temporal response function per channel (stimulus_length, n_channels)

    Notes
    -----
    Scientific Rationale:
    - n_channels >> typical samples reflects real neuroscience data curse of dimensionality
    - Stimulus-response with temporal lags reflects neural encoding models
    - Channel-specific TRFs reflect distributed processing across brain
    - Foundation for Lesson 7 (mTRF for EEG analysis)
    """
    np.random.seed(random_state)

    total_timepoints = n_trials * n_timepoints

    # Generate stimulus (e.g., speech envelope, visual stimulus)
    stimulus = np.random.randn(total_timepoints)
    # Smooth stimulus with low-pass filter
    from scipy.ndimage import gaussian_filter1d
    stimulus = gaussian_filter1d(stimulus, sigma=5)

    # Generate channel-specific temporal response functions (TRFs)
    channel_trf = np.zeros((stimulus_length, n_channels))
    for ch in range(n_channels):
        # Each channel has a slightly different TRF shape
        lags = np.arange(stimulus_length)
        # Mixture of exponential decay and oscillation
        decay_rate = 0.5 + 0.1 * np.random.rand()
        freq = 0.05 + 0.02 * np.random.rand()
        channel_trf[:, ch] = (
            np.exp(-decay_rate * lags / stimulus_length) *
            np.cos(2 * np.pi * freq * lags + np.random.rand() * 2 * np.pi)
        )

    # Generate EEG from stimulus convolution
    eeg = np.zeros((total_timepoints, n_channels))
    for ch in range(n_channels):
        for lag in range(stimulus_length):
            if lag < total_timepoints:
                eeg[lag:, ch] += (
                    channel_trf[lag, ch] *
                    stimulus[:-lag if lag > 0 else None]
                )

    # Add channel-specific noise
    eeg += np.random.randn(total_timepoints, n_channels) * noise_std

    # Add global 50Hz powerline noise (common in real EEG)
    time = np.arange(total_timepoints) / 100  # Assuming 100 Hz sampling
    eeg += 0.1 * np.sin(2 * np.pi * 50 * time)[:, np.newaxis]

    return eeg, stimulus, channel_trf


def add_correlated_features(
    X: np.ndarray,
    n_new_features: int = 5,
    correlation_strength: float = 0.85,
    base_feature_indices: Optional[list] = None,
    random_state: int = 42
) -> np.ndarray:
    """
    Add correlated features to existing feature matrix.

    Creates highly correlated copies of existing features to increase
    multicollinearity. Useful for testing ridge regression's stability.

    Parameters
    ----------
    X : np.ndarray
        Original feature matrix (n_samples, n_features)
    n_new_features : int
        Number of new correlated features to add
    correlation_strength : float
        Strength of correlation (0-1). 1.0 = exact copy, 0 = independent noise
    base_feature_indices : list, optional
        Indices of features to correlate with. If None, uses first features.
    random_state : int
        Random seed

    Returns
    -------
    X_augmented : np.ndarray
        Feature matrix with added correlated features

    Notes
    -----
    Scientific Rationale:
    - Multicollinearity challenges OLS but ridge regression handles well
    - Tests regularization ability to stabilize coefficients
    - Reflects real scenarios (e.g., EEG channels are spatially correlated)
    """
    np.random.seed(random_state)

    n_samples, n_features = X.shape

    if base_feature_indices is None:
        base_feature_indices = list(range(min(n_new_features, n_features)))

    X_new = X.copy()

    for i in range(n_new_features):
        base_idx = base_feature_indices[i % len(base_feature_indices)]
        base_feature = X[:, base_idx]

        # Create correlated feature: correlation_strength * base + (1-correlation_strength) * noise
        noise = np.random.randn(n_samples)
        new_feature = (
            correlation_strength * base_feature +
            (1 - correlation_strength) * noise
        )
        X_new = np.column_stack([X_new, new_feature])

    return X_new


def add_noise_controlled(
    y: np.ndarray,
    snr_db: float = 10.0,
    random_state: int = 42
) -> np.ndarray:
    """
    Add Gaussian noise with controlled signal-to-noise ratio.

    Parameters
    ----------
    y : np.ndarray
        Clean signal
    snr_db : float
        Signal-to-noise ratio in decibels
        SNR = 10 * log10(signal_power / noise_power)
    random_state : int
        Random seed

    Returns
    -------
    y_noisy : np.ndarray
        Signal with added noise

    Notes
    -----
    Scientific Rationale:
    - SNR controls signal quality
    - Higher SNR = cleaner signal, more predictable relationship
    - Tests regularization with varying noise levels
    """
    np.random.seed(random_state)

    signal_power = np.mean(y ** 2)
    snr_linear = 10 ** (snr_db / 10)
    noise_power = signal_power / snr_linear
    noise_std = np.sqrt(noise_power)

    noise = np.random.randn(len(y)) * noise_std

    return y + noise


def create_lagged_features(
    X: np.ndarray,
    y: Optional[np.ndarray] = None,
    n_lags: int = 10
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """
    Create lagged feature matrix for time series regression.

    Transforms time series data for temporal regression by creating
    lagged versions of predictor variables. Essential for mTRF and
    temporal response function modeling.

    Parameters
    ----------
    X : np.ndarray
        Time series feature matrix (n_timepoints, n_features) or (n_timepoints,)
    y : np.ndarray, optional
        Time series target (n_timepoints,)
    n_lags : int
        Number of lags to include

    Returns
    -------
    X_lagged : np.ndarray
        Augmented feature matrix with lagged features
        Shape: (n_timepoints - n_lags + 1, n_features * n_lags)
    y_aligned : np.ndarray or None
        Target aligned to lagged features

    Notes
    -----
    Scientific Rationale:
    - Time series regression requires careful feature engineering
    - Each lag represents how historical stimulus affects current response
    - Proper alignment prevents data leakage in cross-validation
    - Critical for mTRF analysis where temporal lags are core concept
    """
    if X.ndim == 1:
        X = X.reshape(-1, 1)

    n_timepoints, n_features = X.shape
    n_output = n_timepoints - n_lags + 1

    # Create lagged feature matrix
    X_lagged = np.zeros((n_output, n_features * n_lags))

    for lag in range(n_lags):
        start_idx = lag
        end_idx = start_idx + n_output
        X_lagged[:, lag * n_features:(lag + 1) * n_features] = X[start_idx:end_idx, :]

    # Align target if provided
    y_aligned = None
    if y is not None:
        y_aligned = y[n_lags - 1:]

    return X_lagged, y_aligned
