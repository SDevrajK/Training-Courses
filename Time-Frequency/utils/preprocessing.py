"""
Preprocessing utilities for HRV/PRV interval data.

This module handles artifact detection, detrending, resampling,
and other preprocessing steps for beat interval analysis.

Evidence-based approach following:
- Task Force 1996 (standards)
- Clifford & Tarassenko 2005 (beat replacement effects)
- Mejía-Mejía 2022 (PRV optimal parameters)
"""

import numpy as np
from scipy.interpolate import CubicSpline
from typing import Tuple, Optional, List


def detect_artifacts(
    intervals: np.ndarray,
    min_interval: float = 300,
    max_interval: float = 2000,
    local_outlier_threshold: float = 3.0
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Detect physiologically implausible intervals.
    
    Uses two criteria:
    1. Absolute thresholds (default: 300-2000 ms for human RR/PP intervals)
    2. Local deviation test (intervals > local_outlier_threshold * std devs)
    
    Parameters
    ----------
    intervals : np.ndarray
        RR/PP interval data in milliseconds
    min_interval : float, optional
        Minimum physiologically plausible interval (default: 300 ms)
    max_interval : float, optional
        Maximum physiologically plausible interval (default: 2000 ms)
    local_outlier_threshold : float, optional
        Z-score threshold for local deviations (default: 2.0)
    
    Returns
    -------
    clean_mask : np.ndarray
        Boolean mask (True = artifact)
    artifact_indices : np.ndarray
        Indices where artifacts detected
    
    Notes
    -----
    Thresholds are conservative and evidence-based:
    - Normal resting RR range: ~500-1000 ms
    - Extreme but plausible: 300-2000 ms
    - Values outside these are likely artifacts/errors
    """
    artifact_mask = np.zeros(len(intervals), dtype=bool)
    
    # Criterion 1: Absolute thresholds (most reliable)
    artifact_mask |= (intervals < min_interval) | (intervals > max_interval)
    
    # Criterion 2: percentage deviation from rolling median
    # Median is robust to outliers — one bad value doesn't inflate it like mean/std would.
    # local_outlier_threshold is treated as a percentage (e.g. 3.0 = flag if >3x median deviation)
    import pandas as pd
    window_size = max(5, int(len(intervals) * 0.05))  # 5% window, min 5 beats
    s = pd.Series(intervals)
    rolling_median = s.rolling(window_size, center=True, min_periods=1).median().values
    pct_deviation = np.abs(intervals - rolling_median) / rolling_median
    artifact_mask |= pct_deviation > (local_outlier_threshold / 20.0)
    
    artifact_indices = np.where(artifact_mask)[0]
    return artifact_mask, artifact_indices


def remove_artifacts(
    intervals: np.ndarray,
    artifact_mask: np.ndarray,
    method: str = 'remove'
) -> np.ndarray:
    """
    Remove or interpolate artifact intervals.
    
    Parameters
    ----------
    intervals : np.ndarray
        RR/PP interval data
    artifact_mask : np.ndarray
        Boolean mask indicating artifact positions
    method : str, optional
        How to handle artifacts:
        - 'remove': Delete artifact intervals (changes length)
        - 'mean': Replace with rolling mean
        - 'interpolate': Linear interpolation
    
    Returns
    -------
    processed_intervals : np.ndarray
        Processed interval data
    """
    if method == 'remove':
        return intervals[~artifact_mask]
    
    elif method == 'mean':
        result = intervals.copy()
        window_size = max(3, int(len(intervals) * 0.05))
        for i in np.where(artifact_mask)[0]:
            start = max(0, i - window_size//2)
            end = min(len(intervals), i + window_size//2)
            # Calculate mean of non-artifact neighbors
            neighbors = ~artifact_mask[start:end]
            if neighbors.any():
                result[i] = np.mean(intervals[start:end][neighbors])
        return result
    
    elif method == 'interpolate':
        result = intervals.copy()
        artifact_indices = np.where(artifact_mask)[0]
        
        if len(artifact_indices) == 0:
            return result
        
        # Find valid indices for interpolation
        all_indices = np.arange(len(intervals))
        valid_indices = all_indices[~artifact_mask]
        
        if len(valid_indices) < 2:
            return result  # Can't interpolate with < 2 points
        
        # Linear interpolation for artifacts
        for idx in artifact_indices:
            # Find nearest valid neighbors
            before = valid_indices[valid_indices < idx]
            after = valid_indices[valid_indices > idx]
            
            if len(before) > 0 and len(after) > 0:
                idx_before = before[-1]
                idx_after = after[0]
                # Linear interpolation
                weight = (idx - idx_before) / (idx_after - idx_before)
                result[idx] = (1 - weight) * result[idx_before] + weight * result[idx_after]
        
        return result
    
    else:
        raise ValueError(f"Unknown method: {method}")


def detrend(
    intervals: np.ndarray,
    method: str = 'polynomial',
    order: int = 1
) -> np.ndarray:
    """
    Remove slow trends from interval data.
    
    Parameters
    ----------
    intervals : np.ndarray
        RR/PP interval data
    method : str, optional
        Detrending method:
        - 'polynomial': Polynomial fitting (default)
        - 'mean': Remove mean
    order : int, optional
        Polynomial order for polynomial detrending (default: 1, linear)
    
    Returns
    -------
    detrended : np.ndarray
        Detrended interval data
    """
    if method == 'mean':
        return intervals - np.mean(intervals)
    
    elif method == 'polynomial':
        x = np.arange(len(intervals))
        coeffs = np.polyfit(x, intervals, order)
        trend = np.polyval(coeffs, x)
        return intervals - trend
    
    else:
        raise ValueError(f"Unknown detrending method: {method}")


def resample_tachogram(
    beat_times: np.ndarray,
    intervals: np.ndarray,
    target_rate: float = 4.0,
    method: str = 'cubic_spline'
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Resample tachogram to uniform rate.
    
    This is critical for spectral analysis. Following Mejía-Mejía 2022,
    cubic spline interpolation at 4 Hz is recommended for PRV/HRV.
    
    Parameters
    ----------
    beat_times : np.ndarray
        Time of beat detections (seconds)
    intervals : np.ndarray
        RR/PP intervals between successive beats (milliseconds)
    target_rate : float, optional
        Target resampling rate in Hz (default: 4.0 Hz)
    method : str, optional
        Interpolation method:
        - 'cubic_spline': Cubic spline interpolation (default, recommended)
        - 'linear': Linear interpolation
    
    Returns
    -------
    t_uniform : np.ndarray
        Uniformly sampled time vector
    intervals_uniform : np.ndarray
        Uniformly resampled intervals
    
    Notes
    -----
    Input intervals are assumed to be time between successive beats.
    Output intervals_uniform are RR/PP values at uniform time points.
    
    Cubic spline recommended because:
    - Smooth interpolation without oscillations
    - Better preserves physiological characteristics
    - Minimizes spectral artifacts
    """
    if len(beat_times) < 3:
        raise ValueError("Need at least 3 beat times for resampling")
    
    # beat_times[i] is the start time of intervals[i] — same length, use directly
    interval_times = beat_times
    
    # Create uniform time vector
    start_time = beat_times[0]
    end_time = beat_times[-1]
    n_samples = int((end_time - start_time) * target_rate) + 1
    t_uniform = np.linspace(start_time, end_time, n_samples)
    
    if method == 'cubic_spline':
        # Cubic spline interpolation
        cs = CubicSpline(interval_times, intervals, bc_type='natural')
        intervals_uniform = cs(t_uniform)
        # Ensure physiologically plausible values
        intervals_uniform = np.clip(intervals_uniform, 300, 2000)
    
    elif method == 'linear':
        # Linear interpolation (simpler but less smooth)
        intervals_uniform = np.interp(t_uniform, interval_times, intervals)
    
    else:
        raise ValueError(f"Unknown resampling method: {method}")
    
    return t_uniform, intervals_uniform


def preprocess_pipeline(
    beat_times: np.ndarray,
    intervals: np.ndarray,
    remove_artifacts_method: str = 'interpolate',
    detrend_method: str = 'polynomial',
    detrend_order: int = 1,
    resample_rate: float = 4.0,
    verbose: bool = True
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Complete preprocessing pipeline for HRV/PRV analysis.
    
    Applies standard sequence:
    1. Artifact detection and handling
    2. Detrending
    3. Uniform resampling
    
    Parameters
    ----------
    beat_times : np.ndarray
        Time of beat detections (seconds)
    intervals : np.ndarray
        RR/PP intervals (milliseconds)
    remove_artifacts_method : str, optional
        Artifact removal method (default: 'interpolate')
    detrend_method : str, optional
        Detrending method (default: 'polynomial')
    detrend_order : int, optional
        Detrending polynomial order (default: 1)
    resample_rate : float, optional
        Target resampling rate in Hz (default: 4.0)
    verbose : bool, optional
        Print processing information (default: True)
    
    Returns
    -------
    t_processed : np.ndarray
        Processed time vector (uniform)
    intervals_processed : np.ndarray
        Processed intervals (uniform resampling)
    """
    if verbose:
        print(f"Raw intervals: {len(intervals)} samples")
    
    # Step 1: Detect and handle artifacts
    artifact_mask, artifact_indices = detect_artifacts(intervals)
    n_artifacts = np.sum(artifact_mask)
    if verbose:
        print(f"Artifacts detected: {n_artifacts} ({100*n_artifacts/len(intervals):.1f}%)")
    
    intervals_clean = remove_artifacts(intervals, artifact_mask, method=remove_artifacts_method)
    # Only filter beat_times when intervals are physically removed; interpolate/mean keep full length
    if remove_artifacts_method == 'remove':
        beat_times_clean = beat_times[~artifact_mask]
    else:
        beat_times_clean = beat_times
    
    if verbose:
        print(f"After artifact removal: {len(intervals_clean)} samples")
    
    # Step 2: Detrend
    intervals_detrended = detrend(intervals_clean, method=detrend_method, order=detrend_order)
    if verbose:
        print(f"Detrending applied: {detrend_method} (order={detrend_order})")
    
    # Step 3: Resample to uniform rate
    t_uniform, intervals_uniform = resample_tachogram(
        beat_times_clean,
        intervals_detrended,
        target_rate=resample_rate
    )
    
    if verbose:
        print(f"Resampled to {resample_rate} Hz: {len(intervals_uniform)} samples")
        print(f"Duration: {(t_uniform[-1] - t_uniform[0]):.1f} seconds")
    
    return t_uniform, intervals_uniform


def validate_intervals(intervals: np.ndarray) -> dict:
    """
    Calculate summary statistics for interval data quality check.
    
    Parameters
    ----------
    intervals : np.ndarray
        RR/PP intervals in milliseconds
    
    Returns
    -------
    stats : dict
        Dictionary with quality metrics:
        - 'mean_interval': Mean RR/PP interval
        - 'mean_hr': Mean heart rate (bpm)
        - 'std_interval': Standard deviation
        - 'rmssd': Root mean square of successive differences
        - 'range': Min-max range
        - 'pnn50': Percentage of intervals differing by >50ms
    """
    intervals = np.asarray(intervals)
    
    # Basic statistics
    mean_interval = np.mean(intervals)
    mean_hr = 60000 / mean_interval
    std_interval = np.std(intervals)
    
    # Successive differences
    diff = np.diff(intervals)
    rmssd = np.sqrt(np.mean(diff**2))
    
    # NN50 / pNN50 metric
    nn50 = np.sum(np.abs(diff) > 50)
    pnn50 = 100 * nn50 / len(diff)
    
    return {
        'mean_interval_ms': mean_interval,
        'mean_hr_bpm': mean_hr,
        'std_interval_ms': std_interval,
        'rmssd_ms': rmssd,
        'min_interval_ms': np.min(intervals),
        'max_interval_ms': np.max(intervals),
        'pnn50_percent': pnn50,
        'n_samples': len(intervals)
    }
