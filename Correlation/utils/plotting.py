"""
Plotting utilities for the Correlation Analysis tutorial.

All functions use the course color palette and return axes for further
customization. Grid alpha = 0.3 on all axes by default.
"""

import numpy as np
import matplotlib.pyplot as plt
from typing import Optional

# Course color palette
BLUE = '#1f77b4'
ORANGE = '#ff7f0e'
GREEN = '#2ca02c'
RED = '#d62728'


def plot_acf_bars(
    acf_values: np.ndarray,
    max_lag: int,
    n: int,
    ax: Optional[plt.Axes] = None,
    title: str = ''
) -> plt.Axes:
    """Plot ACF as a bar chart with ±1.96/√N confidence bands.

    Parameters
    ----------
    acf_values : np.ndarray
        ACF values at lags 0, 1, ..., max_lag (as returned by compute_acf).
    max_lag : int
        Number of lags to plot (must be <= len(acf_values) - 1).
    n : int
        Original signal length, used to compute the confidence band width.
    ax : plt.Axes, optional
        Axes to draw on. Created if None.
    title : str, optional
        Axes title.

    Returns
    -------
    plt.Axes
        The axes with the ACF bar chart.
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(10, 3.5))

    lags = np.arange(max_lag + 1)
    confidence = 1.96 / np.sqrt(n)

    ax.bar(lags, acf_values[:max_lag + 1], color=BLUE, width=0.6, alpha=0.8)
    ax.axhline(confidence, color=RED, linestyle='--', linewidth=1, label=f'±1.96/√N = ±{confidence:.3f}')
    ax.axhline(-confidence, color=RED, linestyle='--', linewidth=1)
    ax.axhline(0, color='black', linewidth=0.5)
    ax.set_xlabel('Lag')
    ax.set_ylabel('ACF')
    ax.set_title(title)
    ax.legend(loc='upper right')
    ax.grid(True, alpha=0.3)
    ax.set_xlim(-0.5, max_lag + 0.5)
    return ax


def plot_ccf(
    lags: np.ndarray,
    ccf_values: np.ndarray,
    mark_peak: bool = True,
    mark_zero: bool = True,
    ax: Optional[plt.Axes] = None,
    title: str = ''
) -> plt.Axes:
    """Plot the cross-correlation function with optional peak and zero-lag markers.

    Parameters
    ----------
    lags : np.ndarray
        Lag values (e.g., from compute_ccf).
    ccf_values : np.ndarray
        CCF values corresponding to lags.
    mark_peak : bool, optional
        Annotate the peak (max |CCF|) with a red dot, by default True.
    mark_zero : bool, optional
        Annotate the zero-lag point with a gray dot, by default True.
    ax : plt.Axes, optional
        Axes to draw on. Created if None.
    title : str, optional
        Axes title.

    Returns
    -------
    plt.Axes
        The axes with the CCF plot.
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(10, 3.5))

    ax.fill_between(lags, 0, ccf_values, alpha=0.25, color=BLUE)
    ax.plot(lags, ccf_values, color=BLUE, linewidth=1.5)
    ax.axhline(0, color='black', linewidth=0.5)
    ax.axvline(0, color='gray', linewidth=0.8, linestyle=':')

    if mark_zero:
        zero_idx = np.argmin(np.abs(lags))
        ax.plot(0, ccf_values[zero_idx], 'o', color='gray', markersize=9, zorder=5)
        ax.annotate(f'lag 0\nr = {ccf_values[zero_idx]:.3f}',
                    xy=(0, ccf_values[zero_idx]),
                    xytext=(15, 15), textcoords='offset points',
                    fontsize=9,
                    bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8),
                    arrowprops=dict(arrowstyle='->', color='gray'))

    if mark_peak:
        peak_idx = np.argmax(np.abs(ccf_values))
        peak_lag = lags[peak_idx]
        peak_val = ccf_values[peak_idx]
        ax.plot(peak_lag, peak_val, 'o', color=RED, markersize=9, zorder=5)
        offset = (-60, 15) if peak_lag > 0 else (15, 15)
        ax.annotate(f'peak lag = {peak_lag}\nr = {peak_val:.3f}',
                    xy=(peak_lag, peak_val),
                    xytext=offset, textcoords='offset points',
                    fontsize=9,
                    bbox=dict(boxstyle='round', facecolor='lightcoral', alpha=0.8),
                    arrowprops=dict(arrowstyle='->', color=RED))

    ax.set_xlabel('Lag (samples)')
    ax.set_ylabel('CCF')
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    return ax


def plot_scatter_with_fit(
    x: np.ndarray,
    y: np.ndarray,
    ax: Optional[plt.Axes] = None,
    label: str = '',
    color: str = BLUE
) -> plt.Axes:
    """Scatter plot with OLS regression line and r annotation box.

    Parameters
    ----------
    x : np.ndarray
        Horizontal variable.
    y : np.ndarray
        Vertical variable.
    ax : plt.Axes, optional
        Axes to draw on. Created if None.
    label : str, optional
        Label for the scatter points.
    color : str, optional
        Color for the scatter and fit line, by default course blue.

    Returns
    -------
    plt.Axes
        The axes with scatter + fit.
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(6, 5))

    r = float(np.corrcoef(x, y)[0, 1])

    ax.plot(x, y, marker='*', markersize=2.5, linestyle='none', color=RED, alpha=0.5, label=label or 'Data')

    # OLS fit
    coeffs = np.polyfit(x, y, 1)
    x_sorted = np.sort(x)
    ax.plot(x_sorted, np.polyval(coeffs, x_sorted), color=color, linewidth=2, label='OLS fit')

    ax.text(0.05, 0.92, f'r = {r:.3f}', transform=ax.transAxes, fontsize=12,
            bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8),
            verticalalignment='top')

    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.legend(loc='lower right', fontsize=9)
    ax.grid(True, alpha=0.3)
    return ax


def plot_null_distribution(
    null_dist: np.ndarray,
    observed: float,
    ax: Optional[plt.Axes] = None,
    label: str = '',
    color: str = BLUE
) -> plt.Axes:
    """Histogram of a permutation null distribution with the observed statistic marked.

    Parameters
    ----------
    null_dist : np.ndarray
        Array of test-statistic values under the null hypothesis.
    observed : float
        Observed test statistic on the real data.
    ax : plt.Axes, optional
        Axes to draw on. Created if None.
    label : str, optional
        Label for the histogram.
    color : str, optional
        Histogram fill color, by default course blue.

    Returns
    -------
    plt.Axes
        The axes with the null distribution plot.
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(8, 4))

    ax.hist(null_dist, bins=80, color=color, alpha=0.6, edgecolor='white', linewidth=0.5, label=label or 'Null')
    ax.axvline(observed, color=RED, linewidth=2.5, linestyle='-', label=f'Observed r = {observed:.3f}')
    ax.axvline(-observed, color=RED, linewidth=2.5, linestyle='--', alpha=0.5)

    # p-value annotation
    p_value = np.mean(np.abs(null_dist) >= np.abs(observed))
    p_value = max(p_value, 1.0 / (len(null_dist) + 1))
    ax.text(0.02, 0.92, f'p = {p_value:.4f}', transform=ax.transAxes, fontsize=11,
            bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.8),
            verticalalignment='top')

    ax.set_xlabel('Correlation (r)')
    ax.set_ylabel('Count')
    ax.legend(loc='upper right', fontsize=9)
    ax.grid(True, alpha=0.3)
    return ax
