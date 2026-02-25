"""
Consistent plotting utilities for time-frequency analysis tutorials.

Provides standardized visualization functions with uniform styling
and labels for all notebooks.
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from typing import Optional, Tuple


# Default style settings
FIGSIZE_DEFAULT = (12, 5)
FIGSIZE_TALL = (10, 8)
DPI = 100
COLORS = {
    'signal': '#1f77b4',      # blue
    'freq': '#ff7f0e',        # orange
    'hrv': '#2ca02c',         # green
    'artifact': '#d62728',    # red
    'noise': '#9467bd'        # purple
}


def plot_time_domain(
    t: np.ndarray,
    signal: np.ndarray,
    title: str = "Signal in Time Domain",
    xlabel: str = "Time (s)",
    ylabel: str = "Amplitude",
    figsize: Tuple[int, int] = FIGSIZE_DEFAULT,
    color: str = None
) -> Tuple[plt.Figure, plt.Axes]:
    """
    Plot signal in time domain.
    
    Parameters
    ----------
    t : np.ndarray
        Time vector
    signal : np.ndarray
        Signal values
    title : str, optional
        Plot title
    xlabel : str, optional
        X-axis label
    ylabel : str, optional
        Y-axis label
    figsize : tuple, optional
        Figure size (width, height)
    color : str, optional
        Line color
    
    Returns
    -------
    fig : plt.Figure
        Figure object
    ax : plt.Axes
        Axes object
    """
    fig, ax = plt.subplots(figsize=figsize, dpi=DPI)
    color = color or COLORS['signal']
    ax.plot(t, signal, color=color, linewidth=1.5, alpha=0.8)
    ax.set_xlabel(xlabel, fontsize=11)
    ax.set_ylabel(ylabel, fontsize=11)
    ax.set_title(title, fontsize=12, fontweight='bold')
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    return fig, ax


def plot_psd(
    frequencies: np.ndarray,
    power: np.ndarray,
    title: str = "Power Spectral Density",
    xlabel: str = "Frequency (Hz)",
    ylabel: str = "Power (V²/Hz)",
    figsize: Tuple[int, int] = FIGSIZE_DEFAULT,
    log_scale: bool = False,
    color: str = None,
    xlim: Optional[Tuple[float, float]] = None,
    ylim: Optional[Tuple[float, float]] = None
) -> Tuple[plt.Figure, plt.Axes]:
    """
    Plot power spectral density.
    
    Parameters
    ----------
    frequencies : np.ndarray
        Frequency vector
    power : np.ndarray
        Power values
    title : str, optional
        Plot title
    xlabel : str, optional
        X-axis label
    ylabel : str, optional
        Y-axis label
    figsize : tuple, optional
        Figure size
    log_scale : bool, optional
        Use log scale for both axes (default: False)
    color : str, optional
        Line color
    xlim : tuple, optional
        X-axis limits
    ylim : tuple, optional
        Y-axis limits
    
    Returns
    -------
    fig : plt.Figure
        Figure object
    ax : plt.Axes
        Axes object
    """
    fig, ax = plt.subplots(figsize=figsize, dpi=DPI)
    color = color or COLORS['freq']
    ax.plot(frequencies, power, color=color, linewidth=1.5, alpha=0.8)
    
    if log_scale:
        ax.set_xscale('log')
        ax.set_yscale('log')
    
    ax.set_xlabel(xlabel, fontsize=11)
    ax.set_ylabel(ylabel, fontsize=11)
    ax.set_title(title, fontsize=12, fontweight='bold')
    
    if xlim:
        ax.set_xlim(xlim)
    if ylim:
        ax.set_ylim(ylim)
    
    ax.grid(True, alpha=0.3, which='both')
    plt.tight_layout()
    return fig, ax


def plot_spectrogram(
    t: np.ndarray,
    f: np.ndarray,
    Sxx: np.ndarray,
    title: str = "Spectrogram (STFT)",
    xlabel: str = "Time (s)",
    ylabel: str = "Frequency (Hz)",
    figsize: Tuple[int, int] = FIGSIZE_DEFAULT,
    cmap: str = 'viridis',
    log_power: bool = False,
    vmin: Optional[float] = None,
    vmax: Optional[float] = None,
    ylim: Optional[Tuple[float, float]] = None
) -> Tuple[plt.Figure, plt.Axes]:
    """
    Plot spectrogram (time-frequency representation).
    
    Parameters
    ----------
    t : np.ndarray
        Time vector
    f : np.ndarray
        Frequency vector
    Sxx : np.ndarray
        Spectrogram power (time x frequency)
    title : str, optional
        Plot title
    xlabel : str, optional
        X-axis label
    ylabel : str, optional
        Y-axis label
    figsize : tuple, optional
        Figure size
    cmap : str, optional
        Colormap (default: 'viridis')
    log_power : bool, optional
        Log scale for power (default: False)
    vmin : float, optional
        Colorbar minimum
    vmax : float, optional
        Colorbar maximum
    ylim : tuple, optional
        Y-axis (frequency) limits
    
    Returns
    -------
    fig : plt.Figure
        Figure object
    ax : plt.Axes
        Axes object
    """
    fig, ax = plt.subplots(figsize=figsize, dpi=DPI)
    
    # Prepare power data
    if log_power:
        Sxx_plot = np.log10(Sxx + 1e-12)
    else:
        Sxx_plot = Sxx
    
    # Plot spectrogram
    im = ax.pcolormesh(t, f, Sxx_plot, shading='auto', cmap=cmap, vmin=vmin, vmax=vmax)
    
    ax.set_xlabel(xlabel, fontsize=11)
    ax.set_ylabel(ylabel, fontsize=11)
    ax.set_title(title, fontsize=12, fontweight='bold')
    
    if ylim:
        ax.set_ylim(ylim)
    
    cbar = plt.colorbar(im, ax=ax, label='Power (dB)' if log_power else 'Power')
    plt.tight_layout()
    return fig, ax


def plot_wavelet_scalogram(
    t: np.ndarray,
    scales: np.ndarray,
    coef: np.ndarray,
    title: str = "Wavelet Scalogram",
    xlabel: str = "Time (s)",
    ylabel: str = "Period (s)",
    figsize: Tuple[int, int] = FIGSIZE_DEFAULT,
    cmap: str = 'viridis',
    log_scale: bool = True
) -> Tuple[plt.Figure, plt.Axes]:
    """
    Plot wavelet scalogram (CWT results).
    
    Parameters
    ----------
    t : np.ndarray
        Time vector
    scales : np.ndarray
        Wavelet scales
    coef : np.ndarray
        Wavelet coefficients (scales x time)
    title : str, optional
        Plot title
    xlabel : str, optional
        X-axis label
    ylabel : str, optional
        Y-axis label
    figsize : tuple, optional
        Figure size
    cmap : str, optional
        Colormap (default: 'viridis')
    log_scale : bool, optional
        Use log scale for scales (default: True)
    
    Returns
    -------
    fig : plt.Figure
        Figure object
    ax : plt.Axes
        Axes object
    """
    fig, ax = plt.subplots(figsize=figsize, dpi=DPI)
    
    # Plot power (absolute value of coefficients)
    im = ax.contourf(
        t, scales, np.abs(coef),
        levels=50, cmap=cmap, norm=LogNorm() if log_scale else None
    )
    
    if log_scale:
        ax.set_yscale('log')
    
    ax.set_xlabel(xlabel, fontsize=11)
    ax.set_ylabel(ylabel, fontsize=11)
    ax.set_title(title, fontsize=12, fontweight='bold')
    
    cbar = plt.colorbar(im, ax=ax, label='|Coefficient|')
    plt.tight_layout()
    return fig, ax


def plot_hrv_bands(
    frequencies: np.ndarray,
    power: np.ndarray,
    bands: dict = None,
    title: str = "HRV Frequency Bands",
    figsize: Tuple[int, int] = FIGSIZE_DEFAULT
) -> Tuple[plt.Figure, plt.Axes]:
    """
    Plot PSD with standard HRV frequency bands highlighted.
    
    Parameters
    ----------
    frequencies : np.ndarray
        Frequency vector
    power : np.ndarray
        Power spectral density
    bands : dict, optional
        Band definitions (default: Task Force 1996 standard)
        Keys: 'VLF', 'LF', 'HF'
        Values: (start_Hz, end_Hz, color)
    title : str, optional
        Plot title
    figsize : tuple, optional
        Figure size
    
    Returns
    -------
    fig : plt.Figure
        Figure object
    ax : plt.Axes
        Axes object
    """
    if bands is None:
        bands = {
            'VLF': (0.003, 0.04, '#ff9999'),
            'LF': (0.04, 0.15, '#99ccff'),
            'HF': (0.15, 0.4, '#99ff99')
        }
    
    fig, ax = plt.subplots(figsize=figsize, dpi=DPI)
    
    # Plot main spectrum
    ax.plot(frequencies, power, color='black', linewidth=2, label='PSD', zorder=3)
    
    # Shade bands
    for band_name, (f_min, f_max, color) in bands.items():
        ax.axvspan(f_min, f_max, alpha=0.2, color=color, label=f'{band_name} ({f_min:.3f}-{f_max:.3f} Hz)')
    
    ax.set_xlabel('Frequency (Hz)', fontsize=11)
    ax.set_ylabel('Power (ms²/Hz)', fontsize=11)
    ax.set_title(title, fontsize=12, fontweight='bold')
    ax.legend(loc='upper right', fontsize=9)
    ax.grid(True, alpha=0.3)
    
    # Typical HRV range
    ax.set_xlim([0, 0.5])
    
    plt.tight_layout()
    return fig, ax


def plot_comparison(
    t: np.ndarray,
    signals: dict,
    title: str = "Signal Comparison",
    figsize: Tuple[int, int] = FIGSIZE_TALL,
    n_cols: int = 1
) -> Tuple[plt.Figure, np.ndarray]:
    """
    Plot multiple signals for comparison.
    
    Parameters
    ----------
    t : np.ndarray
        Time vector
    signals : dict
        Dictionary of signal_name -> signal_data
    title : str, optional
        Overall title
    figsize : tuple, optional
        Figure size
    n_cols : int, optional
        Number of subplot columns (default: 1)
    
    Returns
    -------
    fig : plt.Figure
        Figure object
    axes : np.ndarray
        Array of axes objects
    """
    n_signals = len(signals)
    n_rows = int(np.ceil(n_signals / n_cols))
    
    fig, axes = plt.subplots(
        n_rows, n_cols,
        figsize=figsize, dpi=DPI,
        sharex=True
    )
    
    if n_signals == 1:
        axes = np.array([axes])
    elif n_rows == 1 and n_cols == 1:
        axes = axes.reshape(1, 1)
    elif n_rows == 1 or n_cols == 1:
        axes = axes.reshape(-1, 1) if n_cols == 1 else axes.reshape(1, -1)
    
    axes_flat = axes.flat
    
    for ax, (name, signal) in zip(axes_flat, signals.items()):
        ax.plot(t, signal, color=COLORS['signal'], linewidth=1, alpha=0.8)
        ax.set_ylabel(name, fontsize=10)
        ax.grid(True, alpha=0.3)
    
    axes_flat[-1].set_xlabel('Time (s)', fontsize=10)
    fig.suptitle(title, fontsize=13, fontweight='bold')
    plt.tight_layout()
    return fig, axes
