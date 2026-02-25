"""
Plotting Configuration Module

Standardized visualization settings for all tutorial lessons.
Ensures consistent figure quality, colors, and styling across tutorials.
"""

import matplotlib.pyplot as plt
import matplotlib as mpl
import seaborn as sns
import numpy as np
from typing import Tuple, Optional


def set_plot_style() -> None:
    """
    Configure matplotlib and seaborn for publication-quality plots.

    Sets up:
    - Figure aesthetics (style, context)
    - Color palette (colorblind-friendly)
    - Font sizes and styles
    - Grid appearance
    """
    # Set seaborn style for better defaults
    sns.set_style("whitegrid")
    sns.set_context("notebook", font_scale=1.1)

    # Use colorblind-friendly palette
    sns.set_palette("husl")

    # Configure matplotlib
    mpl.rcParams['figure.dpi'] = 100  # Screen DPI
    mpl.rcParams['savefig.dpi'] = 300  # Export DPI for publication quality
    mpl.rcParams['font.size'] = 11
    mpl.rcParams['axes.labelsize'] = 12
    mpl.rcParams['axes.titlesize'] = 14
    mpl.rcParams['xtick.labelsize'] = 10
    mpl.rcParams['ytick.labelsize'] = 10
    mpl.rcParams['legend.fontsize'] = 10
    mpl.rcParams['figure.titlesize'] = 14

    # Grid settings
    mpl.rcParams['grid.alpha'] = 0.3
    mpl.rcParams['grid.linewidth'] = 0.5

    # Legend settings
    mpl.rcParams['legend.framealpha'] = 0.95
    mpl.rcParams['legend.edgecolor'] = 'black'

    # Line settings
    mpl.rcParams['lines.linewidth'] = 2.0
    mpl.rcParams['lines.markersize'] = 6

    # Figure layout
    mpl.rcParams['figure.autolayout'] = True


def get_figure_size(plot_type: str = 'default') -> Tuple[int, int]:
    """
    Get standard figure size based on plot type.

    Parameters
    ----------
    plot_type : str
        Type of plot: 'default', 'wide', 'tall', 'square', 'presentation'

    Returns
    -------
    tuple
        (width, height) in inches
    """
    sizes = {
        'default': (12, 8),      # 3:2 aspect ratio for most plots
        'wide': (14, 6),         # For time series or wide comparisons
        'tall': (8, 10),         # For stacked subplots
        'square': (8, 8),        # For single plots
        'presentation': (16, 10) # For large displays
    }
    return sizes.get(plot_type, sizes['default'])


def get_colorblind_palette(n_colors: int = 8) -> list:
    """
    Get colorblind-friendly color palette.

    Uses Paul Tol's vibrant color scheme which is designed to be
    readable for people with common types of color blindness.

    Parameters
    ----------
    n_colors : int
        Number of colors to return

    Returns
    -------
    list
        List of color hex codes
    """
    # Paul Tol vibrant palette (colorblind safe)
    palette = [
        '#EE7733',  # orange
        '#0077BB',  # blue
        '#33BBEE',  # cyan
        '#EE3377',  # pink
        '#CC3311',  # red
        '#009988',  # teal
        '#BBBBBB',  # gray
        '#000000'   # black
    ]
    return palette[:n_colors]


def plot_coefficient_path(
    alphas: np.ndarray,
    coefs: np.ndarray,
    feature_names: Optional[list] = None,
    title: str = 'Ridge Coefficient Path',
    filename: Optional[str] = None
) -> Tuple[plt.Figure, plt.Axes]:
    """
    Create coefficient path plot (coefficients vs log(alpha)).

    This is the primary visualization for understanding regularization effects.
    Shows how coefficients shrink as regularization strength (alpha) increases.

    Parameters
    ----------
    alphas : np.ndarray
        Array of alpha values (shape: n_alphas)
    coefs : np.ndarray
        Coefficient matrix (shape: n_alphas, n_features)
    feature_names : list, optional
        Names of features for legend. If None, uses F0, F1, ...
    title : str
        Plot title
    filename : str, optional
        If provided, saves figure to this filename

    Returns
    -------
    fig : plt.Figure
        Figure object
    ax : plt.Axes
        Axes object
    """
    fig, ax = plt.subplots(figsize=get_figure_size('default'))

    # Create a colormap with enough distinct colors for all features
    # Use tab10 (10 colors) if available, otherwise use husl with explicit color assignment
    n_features = coefs.shape[1]
    if n_features <= 10:
        # Use tab10 colormap which has 10 highly distinguishable colors
        colors = plt.cm.tab10(np.linspace(0, 1, n_features))
    else:
        # For more than 10 features, use husl which generates more colors
        palette = sns.color_palette("husl", n_features)
        colors = palette

    # Plot coefficient paths with assigned colors
    for i in range(n_features):
        ax.plot(alphas, coefs[:, i], label=feature_names[i] if feature_names else f'F{i}',
                linewidth=2.5, alpha=0.8, color=colors[i])

    # Log scale for alpha (more intuitive visualization)
    ax.set_xscale('log')
    ax.invert_xaxis()  # Invert so regularization increases left to right

    ax.set_xlabel('Regularization strength (α)', fontsize=12, fontweight='bold')
    ax.set_ylabel('Coefficient value', fontsize=12, fontweight='bold')
    ax.set_title(title, fontsize=14, fontweight='bold', pad=20)
    ax.grid(True, alpha=0.3)
    ax.legend(loc='best', framealpha=0.95)

    if filename:
        fig.savefig(filename, dpi=300, bbox_inches='tight')

    return fig, ax


def plot_cv_scores(
    alphas: np.ndarray,
    train_scores: np.ndarray,
    test_scores: np.ndarray,
    title: str = 'Cross-Validation Scores',
    filename: Optional[str] = None
) -> Tuple[plt.Figure, plt.Axes]:
    """
    Create cross-validation score plot.

    Shows how model performance changes with regularization strength,
    helping identify the optimal alpha value.

    Parameters
    ----------
    alphas : np.ndarray
        Array of alpha values
    train_scores : np.ndarray
        Training scores (mean and std if shape is (n_alphas, 2))
    test_scores : np.ndarray
        Test scores (mean and std)
    title : str
        Plot title
    filename : str, optional
        If provided, saves figure to this filename

    Returns
    -------
    fig : plt.Figure
        Figure object
    ax : plt.Axes
        Axes object
    """
    fig, ax = plt.subplots(figsize=get_figure_size('default'))

    # Handle both simple arrays and arrays with std deviations
    if train_scores.ndim == 2:
        ax.fill_between(alphas, train_scores[:, 0] - train_scores[:, 1],
                        train_scores[:, 0] + train_scores[:, 1],
                        alpha=0.2, color='#0077BB', label='Train ±1 std')
        ax.plot(alphas, train_scores[:, 0], 'o-', color='#0077BB',
                label='Train mean', linewidth=2.5, markersize=6)
    else:
        ax.plot(alphas, train_scores, 'o-', color='#0077BB',
                label='Train score', linewidth=2.5, markersize=6)

    if test_scores.ndim == 2:
        ax.fill_between(alphas, test_scores[:, 0] - test_scores[:, 1],
                        test_scores[:, 0] + test_scores[:, 1],
                        alpha=0.2, color='#EE7733', label='Test ±1 std')
        ax.plot(alphas, test_scores[:, 0], 's-', color='#EE7733',
                label='Test mean', linewidth=2.5, markersize=6)
    else:
        ax.plot(alphas, test_scores, 's-', color='#EE7733',
                label='Test score', linewidth=2.5, markersize=6)

    ax.set_xscale('log')
    ax.set_xlabel('Regularization strength (α)', fontsize=12, fontweight='bold')
    ax.set_ylabel('Score', fontsize=12, fontweight='bold')
    ax.set_title(title, fontsize=14, fontweight='bold', pad=20)
    ax.grid(True, alpha=0.3)
    ax.legend(loc='best', framealpha=0.95)

    if filename:
        fig.savefig(filename, dpi=300, bbox_inches='tight')

    return fig, ax


def plot_predictions(
    y_actual: np.ndarray,
    y_pred: np.ndarray,
    title: str = 'Predicted vs Actual',
    subset_label: str = 'Test Set',
    filename: Optional[str] = None
) -> Tuple[plt.Figure, plt.Axes]:
    """
    Create predicted vs actual scatter plot.

    Parameters
    ----------
    y_actual : np.ndarray
        Actual values
    y_pred : np.ndarray
        Predicted values
    title : str
        Plot title
    subset_label : str
        Label for the data subset (e.g., 'Test Set')
    filename : str, optional
        If provided, saves figure to this filename

    Returns
    -------
    fig : plt.Figure
        Figure object
    ax : plt.Axes
        Axes object
    """
    from sklearn.metrics import r2_score

    fig, ax = plt.subplots(figsize=get_figure_size('square'))

    # Calculate R² score
    r2 = r2_score(y_actual, y_pred)

    # Plot scatter
    ax.scatter(y_actual, y_pred, alpha=0.6, s=50, color='#0077BB', edgecolors='black', linewidth=0.5)

    # Perfect prediction line
    lims = [min(y_actual.min(), y_pred.min()), max(y_actual.max(), y_pred.max())]
    ax.plot(lims, lims, 'k--', alpha=0.5, linewidth=2, label='Perfect prediction')

    ax.set_xlabel('Actual values', fontsize=12, fontweight='bold')
    ax.set_ylabel('Predicted values', fontsize=12, fontweight='bold')
    ax.set_title(f'{title}\n{subset_label} (R² = {r2:.3f})', fontsize=14, fontweight='bold', pad=20)
    ax.grid(True, alpha=0.3)
    ax.set_aspect('equal', adjustable='box')
    ax.legend(loc='best', framealpha=0.95)

    if filename:
        fig.savefig(filename, dpi=300, bbox_inches='tight')

    return fig, ax


def plot_residuals(
    residuals: np.ndarray,
    y_pred: np.ndarray,
    title: str = 'Residual Analysis',
    filename: Optional[str] = None
) -> Tuple[plt.Figure, np.ndarray]:
    """
    Create residual diagnostic plots.

    Parameters
    ----------
    residuals : np.ndarray
        Residual values
    y_pred : np.ndarray
        Predicted values
    title : str
        Plot title
    filename : str, optional
        If provided, saves figure to this filename

    Returns
    -------
    fig : plt.Figure
        Figure object
    axes : np.ndarray
        Array of axes objects
    """
    from scipy import stats

    fig, axes = plt.subplots(2, 2, figsize=get_figure_size('default'))

    # 1. Residuals vs Predicted
    axes[0, 0].scatter(y_pred, residuals, alpha=0.6, s=50, color='#0077BB', edgecolors='black', linewidth=0.5)
    axes[0, 0].axhline(y=0, color='r', linestyle='--', alpha=0.5)
    axes[0, 0].set_xlabel('Predicted values', fontweight='bold')
    axes[0, 0].set_ylabel('Residuals', fontweight='bold')
    axes[0, 0].set_title('Residuals vs Fitted', fontweight='bold')
    axes[0, 0].grid(True, alpha=0.3)

    # 2. Histogram of residuals
    axes[0, 1].hist(residuals, bins=30, color='#0077BB', alpha=0.7, edgecolor='black')
    axes[0, 1].set_xlabel('Residuals', fontweight='bold')
    axes[0, 1].set_ylabel('Frequency', fontweight='bold')
    axes[0, 1].set_title('Distribution of Residuals', fontweight='bold')
    axes[0, 1].grid(True, alpha=0.3, axis='y')

    # 3. Q-Q plot
    stats.probplot(residuals, dist="norm", plot=axes[1, 0])
    axes[1, 0].set_title('Normal Q-Q Plot', fontweight='bold')
    axes[1, 0].grid(True, alpha=0.3)

    # 4. Scale-location plot
    standardized_residuals = residuals / residuals.std()
    axes[1, 1].scatter(y_pred, np.sqrt(np.abs(standardized_residuals)), alpha=0.6, s=50,
                       color='#0077BB', edgecolors='black', linewidth=0.5)
    axes[1, 1].set_xlabel('Predicted values', fontweight='bold')
    axes[1, 1].set_ylabel('√|Standardized Residuals|', fontweight='bold')
    axes[1, 1].set_title('Scale-Location', fontweight='bold')
    axes[1, 1].grid(True, alpha=0.3)

    fig.suptitle(title, fontsize=14, fontweight='bold', y=1.00)
    fig.tight_layout()

    if filename:
        fig.savefig(filename, dpi=300, bbox_inches='tight')

    return fig, axes


def plot_eeg_topomap(
    coefficients: np.ndarray,
    channel_positions: Optional[np.ndarray] = None,
    title: str = 'EEG Topomap',
    filename: Optional[str] = None,
    cmap: str = 'RdBu_r'
) -> Tuple[plt.Figure, plt.Axes]:
    """
    Create EEG topographic map of coefficients.

    Parameters
    ----------
    coefficients : np.ndarray
        Coefficient values for each channel
    channel_positions : np.ndarray, optional
        (n_channels, 2) array of (x, y) positions. If None, arranges in 2D grid.
    title : str
        Plot title
    filename : str, optional
        If provided, saves figure to this filename
    cmap : str
        Colormap to use

    Returns
    -------
    fig : plt.Figure
        Figure object
    ax : plt.Axes
        Axes object
    """
    from scipy.interpolate import griddata

    fig, ax = plt.subplots(figsize=get_figure_size('square'))

    n_channels = len(coefficients)

    # Create default positions if not provided
    if channel_positions is None:
        # Simple grid arrangement
        grid_size = int(np.ceil(np.sqrt(n_channels)))
        x_pos = np.tile(np.arange(grid_size), grid_size)[:n_channels]
        y_pos = np.repeat(np.arange(grid_size), grid_size)[:n_channels]
        channel_positions = np.column_stack([x_pos, y_pos])

    # Create interpolation grid
    x_grid = np.linspace(channel_positions[:, 0].min(), channel_positions[:, 0].max(), 100)
    y_grid = np.linspace(channel_positions[:, 1].min(), channel_positions[:, 1].max(), 100)
    X, Y = np.meshgrid(x_grid, y_grid)

    # Interpolate coefficients
    Z = griddata(channel_positions, coefficients, (X, Y), method='cubic')

    # Plot
    im = ax.contourf(X, Y, Z, levels=15, cmap=cmap, alpha=0.8)
    ax.scatter(channel_positions[:, 0], channel_positions[:, 1],
               c='black', s=50, zorder=5, edgecolors='white', linewidth=1)

    cbar = fig.colorbar(im, ax=ax, label='Coefficient value')
    ax.set_xlabel('X position', fontsize=12, fontweight='bold')
    ax.set_ylabel('Y position', fontsize=12, fontweight='bold')
    ax.set_title(title, fontsize=14, fontweight='bold', pad=20)
    ax.set_aspect('equal')

    if filename:
        fig.savefig(filename, dpi=300, bbox_inches='tight')

    return fig, ax
