"""
Plotting utilities for the Power Analysis tutorial series.

All functions use the same course color palette as the other Training-Courses
notebooks (Correlation, Time-Frequency) and return axes for further
customization. Grid alpha = 0.3 on all axes by default.
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
from typing import Optional, Sequence

# Course color palette (shared convention across Training-Courses)
BLUE = '#1f77b4'
ORANGE = '#ff7f0e'
GREEN = '#2ca02c'
RED = '#d62728'
PURPLE = '#9467bd'


def plot_distribution_overlap(
    d: float,
    ovl: float,    
    ax: Optional[plt.Axes] = None
) -> plt.Axes:
    """Plot two unit-variance normal distributions separated by d standard
    deviations, with the overlapping region shaded.

    Parameters
    ----------
    d : float
        Standardized mean difference (Cohen's d) separating the two curves.
    ax : plt.Axes, optional
        Axes to draw on. Created if None.
    title : str, optional
        Axes title. If empty, a default title reporting d is used.

    Returns
    -------
    plt.Axes
        The axes with the overlap plot.
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(6, 4))

    x = np.linspace(-4, 4 + d, 500)
    dist1 = stats.norm.pdf(x, loc=0, scale=1)
    dist2 = stats.norm.pdf(x, loc=d, scale=1)
    overlap = np.minimum(dist1, dist2)

    ax.plot(x, dist1, color=BLUE, linewidth=2, label='Upright')
    ax.plot(x, dist2, color=RED, linewidth=2, label='Inverted')
    ax.fill_between(x, overlap, color='gray', alpha=0.4, label='Overlap')

    ax.text(0, 0.04, f'{100*ovl:.0f}%', ha='left', va='bottom', fontsize=11, color=RED)

    ax.set_xlabel('Standardized score')
    ax.set_ylabel('Density')
    ax.set_title(f'Overlap (OVL = {ovl:.2f})', fontsize=11)
    ax.legend(loc='upper right', fontsize=8)
    ax.grid(True, alpha=0.3)
    ax.set_yticks([])
    return ax


def plot_u3(
    d: float,
    u3: float,
    ax: Optional[plt.Axes] = None
) -> plt.Axes:
    """Plot Cohen's U3: two unit-variance normal distributions separated by d
    standard deviations, with a dashed line at the lower group's median and the
    proportion of the higher group exceeding that median (U3 = Phi(d)) shaded.

    The shaded region to the right of the dashed line is U3 (the fraction of
    the higher-mean group lying above the lower-mean group's median); the
    unshaded region to its left is 1 - U3.

    Parameters
    ----------
    d : float
        Standardized mean difference separating the two curves.
    u3 : float
        Cohen's U3 value (proportion in [0, 1]), used for the title and
        region annotations.
    ax : plt.Axes, optional
        Axes to draw on. Created if None.

    Returns
    -------
    plt.Axes
        The axes with the U3 plot.
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(6, 4))

    x = np.linspace(-4, 4 + d, 500)
    dist1 = stats.norm.pdf(x, loc=0, scale=1)
    dist2 = stats.norm.pdf(x, loc=d, scale=1)

    ax.plot(x, dist1, color=BLUE, linewidth=2, label='Upright (lower mean)')
    ax.plot(x, dist2, color=RED, linewidth=2, label='Inverted (higher mean)')

    # Median of the upright group (equal to its mean under normality)
    ax.axvline(0, color='black', linestyle='--', linewidth=1.5, label='upright median')

    # U3: proportion of group 2 lying to the right of group 1's median
    ax.fill_between(x, 0, dist2, where=(x >= 0), color=RED, alpha=0.25)

    # Label the two complementary regions of group 2's distribution
    ax.text(0.3, 0.04, f'{100*u3:.0f}%', ha='left', va='bottom', fontsize=11, color=RED)
    ax.text(-0.8, 0.04, f'{100*(1 - u3):.0f}%', ha='left', va='bottom', fontsize=11, color='black')

    ax.set_xlabel('Standardized score')
    ax.set_ylabel('Density')
    ax.set_title(f'U3 = {u3:.2f}', fontsize=11)
    ax.legend(loc='upper right', fontsize=8)
    ax.grid(True, alpha=0.3)
    ax.set_yticks([])
    return ax


def plot_d_variants_bar(
    labels: Sequence[str],
    values: Sequence[float],
    reference_value: Optional[float] = None,
    ax: Optional[plt.Axes] = None,
    title: str = ''
) -> plt.Axes:
    """Bar chart comparing several effect-size estimates computed on the same
    underlying data (e.g. the five within-subjects "Cohen's d" variants of
    Westfall, 2016).

    Parameters
    ----------
    labels : Sequence[str]
        Names of each effect size variant (e.g. ['d (classical)', 'd_av', ...]).
    values : Sequence[float]
        Corresponding effect size values.
    reference_value : float, optional
        If given, draws a horizontal reference line (e.g. the "true"
        between-subjects d used to simulate the data).
    ax : plt.Axes, optional
        Axes to draw on. Created if None.
    title : str, optional
        Axes title.

    Returns
    -------
    plt.Axes
        The axes with the bar chart.
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(8, 4.5))

    colors = [BLUE, GREEN, RED, ORANGE, PURPLE][:len(labels)]
    bars = ax.bar(labels, values, color=colors, edgecolor='white', linewidth=0.8)

    # Headroom so value labels never get clipped by the axes border
    ax.set_ylim(0, max(values) * 1.15)

    for bar, value in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02,
                f'{value:.2f}', ha='center', va='bottom', fontsize=9)

    if reference_value is not None:
        ax.axhline(reference_value, color='black', linestyle='--', linewidth=1.5,
                    label=f'True between-subjects d = {reference_value:.2f}')
        ax.legend(loc='upper right', fontsize=9)

    ax.set_ylabel("Effect size estimate")
    ax.set_title(title, fontsize=11)
    ax.grid(True, alpha=0.3, axis='y')
    return ax


def plot_dz_vs_r(
    d_between_values: Sequence[float],
    r_range: Optional[np.ndarray] = None,
    eeg_band: Optional[tuple] = (0.7, 0.9),
    ax: Optional[plt.Axes] = None,
    title: str = ''
) -> plt.Axes:
    """Plot the within-subjects d_z implied by one or more between-subjects
    Cohen's d values, as a function of the correlation r between repeated
    measures (Lakens, 2013, Eq. 9: d_z = d / sqrt(2*(1-r))).

    Parameters
    ----------
    d_between_values : Sequence[float]
        One or more between-subjects Cohen's d values to trace as separate curves.
    r_range : np.ndarray, optional
        Correlation values to evaluate. Defaults to np.linspace(0, 0.95, 200).
    eeg_band : tuple, optional
        (low, high) correlation range to shade as "typical EEG/ERP" region,
        by default (0.7, 0.9). Pass None to omit shading.
    ax : plt.Axes, optional
        Axes to draw on. Created if None.
    title : str, optional
        Axes title.

    Returns
    -------
    plt.Axes
        The axes with the d_z vs. r curves.
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(8, 5))

    if r_range is None:
        r_range = np.linspace(0, 0.95, 200)

    colors = [BLUE, GREEN, RED, ORANGE, PURPLE]
    for i, d_between in enumerate(d_between_values):
        d_z = d_between / np.sqrt(2 * (1 - r_range))
        ax.plot(r_range, d_z, color=colors[i % len(colors)], linewidth=2,
                label=f'd (between) = {d_between:.2f}')

    if eeg_band is not None:
        ax.axvspan(eeg_band[0], eeg_band[1], color='gray', alpha=0.15,
                    label=f'Typical EEG/ERP r ({eeg_band[0]}-{eeg_band[1]})')

    ax.axvline(0.5, color='black', linestyle=':', linewidth=1,
                label='r = 0.5 (d_z = d_between)')

    ax.set_xlabel('Correlation between repeated measures (r)')
    ax.set_ylabel('Implied Cohen\'s d_z')
    ax.set_title(title, fontsize=11)
    ax.legend(loc='upper left', fontsize=8)
    ax.grid(True, alpha=0.3)
    return ax


def plot_spss_vs_gpower_gap(
    f_squared_gpower_values: Sequence[float],
    k_levels: int = 2,
    n_subjects: int = 20,
    rho_range: Optional[np.ndarray] = None,
    ax: Optional[plt.Axes] = None,
    title: str = ''
) -> plt.Axes:
    """Plot how far SPSS's within-subjects partial eta-squared diverges from
    G*Power's default-mode partial eta-squared, for the same underlying
    effect, as a function of the correlation rho between repeated measures
    (Lakens, 2013, Appendix; Lakens & Caldwell, 2021, Box 2, Eq. 10).

    For each fixed G*Power-convention Cohen's f, SPSS's eta_p^2 is *always*
    the larger of the two, even at rho = 0: the conversion (Lakens &
    Caldwell, 2021, Eq. 10) includes finite-sample correction terms
    k/(k-1) and n/(n-1) that inflate SPSS's f^2 independently of rho (their
    product is always > 1 for any k, n > 1). The two conventions therefore
    never coincide for a real (finite k, n) design; they only converge in
    the joint limit k -> infinity and n -> infinity. The 1/(1-rho) term
    then adds a second, rho-dependent source of inflation on top of this
    rho-independent gap, which dominates as rho grows.

    Parameters
    ----------
    f_squared_gpower_values : Sequence[float]
        One or more G*Power-convention Cohen's f^2 values to trace as
        separate curve pairs.
    k_levels : int, optional
        Number of levels of the within-participant factor, by default 2.
    n_subjects : int, optional
        Number of subjects, by default 20.
    rho_range : np.ndarray, optional
        Correlation values to evaluate. Defaults to np.linspace(0, 0.95, 200).
    ax : plt.Axes, optional
        Axes to draw on. Created if None.
    title : str, optional
        Axes title.

    Returns
    -------
    plt.Axes
        The axes with the SPSS vs. G*Power eta_p^2 curves.
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(8, 5))

    if rho_range is None:
        rho_range = np.linspace(0, 0.95, 200)

    colors = [BLUE, GREEN, RED, ORANGE, PURPLE]
    for i, f_sq_gpower in enumerate(f_squared_gpower_values):
        eta2p_gpower = f_sq_gpower / (1 + f_sq_gpower)
        f_sq_spss = (f_sq_gpower * (k_levels / (k_levels - 1))
                     * (n_subjects / (n_subjects - 1)) * (1 / (1 - rho_range)))
        eta2p_spss = f_sq_spss / (1 + f_sq_spss)
        color = colors[i % len(colors)]
        ax.plot(rho_range, eta2p_spss, color=color, linewidth=2,
                label=f'SPSS eta_p^2 (f^2={f_sq_gpower:.2f})')
        ax.axhline(eta2p_gpower, color=color, linestyle='--', linewidth=1.2, alpha=0.7,
                   label=f'G*Power eta_p^2 (f^2={f_sq_gpower:.2f}, rho-independent)')

    ax.set_xlabel('Correlation between repeated measures (rho)')
    ax.set_ylabel('Partial eta-squared')
    ax.set_title(title, fontsize=11)
    ax.legend(loc='upper left', fontsize=7.5)
    ax.grid(True, alpha=0.3)
    return ax
