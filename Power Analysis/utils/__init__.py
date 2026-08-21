"""
Power Analysis Tutorial Utilities

Provides reusable functions for effect size computation, sample generation,
and visualization across all tutorial notebooks.
"""

from .effect_size_tools import (
    cohens_d_independent,
    hedges_g_independent,
    sd_diff_from_correlation,
    cohens_dz_from_moments,
    cohens_d_av,
    cohens_d_rm,
    cohens_d_naive_t_conversion,
    d_between_to_dz,
    dz_to_d_between,
    overlap_coefficient,
    cohens_u3,
    eta_squared,
    partial_eta_squared_from_ss,
    partial_eta_squared_from_F,
    cohens_f_from_eta_squared,
    eta_squared_from_cohens_f,
    cohens_f_from_pattern_of_means,
    omega_squared_between,
    partial_omega_squared,
    omega_squared_within,
    generalized_omega_squared_one_way_within,
    gpower_f_squared_to_spss_f_squared,
    spss_f_squared_to_gpower_f_squared,
    spss_partial_eta_sq_to_gpower_partial_eta_sq
)

from .sample_generators import (
    simulate_independent_groups,
    simulate_paired_samples,
    simulate_one_way_between,
    simulate_one_way_within,
    simulate_within_subjects_general
)

from .plotting import (
    plot_distribution_overlap,
    plot_u3,
    plot_d_variants_bar,
    plot_dz_vs_r,
    plot_spss_vs_gpower_gap
)

__all__ = [
    # Effect size tools (d-family)
    'cohens_d_independent',
    'hedges_g_independent',
    'sd_diff_from_correlation',
    'cohens_dz_from_moments',
    'cohens_d_av',
    'cohens_d_rm',
    'cohens_d_naive_t_conversion',
    'd_between_to_dz',
    'dz_to_d_between',
    'overlap_coefficient',
    'cohens_u3',
    # Effect size tools (ANOVA / r-family)
    'eta_squared',
    'partial_eta_squared_from_ss',
    'partial_eta_squared_from_F',
    'cohens_f_from_eta_squared',
    'eta_squared_from_cohens_f',
    'cohens_f_from_pattern_of_means',
    'omega_squared_between',
    'partial_omega_squared',
    'omega_squared_within',
    'generalized_omega_squared_one_way_within',
    'gpower_f_squared_to_spss_f_squared',
    'spss_f_squared_to_gpower_f_squared',
    'spss_partial_eta_sq_to_gpower_partial_eta_sq',
    # Sample generators
    'simulate_independent_groups',
    'simulate_paired_samples',
    'simulate_one_way_between',
    'simulate_one_way_within',
    'simulate_within_subjects_general',
    # Plotting
    'plot_distribution_overlap',
    'plot_u3',
    'plot_d_variants_bar',
    'plot_dz_vs_r',
    'plot_spss_vs_gpower_gap'
]
