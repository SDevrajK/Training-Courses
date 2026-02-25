"""
Correlation Analysis Tutorial Utilities

Provides reusable functions for signal generation, correlation computation,
and visualization across all tutorial notebooks.
"""

from .signal_generators import (
    generate_ar_process,
    generate_random_walk,
    generate_lagged_pair,
    generate_multi_subject_data
)

from .correlation_tools import (
    compute_acf,
    compute_ccf,
    estimate_n_eff,
    permutation_test,
    fisher_z,
    fisher_z_inv
)

from .plotting import (
    plot_acf_bars,
    plot_ccf,
    plot_scatter_with_fit,
    plot_null_distribution
)

__all__ = [
    # Signal generators
    'generate_ar_process',
    'generate_random_walk',
    'generate_lagged_pair',
    'generate_multi_subject_data',
    # Correlation tools
    'compute_acf',
    'compute_ccf',
    'estimate_n_eff',
    'permutation_test',
    'fisher_z',
    'fisher_z_inv',
    # Plotting
    'plot_acf_bars',
    'plot_ccf',
    'plot_scatter_with_fit',
    'plot_null_distribution'
]
