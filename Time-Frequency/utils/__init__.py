"""
Time-Frequency Analysis Tutorial Utilities

Provides reusable functions for signal generation, preprocessing,
data loading, and visualization across all tutorial notebooks.
"""

from .synthetic_signals import (
    generate_sine,
    generate_composite_signal,
    generate_chirp,
    generate_noise,
    generate_frequency_transition,
    generate_transient_burst,
    generate_amplitude_modulation,
    generate_synthetic_tachogram
)

from .preprocessing import (
    detect_artifacts,
    remove_artifacts,
    detrend,
    resample_tachogram,
    preprocess_pipeline,
    validate_intervals
)

from .plotting import (
    plot_time_domain,
    plot_psd,
    plot_spectrogram,
    plot_wavelet_scalogram,
    plot_hrv_bands,
    plot_comparison
)

from .data_loader import (
    load_interval_data,
    save_interval_data,
    create_synthetic_dataset,
    list_available_datasets,
    print_dataset_info
)

__all__ = [
    # Synthetic signals
    'generate_sine',
    'generate_composite_signal',
    'generate_chirp',
    'generate_noise',
    'generate_frequency_transition',
    'generate_transient_burst',
    'generate_amplitude_modulation',
    'generate_synthetic_tachogram',
    # Preprocessing
    'detect_artifacts',
    'remove_artifacts',
    'detrend',
    'resample_tachogram',
    'preprocess_pipeline',
    'validate_intervals',
    # Plotting
    'plot_time_domain',
    'plot_psd',
    'plot_spectrogram',
    'plot_wavelet_scalogram',
    'plot_hrv_bands',
    'plot_comparison',
    # Data loading
    'load_interval_data',
    'save_interval_data',
    'create_synthetic_dataset',
    'list_available_datasets',
    'print_dataset_info'
]
