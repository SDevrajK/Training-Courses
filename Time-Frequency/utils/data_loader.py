"""
Data loading utilities for HRV/PRV interval analysis.

Handles loading user data and managing dataset access.
"""

import numpy as np
import os
from pathlib import Path
from typing import Tuple, Optional, Dict
import json


def load_interval_data(
    filepath: str,
    format: str = 'auto',
    sample_rate: Optional[float] = None
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Load pre-extracted RR/PP interval data from file.
    
    Parameters
    ----------
    filepath : str
        Path to interval data file
    format : str, optional
        Data format: 'auto', 'csv', 'npy', 'txt' (default: 'auto')
    sample_rate : float, optional
        If provided, assumes data is beat times and calculates intervals
    
    Returns
    -------
    beat_times : np.ndarray
        Time of beat detections (seconds)
    intervals : np.ndarray
        RR/PP intervals (milliseconds)
    
    Notes
    -----
    Supports multiple formats:
    - CSV: Two columns (beat_times, intervals) with header
    - NPY: NumPy binary format
    - TXT: Space/tab-separated values
    """
    filepath = Path(filepath)
    
    if not filepath.exists():
        raise FileNotFoundError(f"File not found: {filepath}")
    
    # Auto-detect format if not specified
    if format == 'auto':
        suffix = filepath.suffix.lower()
        if suffix == '.csv':
            format = 'csv'
        elif suffix == '.npy':
            format = 'npy'
        elif suffix == '.txt':
            format = 'txt'
        else:
            raise ValueError(f"Cannot auto-detect format for {suffix}")
    
    # Load data
    if format == 'csv':
        # Assuming CSV with columns: beat_times, intervals
        data = np.genfromtxt(
            filepath,
            delimiter=',',
            skip_header=1,
            dtype=float
        )
        if data.ndim == 1:
            # Single column - assume intervals only
            intervals = data
            beat_times = np.cumsum(intervals) / 1000  # Convert to seconds
        else:
            beat_times = data[:, 0]
            intervals = data[:, 1]
    
    elif format == 'npy':
        data = np.load(filepath)
        if data.ndim == 1:
            # Single column - assume intervals only
            intervals = data
            beat_times = np.cumsum(intervals) / 1000
        elif data.ndim == 2 and data.shape[1] == 2:
            beat_times = data[:, 0]
            intervals = data[:, 1]
        else:
            raise ValueError(f"Unexpected data shape: {data.shape}")
    
    elif format == 'txt':
        # Space or tab-separated
        data = np.loadtxt(filepath)
        if data.ndim == 1:
            intervals = data
            beat_times = np.cumsum(intervals) / 1000
        elif data.ndim == 2 and data.shape[1] == 2:
            beat_times = data[:, 0]
            intervals = data[:, 1]
        else:
            raise ValueError(f"Unexpected data shape: {data.shape}")
    
    else:
        raise ValueError(f"Unknown format: {format}")
    
    # Ensure correct units and shapes
    intervals = np.asarray(intervals, dtype=float)
    beat_times = np.asarray(beat_times, dtype=float)
    
    if len(beat_times) != len(intervals):
        raise ValueError("beat_times and intervals must have same length")
    
    return beat_times, intervals


def save_interval_data(
    beat_times: np.ndarray,
    intervals: np.ndarray,
    filepath: str,
    format: str = 'csv',
    metadata: Optional[Dict] = None
) -> None:
    """
    Save interval data to file.
    
    Parameters
    ----------
    beat_times : np.ndarray
        Time of beat detections (seconds)
    intervals : np.ndarray
        RR/PP intervals (milliseconds)
    filepath : str
        Output file path
    format : str, optional
        Save format: 'csv', 'npy', 'txt' (default: 'csv')
    metadata : dict, optional
        Additional metadata to save (CSV only)
    """
    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)
    
    if format == 'csv':
        # Save with header and metadata comment
        header = "beat_time_sec,interval_ms"
        data = np.column_stack([beat_times, intervals])
        np.savetxt(
            filepath,
            data,
            delimiter=',',
            header=header,
            comments='# '
        )
        
        # Save metadata if provided
        if metadata:
            metadata_file = filepath.with_stem(filepath.stem + '_metadata')
            with open(metadata_file, 'w') as f:
                json.dump(metadata, f, indent=2)
    
    elif format == 'npy':
        np.save(filepath, np.column_stack([beat_times, intervals]))
    
    elif format == 'txt':
        np.savetxt(filepath, np.column_stack([beat_times, intervals]))
    
    else:
        raise ValueError(f"Unknown format: {format}")


def create_synthetic_dataset(
    output_dir: str = './data',
    dataset_name: str = 'synthetic_example',
    duration: float = 300,
    mean_hr: float = 70,
    respiratory_frequency: float = 0.25
) -> Tuple[str, str]:
    """
    Create example synthetic HRV dataset.
    
    Parameters
    ----------
    output_dir : str, optional
        Output directory (default: './data')
    dataset_name : str, optional
        Dataset name (default: 'synthetic_example')
    duration : float, optional
        Duration in seconds (default: 300 = 5 minutes)
    mean_hr : float, optional
        Mean heart rate in bpm (default: 70)
    respiratory_frequency : float, optional
        Respiratory frequency in Hz (default: 0.25 = 15 breaths/min)
    
    Returns
    -------
    filepath : str
        Path to saved dataset
    info : str
        Description of dataset
    """
    from .synthetic_signals import generate_synthetic_tachogram
    
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Generate synthetic data
    beat_times, intervals = generate_synthetic_tachogram(
        duration=duration,
        mean_hr=mean_hr,
        respiratory_frequency=respiratory_frequency,
        seed=42  # For reproducibility
    )
    
    # Save
    filepath = output_path / f"{dataset_name}.csv"
    metadata = {
        'type': 'synthetic_tachogram',
        'duration_sec': float(duration),
        'mean_hr_bpm': float(mean_hr),
        'respiratory_frequency_hz': float(respiratory_frequency),
        'n_beats': int(len(beat_times)),
        'description': f'Synthetic HRV data: {duration}s at {mean_hr} bpm with respiratory modulation'
    }
    save_interval_data(beat_times, intervals, str(filepath), metadata=metadata)
    
    info = f"Created synthetic dataset: {filepath}\n"
    info += f"  Duration: {duration}s ({duration/60:.1f} minutes)\n"
    info += f"  Mean HR: {mean_hr} bpm\n"
    info += f"  Respiratory frequency: {respiratory_frequency} Hz\n"
    info += f"  Number of beats: {len(beat_times)}\n"
    
    return str(filepath), info


def list_available_datasets() -> Dict[str, str]:
    """
    List available public datasets for HRV/PRV analysis.
    
    Returns
    -------
    datasets : dict
        Dictionary mapping dataset name to description/URL
    """
    return {
        'MIT-BIH Arrhythmia Database': {
            'url': 'https://www.physionet.org/content/mitdb/1.0.0/',
            'description': '48 half-hour ECG recordings, beat annotations available',
            'suitable_for': 'Notebooks 6-8 (HRV analysis)'
        },
        'BIDMC CHF Database': {
            'url': 'https://archive.physionet.org/physiobank/database/',
            'description': 'Long-term ECGs from CHF subjects, pathological patterns',
            'suitable_for': 'Advanced HRV analysis'
        },
        'GalaxyPPG Dataset': {
            'url': 'https://www.nature.com/articles/s41597-025-05152-z',
            'description': 'Wrist-worn PPG + chest ECG, 24 participants',
            'suitable_for': 'Notebooks 6-8 (PRV vs HRV validation)'
        },
        'Pulse Transit Time PPG Dataset': {
            'url': 'https://physionet.org/content/pulse-transit-time-ppg/1.1.0/',
            'description': 'Multi-sensor PPG from 22 subjects with physical activities',
            'suitable_for': 'Notebooks 6-8 (PRV analysis)'
        }
    }


def print_dataset_info() -> None:
    """Print information about available datasets."""
    datasets = list_available_datasets()
    print("Available Public Datasets for HRV/PRV Analysis:")
    print("=" * 70)
    for name, info in datasets.items():
        print(f"\n{name}")
        print(f"  URL: {info['url']}")
        print(f"  Description: {info['description']}")
        print(f"  Use: {info['suitable_for']}")
