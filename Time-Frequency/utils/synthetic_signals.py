"""
Synthetic signal generation utilities for time-frequency analysis tutorials.

This module provides functions to generate various synthetic signals
with known properties for educational demonstrations.
"""

import numpy as np
from typing import Tuple, Optional


def generate_sine(
    duration: float,
    sampling_rate: float,
    frequency: float,
    amplitude: float = 1.0,
    phase: float = 0.0
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generate a pure sinusoidal signal.
    
    Parameters
    ----------
    duration : float
        Signal duration in seconds
    sampling_rate : float
        Sampling rate in Hz
    frequency : float
        Frequency of sine wave in Hz
    amplitude : float, optional
        Amplitude of sine wave (default: 1.0)
    phase : float, optional
        Phase shift in radians (default: 0.0)
    
    Returns
    -------
    t : np.ndarray
        Time vector
    signal : np.ndarray
        Sine wave signal
    """
    t = np.arange(0, duration, 1/sampling_rate)
    signal = amplitude * np.sin(2 * np.pi * frequency * t + phase)
    return t, signal


def generate_composite_signal(
    duration: float,
    sampling_rate: float,
    components: list,
    noise_std: float = 0.0
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generate sum of multiple sinusoidal components.
    
    Parameters
    ----------
    duration : float
        Signal duration in seconds
    sampling_rate : float
        Sampling rate in Hz
    components : list of dict
        List of component specifications, each containing:
        - 'frequency': frequency in Hz
        - 'amplitude': amplitude (default: 1.0)
        - 'phase': phase shift in radians (default: 0.0)
    noise_std : float, optional
        Standard deviation of white noise to add (default: 0.0)
    
    Returns
    -------
    t : np.ndarray
        Time vector
    signal : np.ndarray
        Composite signal
    """
    t = np.arange(0, duration, 1/sampling_rate)
    signal = np.zeros_like(t)
    
    for comp in components:
        freq = comp['frequency']
        amp = comp.get('amplitude', 1.0)
        phase = comp.get('phase', 0.0)
        signal += amp * np.sin(2 * np.pi * freq * t + phase)
    
    if noise_std > 0:
        signal += np.random.normal(0, noise_std, len(signal))
    
    return t, signal


def generate_chirp(
    duration: float,
    sampling_rate: float,
    f_start: float,
    f_end: float,
    amplitude: float = 1.0
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generate a chirp signal (frequency sweep).
    
    Parameters
    ----------
    duration : float
        Signal duration in seconds
    sampling_rate : float
        Sampling rate in Hz
    f_start : float
        Starting frequency in Hz
    f_end : float
        Ending frequency in Hz
    amplitude : float, optional
        Amplitude (default: 1.0)
    
    Returns
    -------
    t : np.ndarray
        Time vector
    signal : np.ndarray
        Chirp signal
    """
    t = np.arange(0, duration, 1/sampling_rate)
    # Linear frequency sweep
    instantaneous_freq = np.linspace(f_start, f_end, len(t))
    phase = 2 * np.pi * np.cumsum(instantaneous_freq) / sampling_rate
    signal = amplitude * np.sin(phase)
    return t, signal


def generate_noise(
    duration: float,
    sampling_rate: float,
    noise_type: str = 'white',
    std: float = 1.0
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generate noise signal.
    
    Parameters
    ----------
    duration : float
        Signal duration in seconds
    sampling_rate : float
        Sampling rate in Hz
    noise_type : str, optional
        Type of noise: 'white', 'gaussian' (default: 'white')
    std : float, optional
        Standard deviation (default: 1.0)
    
    Returns
    -------
    t : np.ndarray
        Time vector
    noise : np.ndarray
        Noise signal
    """
    t = np.arange(0, duration, 1/sampling_rate)
    
    if noise_type in ['white', 'gaussian']:
        noise = np.random.normal(0, std, len(t))
    else:
        raise ValueError(f"Unknown noise type: {noise_type}")
    
    return t, noise


def generate_frequency_transition(
    duration: float,
    sampling_rate: float,
    f1: float,
    f2: float,
    transition_time: float,
    amplitude: float = 1.0
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generate signal with frequency transition.
    
    Parameters
    ----------
    duration : float
        Total signal duration in seconds
    sampling_rate : float
        Sampling rate in Hz
    f1 : float
        Initial frequency in Hz
    f2 : float
        Final frequency in Hz
    transition_time : float
        Time point where transition occurs (seconds from start)
    amplitude : float, optional
        Amplitude (default: 1.0)
    
    Returns
    -------
    t : np.ndarray
        Time vector
    signal : np.ndarray
        Signal with frequency transition
    """
    t = np.arange(0, duration, 1/sampling_rate)
    signal = np.zeros_like(t)
    
    # Before transition
    transition_idx = int(transition_time * sampling_rate)
    t_before = t[:transition_idx]
    signal[:transition_idx] = amplitude * np.sin(2 * np.pi * f1 * t_before)
    
    # After transition
    t_after = t[transition_idx:] - transition_time
    signal[transition_idx:] = amplitude * np.sin(2 * np.pi * f2 * t_after)
    
    return t, signal


def generate_transient_burst(
    duration: float,
    sampling_rate: float,
    burst_frequency: float,
    burst_start: float,
    burst_duration: float,
    amplitude: float = 1.0,
    background_noise_std: float = 0.1
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generate signal with transient frequency burst.
    
    Parameters
    ----------
    duration : float
        Total signal duration in seconds
    sampling_rate : float
        Sampling rate in Hz
    burst_frequency : float
        Frequency of the burst in Hz
    burst_start : float
        Start time of burst (seconds)
    burst_duration : float
        Duration of burst (seconds)
    amplitude : float, optional
        Burst amplitude (default: 1.0)
    background_noise_std : float, optional
        Background noise standard deviation (default: 0.1)
    
    Returns
    -------
    t : np.ndarray
        Time vector
    signal : np.ndarray
        Signal with transient burst
    """
    t = np.arange(0, duration, 1/sampling_rate)
    signal = np.random.normal(0, background_noise_std, len(t))
    
    # Add burst
    burst_start_idx = int(burst_start * sampling_rate)
    burst_end_idx = int((burst_start + burst_duration) * sampling_rate)
    t_burst = t[burst_start_idx:burst_end_idx]
    signal[burst_start_idx:burst_end_idx] += amplitude * np.sin(2 * np.pi * burst_frequency * t_burst)
    
    return t, signal


def generate_amplitude_modulation(
    duration: float,
    sampling_rate: float,
    carrier_frequency: float,
    modulation_frequency: float,
    modulation_depth: float = 0.5,
    carrier_amplitude: float = 1.0
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generate amplitude-modulated signal.
    
    Parameters
    ----------
    duration : float
        Signal duration in seconds
    sampling_rate : float
        Sampling rate in Hz
    carrier_frequency : float
        Carrier frequency in Hz
    modulation_frequency : float
        Modulation (envelope) frequency in Hz
    modulation_depth : float, optional
        Modulation depth (0-1, default: 0.5)
    carrier_amplitude : float, optional
        Carrier amplitude (default: 1.0)
    
    Returns
    -------
    t : np.ndarray
        Time vector
    signal : np.ndarray
        Amplitude-modulated signal
    """
    t = np.arange(0, duration, 1/sampling_rate)
    # Envelope
    envelope = (1 + modulation_depth * np.sin(2 * np.pi * modulation_frequency * t))
    # Modulated signal
    signal = carrier_amplitude * envelope * np.sin(2 * np.pi * carrier_frequency * t)
    return t, signal


def generate_synthetic_tachogram(
    duration: float,
    mean_hr: float = 70,
    respiratory_frequency: float = 0.25,
    respiratory_amplitude: float = 5,
    noise_std: float = 2,
    seed: Optional[int] = None
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generate synthetic RR interval time series (tachogram).
    
    Simulates heart rate variability with respiratory modulation
    and physiological noise.
    
    Parameters
    ----------
    duration : float
        Duration of tachogram in seconds
    mean_hr : float, optional
        Mean heart rate in beats per minute (default: 70)
    respiratory_frequency : float, optional
        Respiratory frequency in Hz (default: 0.25, ~15 breaths/min)
    respiratory_amplitude : float, optional
        Respiratory modulation amplitude as % of mean (default: 5)
    noise_std : float, optional
        Standard deviation of random noise as % of mean (default: 2)
    seed : int, optional
        Random seed for reproducibility
    
    Returns
    -------
    t : np.ndarray
        Time vector (seconds)
    intervals : np.ndarray
        RR intervals in milliseconds
    """
    if seed is not None:
        np.random.seed(seed)
    
    # Mean RR interval in ms
    mean_rr = 60000 / mean_hr
    
    # Approximate number of beats
    n_beats = int(duration * mean_hr / 60)
    
    # Create beat times with approximate uniform spacing
    beat_times = np.cumsum(mean_rr / 1000 + np.random.normal(0, noise_std/100 * mean_rr/1000, n_beats))
    beat_times = beat_times[beat_times < duration]
    
    # Calculate RR intervals
    intervals = np.diff(beat_times) * 1000  # Convert to ms
    
    # Add respiratory modulation
    respiratory_component = respiratory_amplitude / 100 * mean_rr * np.sin(2 * np.pi * respiratory_frequency * beat_times[:-1])
    intervals += respiratory_component
    
    # Ensure physiologically plausible intervals (300-2000 ms)
    intervals = np.clip(intervals, 300, 2000)
    
    return beat_times[:-1], intervals
