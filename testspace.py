import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import welch, spectrogram

# Function to generate a simulated ECG signal
def generate_ecg(duration, fs):
    t = np.arange(0, duration, 1/fs)
    ecg = 1.2 * np.sin(2 * np.pi * 1.2 * t) + 0.5 * np.random.randn(len(t))  # Simple synthetic ECG signal with noise
    return t, ecg

# Simulate 5 minutes of ECG data
fs = 1000  # Sampling frequency
duration = 5 * 60  # Duration in seconds
t, ecg = generate_ecg(duration, fs)

# Plot the simulated ECG signal
plt.figure(figsize=(12, 4))
plt.plot(t, ecg)
plt.title('Simulated ECG Signal')
plt.xlabel('Time (s)')
plt.ylabel('Amplitude')
plt.show()

# Create and plot a spectrogram of the ECG signal
f, t_spec, Sxx = spectrogram(ecg, fs)

plt.figure(figsize=(12, 6))
plt.pcolormesh(t_spec, f, 10 * np.log10(Sxx), shading='gouraud')
plt.colorbar(label='Power/Frequency (dB/Hz)')
plt.title('Spectrogram of Simulated ECG Signal')
plt.xlabel('Time (s)')
plt.ylabel('Frequency (Hz)')
plt.ylim([0, 50])  # Limiting the frequency range for better visualization
plt.show()
