# Datasets: HRV/PRV Interval Data

This document describes data formats for Notebooks 6-8 and provides access information for public datasets.

---

## Overview

**Notebooks 1-5** use synthetically generated signals (complete control, no data files needed).

**Notebooks 6-8** require beat-to-beat interval data:
- RR intervals from ECG (for HRV)
- PP intervals from PPG (for PRV)

---

## Expected Data Format

### Input: RR/PP Interval Files

**Primary Format: CSV**

```csv
beat_time_sec,interval_ms
0.000,800
0.800,810
1.610,795
2.405,805
3.210,800
...
```

**Column 1: beat_time_sec**
- Time of beat detection in seconds
- Floating point, starts at ~0
- Monotonically increasing

**Column 2: interval_ms**
- RR interval (for ECG) or PP interval (for PPG) in milliseconds
- Values typically 300-2000 ms for humans
- interval[i] = time between beat i and beat i+1

### Alternative Format: NumPy (.npy)

```python
# Shape: (n_beats, 2)
# Column 0: beat_time_sec
# Column 1: interval_ms
import numpy as np
data = np.load('intervals.npy')  # Shape: (n_beats, 2)
beat_times = data[:, 0]
intervals = data[:, 1]
```

### Alternative Format: Plain Text

Space or tab-separated values with same structure as CSV (no header).

---

## Creating Your Own Data File

### From ECG Data

**If you have ECG recordings:**

1. Use peak detection to find R-peaks
2. Calculate time differences between peaks
3. Save to CSV format:

```python
# Example using NeuroKit2 (optional but recommended)
import neurokit2 as nk
import numpy as np

# Load your ECG signal
ecg_signal = ...  # Your ECG data
sampling_rate = ...  # ECG sampling rate

# Find R-peaks
ecg_processed = nk.ecg_process(ecg_signal, sampling_rate=sampling_rate)[0]
rpeaks = nk.ecg_findpeaks(ecg_processed)['ECG_R_Peaks']

# Convert to RR intervals
beat_times = rpeaks / sampling_rate  # Convert samples to seconds
intervals = np.diff(beat_times) * 1000  # Convert to milliseconds

# Save
data = np.column_stack([beat_times[:-1], intervals])  # Align properly
np.savetxt('my_hrv.csv', data, delimiter=',', header='beat_time_sec,interval_ms')
```

### From PPG Data

**If you have PPG recordings:**

```python
import neurokit2 as nk
import numpy as np

# Load your PPG signal
ppg_signal = ...  # Your PPG data
sampling_rate = ...  # PPG sampling rate

# Find peaks
ppg_info = nk.ppg_process(ppg_signal, sampling_rate=sampling_rate)
peaks = ppg_info[1]['PPG_Peaks']

# Convert to PP intervals
beat_times = peaks / sampling_rate
intervals = np.diff(beat_times) * 1000

# Save
data = np.column_stack([beat_times[:-1], intervals])
np.savetxt('my_prv.csv', data, delimiter=',', header='beat_time_sec,interval_ms')
```

### Synthetic Test Data

```python
from utils import create_synthetic_dataset

# Create example dataset
filepath, info = create_synthetic_dataset(
    output_dir='./data',
    dataset_name='example_rest',
    duration=300,  # 5 minutes
    mean_hr=70     # bpm
)
print(info)
```

---

## Data Quality Checks

### Expected Properties

```python
from utils import validate_intervals

beat_times, intervals = load_interval_data('my_data.csv')
stats = validate_intervals(intervals)

# Expected ranges:
# - mean_hr: 40-100 bpm (at rest)
# - mean_interval_ms: 600-1500 ms
# - std_interval_ms: 20-100 ms
# - rmssd_ms: 10-100 ms
# - pnn50_percent: 0-50% (highly variable)

print(f"Heart rate: {stats['mean_hr_bpm']:.1f} bpm")
print(f"RMSSD: {stats['rmssd_ms']:.1f} ms")
```

### Artifact Detection

```python
from utils import detect_artifacts

artifact_mask, artifact_indices = detect_artifacts(intervals)
print(f"Found {np.sum(artifact_mask)} artifacts ({100*np.sum(artifact_mask)/len(intervals):.1f}%)")
```

---

## Public Datasets: Full Access Guide

### 1. MIT-BIH Arrhythmia Database (PhysioNet)

**URL:** https://www.physionet.org/content/mitdb/1.0.0/

**Description:**
- 48 half-hour ECG recordings from 47 subjects
- Sampled at 360 Hz
- Beat annotations included (R-peak times)
- Well-known benchmark for HRV research
- Easy to extract RR intervals from annotations

**Access:**
```bash
# Download using wget or curl
wget https://physionet.org/files/mitdb/1.0.0/100.dat
wget https://physionet.org/files/mitdb/1.0.0/100.atr

# Use WFDB tools to extract beats
# Install: pip install wfdb
```

**Extract RR Intervals:**
```python
import wfdb

# Read annotation file
record = wfdb.rdann('100', 'atr', sampto=20000)
rpeaks = record.sample

# Calculate intervals
beat_times = rpeaks / 360  # 360 Hz sampling rate
intervals = np.diff(beat_times) * 1000

print(f"Loaded {len(intervals)} RR intervals")
```

**Suitable For:**
- Notebooks 6-8
- Demonstrates HRV in healthy subjects
- Good baseline for comparison

---

### 2. BIDMC Congestive Heart Failure Database

**URL:** https://archive.physionet.org/physiobank/database/

**Description:**
- Long-term ECG (~20 hours each) from 15 CHF subjects
- High sampling rate (250 Hz)
- Beat annotations included
- Shows pathological HRV patterns (useful for contrast)

**Access:**
```bash
# Similar to MIT-BIH
# Provides examples of abnormal HRV
```

**Suitable For:**
- Advanced HRV analysis
- Understanding pathological changes
- Research applications

---

### 3. GalaxyPPG Dataset (Nature Scientific Data 2025)

**URL:** https://www.nature.com/articles/s41597-025-05152-z

**Description:**
- Wrist-worn PPG from Samsung Galaxy Watch 5
- Simultaneous chest ECG from Polar H10 (reference)
- 24 participants, various activities
- High-quality synchronized signals
- **Directly relevant for PRV validation against HRV**

**Access:**
- Check Nature Scientific Data repository
- May require account creation
- Open access data

**Extract PRV:**
```python
# PPG data from Galaxy Watch
ppg_signal = ...  # Your loaded PPG
sampling_rate = 30  # Hz (typical for smartwatch)

# Find peaks (use appropriate peak finder for PPG)
from utils import generate_synthetic_tachogram  # Template only
# Use dedicated PPG processing...
```

**Suitable For:**
- Notebook 6: PRV preprocessing and validation
- Notebooks 7-8: PRV analysis with ECG reference
- **Best for: Comparing PRV to simultaneous HRV**

---

### 4. Pulse Transit Time PPG Dataset (PhysioNet)

**URL:** https://physionet.org/content/pulse-transit-time-ppg/1.1.0/

**Description:**
- Multi-sensor PPG data from 22 subjects
- 3 physical activity conditions
- High quality, well-documented
- Designed specifically for PPG research

**Access:**
```bash
# PhysioNet dataset
# Download from physionet.org
```

**Suitable For:**
- Notebooks 6-8 (PRV analysis)
- Understanding PPG quality issues
- Multi-condition analysis

---

## Choosing a Dataset

### For Learning (Notebooks 6-7)
**Recommended:** MIT-BIH Arrhythmia Database
- Easy to use (beat annotations provided)
- Good quality HRV baseline
- Large sample size (48 recordings)
- Well-documented

**Steps:**
1. Download 1-2 recordings (e.g., records 100, 101)
2. Extract RR intervals using WFDB tools
3. Save to CSV
4. Work through Notebooks 6-7

### For PRV Validation (Notebook 6-8)
**Recommended:** GalaxyPPG Dataset
- Synchronous ECG and PPG available
- Can compare PRV to "ground truth" HRV
- Semi-naturalistic conditions
- Demonstrates real-world PPG challenges

### For Advanced Research
**Option 1:** BIDMC CHF Database
- Shows pathological patterns
- Useful for understanding disease effects

**Option 2:** Pulse Transit Time PPG
- Multiple conditions
- High-quality PPG data

---

## Using Data in Notebooks

### Notebook 6: Loading Data

```python
from utils import load_interval_data, validate_intervals

# Load your data
beat_times, intervals = load_interval_data('data/my_intervals.csv')

# Validate
stats = validate_intervals(intervals)
print(f"Data loaded: {len(intervals)} beats, {beat_times[-1]:.1f}s duration")
print(f"Mean HR: {stats['mean_hr_bpm']:.1f} bpm")
```

### Notebook 7: Preprocessing

```python
from utils import preprocess_pipeline

# Apply full preprocessing
t_processed, intervals_processed = preprocess_pipeline(
    beat_times, intervals,
    verbose=True
)

print(f"Processed: {len(intervals_processed)} samples at 4 Hz")
```

### Notebook 8: Analysis

```python
from scipy.signal import welch
from utils import plot_hrv_bands

# Frequency domain analysis
frequencies, power = welch(
    intervals_processed,
    fs=4.0,  # 4 Hz resampling
    nperseg=256
)

plot_hrv_bands(frequencies, power)
```

---

## Data Loading Examples

### Example 1: Load MIT-BIH Record

```python
import wfdb
import numpy as np
from utils import save_interval_data

# Load ECG and annotations
record = wfdb.rdrecord('100')
annotations = wfdb.rdann('100', 'atr')

# Extract R-peaks
rpeaks = annotations.sample[annotations.symbol == 'N']  # Normal beats
beat_times = rpeaks / record.fs

# Calculate intervals
intervals = np.diff(beat_times) * 1000

# Save for notebooks
save_interval_data(beat_times[:-1], intervals, 'data/mit_bih_100.csv')

print(f"Saved {len(intervals)} intervals")
```

### Example 2: Load Your Own CSV

```python
from utils import load_interval_data, preprocess_pipeline

# Load
beat_times, intervals = load_interval_data('data/my_recording.csv')

# Preprocess
t_clean, intervals_clean = preprocess_pipeline(
    beat_times, intervals,
    resample_rate=4.0
)

# Use in analysis
from scipy.signal import welch
frequencies, power = welch(intervals_clean, fs=4.0, nperseg=256)
```

### Example 3: Create Synthetic Data for Practice

```python
from utils import create_synthetic_dataset

# No need to download anything!
filepath, info = create_synthetic_dataset(
    output_dir='data',
    dataset_name='practice_data'
)
print(info)

# Use just like real data
from utils import load_interval_data
beat_times, intervals = load_interval_data(filepath)
```

---

## File Organization

```
Time-Frequency/
└── data/
    ├── mit_bih_100.csv          # MIT-BIH Record 100 (if downloaded)
    ├── example_rest.csv          # Synthetic rest condition
    ├── example_stress.csv         # Synthetic stress condition
    └── my_ecg_recording.csv       # Your own data
```

---

## Troubleshooting

### "File not found" Error
```python
# Check what files you have
import os
os.listdir('data/')

# Make sure file path is correct
# Use absolute paths if relative paths confusing
from pathlib import Path
data_path = Path('/absolute/path/to/your/data.csv')
```

### "Unexpected shape" Error
```python
# Check your data format
import numpy as np
data = np.loadtxt('your_file.csv', delimiter=',', skiprows=1)
print(data.shape)  # Should be (n_beats, 2)
print(data[:3])   # Show first 3 rows
```

### "Invalid intervals" after loading
```python
from utils import validate_intervals, detect_artifacts

stats = validate_intervals(intervals)
print(stats)  # Check if values are reasonable

artifact_mask, artifacts = detect_artifacts(intervals)
print(f"Found {np.sum(artifact_mask)} artifacts")
```

---

## Data Privacy & Licensing

### Public Datasets
- MIT-BIH: Published openly, appropriate for educational/research use
- PhysioNet: All content available under Open Data Commons Attribution License
- GalaxyPPG: Nature Scientific Data (open access)

### Your Own Data
- Keep personal identifiable information secure
- Obtain appropriate IRB approval for human subject data
- Consider HIPAA compliance if medical data

---

## References for Data

- **PhysioNet:** Goldberger, A. L., et al. (2000). "PhysioBank, PhysioToolkit, and PhysioNet: Components of a new research resource for complex physiologic signals." *Circulation* 101(23):e215-e220. PMID: 10851218

- **MIT-BIH Database:** Mark, R. G., & Moody, G. B. (1996). "A Database for Evaluation of Algorithms for Measurement of QT and Other Waveform Intervals in the ECG." *Computers in Cardiology* 23:673-676.

---

**Last Updated:** 2024  
**Datasets Tested:** MIT-BIH Arrhythmia Database, synthetic data  
**Data Format Version:** 1.0
