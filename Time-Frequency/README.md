# Time-Frequency Analysis Tutorial Series

## Overview

This course teaches time-frequency analysis from foundational signal processing concepts to heart rate variability (HRV) and pulse rate variability (PRV) applications. Designed for students with basic Python skills and minimal mathematical background.

**Target Learner Background:**
- Basic Python (NumPy, basic plotting)
- Basic signal processing knowledge (sampling, basic DSP concepts)
- Minimal math background (basic calculus sufficient)

---

## Course Structure: 8 Jupyter Notebooks

### Foundation: Signals & Frequency Domain (Notebooks 1-5)

| Notebook | Duration | Focus | Key Concept |
|----------|----------|-------|------------|
| **01_signals_in_time.ipynb** | 1-1.5h | Foundation | Time-domain representation |
| **02_frequency_domain.ipynb** | 1.5-2h | Core concept | Fourier analysis intuition |
| **03_welch_method.ipynb** | 1.5-2h | Robust estimation | Spectral leakage & windowing |
| **04_stft_spectrograms.ipynb** | 2-2.5h | Non-stationary signals | Time-frequency resolution |
| **05_wavelet_analysis.ipynb** | 2-2.5h | Advanced method | Adaptive decomposition |

### Applications: HRV/PRV Analysis (Notebooks 6-8)

| Notebook | Duration | Focus | Key Concept |
|----------|----------|-------|------------|
| **06_intro_to_hrv_prv.ipynb** | 2-3h | Domain transition | Physiology & preprocessing |
| **07_frequency_domain_hrv.ipynb** | 2.5-3h | Clinical application | Standard metrics & methods |
| **08_timefreq_hrv_advanced.ipynb** | 2.5-3h | Dynamic responses | Real-world analysis |

---

## Learning Path

**Option 1: Complete Course** (16-18 hours)
- All 8 notebooks in sequence
- Best for comprehensive understanding and future HRV/PRV research

**Option 2: Signal Processing Only** (7-8 hours)
- Notebooks 1-5
- Best for understanding time-frequency methods generally

**Option 3: HRV/PRV Focus** (6-8 hours, requires some DSP background)
- Quick review of Notebooks 1-3 (2-3 hours)
- Then Notebooks 6-8
- Best for applied HRV/PRV analysis without deep DSP theory

---

## Pedagogical Approach

1. **Incremental Complexity:** Simple synthetic signals → realistic synthetic → real physiological data
2. **Conceptual First:** Intuition and visualization before mathematical details
3. **Consistent Comparison:** Each method applied to same signals across notebooks
4. **Evidence-Based:** All parameters and recommendations cite peer-reviewed sources
5. **Heavily Visual:** Every concept illustrated with clear, labeled plots
6. **Decision Support:** Explicit guidance on when/why to use each method

---

## Data & Datasets

### Notebooks 1-5: Synthetic Signals
- Generated within notebooks with complete control
- Demonstrates all concepts clearly
- Ready-to-run without external data

### Notebooks 6-8: Real Interval Data

**Primary Data Source (Optional):**
- User's own pre-extracted RR/PP interval data
- Expected format: CSV file with beat times and intervals
- See `DATASETS.md` for format details

**Public Dataset Backups:**
- MIT-BIH Arrhythmia Database (PhysioNet)
- BIDMC CHF Database
- GalaxyPPG Dataset
- Pulse Transit Time PPG Dataset

See `DATASETS.md` for detailed information and access instructions.

---

## Setup & Requirements

### Installation

```bash
# Python 3.8+ recommended
pip install numpy scipy matplotlib jupyter

# Optional: for advanced visualization
pip install seaborn
```

### Quick Start

```bash
# Navigate to course directory
cd Time-Frequency

# Launch Jupyter
jupyter notebook

# Start with Notebook 1
# Open: notebooks/01_signals_in_time.ipynb
```

---

## Code Organization

```
Time-Frequency/
├── README.md                    # This file
├── REFERENCES.md                # Full citations with PMIDs
├── DATASETS.md                  # Data format & access instructions
│
├── utils/                       # Reusable utility modules
│   ├── synthetic_signals.py     # Signal generation
│   ├── preprocessing.py         # HRV/PRV preprocessing
│   ├── plotting.py              # Consistent visualization
│   └── data_loader.py           # Data loading utilities
│
├── notebooks/                   # Jupyter notebooks
│   ├── 01_signals_in_time.ipynb
│   ├── 02_frequency_domain.ipynb
│   ├── 03_welch_method.ipynb
│   ├── 04_stft_spectrograms.ipynb
│   ├── 05_wavelet_analysis.ipynb
│   ├── 06_intro_to_hrv_prv.ipynb
│   ├── 07_frequency_domain_hrv.ipynb
│   └── 08_timefreq_hrv_advanced.ipynb
│
└── data/                        # Data directory (for user's interval files)
    └── example_intervals.csv    # Example data format
```

---

## Evidence-Based References

### Tier 1 - Essential Guideline
- **Task Force (1996)** - PMID: 8737210 - International standard for HRV measurement

### Tier 2 - Methodological Foundations
- **Mainardi et al. (2002)** - PMID: 12650290 - Time-frequency methods review
- **Peters et al. (2011)** - PMID: 21849721 - Wavelet methods for HRV

### Tier 3 - Preprocessing & Modern Applications
- **Clifford & Tarassenko (2005)** - PMID: 15825865 - Spectral analysis pitfalls
- **Mejía-Mejía & Kyriacou (2022)** - PMID: 36569750 - PRV parameters

See `REFERENCES.md` for complete citations.

---

## Features & Highlights

### Concept Coverage
✓ Digital signal representation and sampling  
✓ Time-domain vs frequency-domain analysis  
✓ FFT and spectral leakage  
✓ Welch's method for noise reduction  
✓ STFT and spectrograms  
✓ Wavelet analysis and time-frequency resolution trade-offs  
✓ HRV/PRV physiology and standardization  
✓ Frequency-domain HRV metrics  
✓ Time-frequency analysis of dynamic responses  

### Methods Demonstrated
✓ Fast Fourier Transform (FFT)  
✓ Welch's Power Spectral Density  
✓ Short-Time Fourier Transform (STFT)  
✓ Continuous Wavelet Transform (CWT)  
✓ Parametric spectral estimation  
✓ Preprocessing pipeline (artifact removal, detrending, resampling)  

### Hands-On Experience
✓ 100+ interactive code cells  
✓ 50+ publication-quality figures  
✓ Parameter sensitivity analysis  
✓ Method comparison demonstrations  
✓ Real data analysis examples (Notebooks 6-8)  

---

## Notebook Descriptions

### Notebook 1: Signals in Time Domain
**Time:** 1-1.5 hours | **Focus:** Foundation

Learn how signals are represented digitally and why frequency domain analysis is necessary.

**Topics:**
- Digital signal representation (sampling theorem)
- Time-domain visualization and statistics
- Stationary vs non-stationary signals
- Limitations of time-domain analysis

**Demonstrations:**
- Generate sine waves with different frequencies
- Create composite signals (multiple frequency components)
- Show why time-domain analysis fails for multi-component signals
- Interactive frequency and amplitude effects

---

### Notebook 2: Frequency Domain Analysis
**Time:** 1.5-2 hours | **Focus:** Core concept

Understand Fourier analysis: the mathematical foundation for frequency domain methods.

**Topics:**
- Fourier series and Fourier transform intuition
- Power Spectral Density (PSD)
- FFT algorithm and its properties
- Frequency resolution and Nyquist frequency
- Aliasing effects

**Demonstrations:**
- Visual proof: reconstruct signals from frequency components
- Apply FFT to signals from Notebook 1
- Show effect of signal length on frequency resolution
- Demonstrate aliasing with under-sampled signals

---

### Notebook 3: Practical FFT with Welch's Method
**Time:** 1.5-2 hours | **Focus:** Robust estimation

Master practical spectral analysis for noisy real-world signals.

**Topics:**
- Spectral leakage (the FFT problem)
- Window functions and their effects
- Welch's method: overlapping segment averaging
- Parameter selection and trade-offs
- Band power calculation

**Demonstrations:**
- Compare raw FFT vs Welch's method on noisy signals
- Effect of window length (frequency resolution vs smoothness)
- Impact of overlap percentage (0%, 50%, 75%)
- Window function comparison (Hann, Hamming, etc.)
- Practical band power extraction

---

### Notebook 4: Time-Frequency Analysis - STFT
**Time:** 2-2.5 hours | **Focus:** Non-stationary signals

Learn to analyze signals with time-varying properties using spectrograms.

**Topics:**
- Short-Time Fourier Transform (STFT) concept
- Spectrogram interpretation
- Time-frequency resolution trade-off
- Window selection for STFT
- When to use STFT vs Welch's method

**Demonstrations:**
- Implement STFT from scratch (sliding-window FFT)
- Create spectrograms of non-stationary signals
- Show resolution trade-offs with different window sizes
- Analyze frequency transitions and transient bursts
- Compare STFT to Welch's method

---

### Notebook 5: Wavelet Analysis
**Time:** 2-2.5 hours | **Focus:** Advanced method

Master adaptive time-frequency analysis using wavelets.

**Topics:**
- Wavelet transform concept
- Continuous Wavelet Transform (CWT)
- Wavelet families and selection
- Scalogram interpretation
- CWT vs STFT comparison
- Cone of influence and edge effects

**Demonstrations:**
- Visualize wavelet shapes (Morlet, Mexican hat, Daubechies)
- Apply CWT to same signals as STFT for comparison
- Create wavelet scalograms
- Show adaptive resolution advantage
- Demonstrate computational costs
- Analyze complex transitions and artifacts

---

### Notebook 6: Introduction to HRV/PRV
**Time:** 2-3 hours | **Focus:** Domain transition

Transition from general signal processing to cardiac variability analysis.

**Topics:**
- Cardiovascular physiology (autonomic nervous system)
- HRV vs PRV (ECG vs PPG)
- Standard frequency bands (Task Force 1996)
- Tachogram: RR interval time series
- Artifact types in cardiac signals
- Preprocessing pipeline

**Standard Bands:**
- VLF (0.003-0.04 Hz): Thermoregulation, hormonal
- LF (0.04-0.15 Hz): Baroreceptor, sympathetic/parasympathetic
- HF (0.15-0.4 Hz): Respiratory, parasympathetic

**Demonstrations:**
- Load pre-extracted RR/PP interval data
- Visualize tachogram
- Artifact detection (physiologically implausible intervals)
- Detrending and preprocessing
- Validate preprocessing effectiveness
- Compare raw vs preprocessed spectra

---

### Notebook 7: Frequency-Domain HRV/PRV Analysis
**Time:** 2.5-3 hours | **Focus:** Clinical application

Apply standard HRV metrics and methods to real data.

**Topics:**
- FFT application to tachograms
- Welch's method for HRV (superior to raw FFT)
- Band power calculation (VLF, LF, HF, Total)
- Standard metrics (LF/HF ratio, normalized units)
- Short-term vs ultra-short-term analysis
- Parametric spectral methods
- Method comparison and validation

**Demonstrations:**
- Extract HRV frequency bands from real data
- Calculate standard metrics
- Parameter sensitivity analysis
- Compare FFT vs Welch vs parametric methods
- Analyze short-term (5 min) vs ultra-short-term (1-2 min)
- Create publication-quality reporting plots
- Statistical comparisons across preprocessing

---

### Notebook 8: Time-Frequency HRV/PRV Analysis
**Time:** 2.5-3 hours | **Focus:** Dynamic responses

Analyze time-varying autonomic responses using time-frequency methods.

**Topics:**
- When to use time-frequency analysis for HRV/PRV
- STFT and wavelet analysis of tachograms
- Tracking LF/HF power changes over time
- Respiratory frequency changes
- Clinical applications

**Application Scenarios:**
- Exercise testing (HR increase)
- Sleep staging (power distribution changes)
- Postural changes (tilt-table test)
- Stress/relaxation transitions
- Pharmacological interventions

**Demonstrations:**
- STFT analysis of rest → stress transition
- Wavelet scalogram of same transition
- Track LF/HF changes over time
- Respiratory frequency detection
- Publication-quality time-frequency plots
- Case study analysis if data available
- Decision tree: method selection guidance

---

## Common Pitfalls & Best Practices

### Pitfalls (Clifford & Tarassenko 2005)
- Assume FFT without validating signal length
- Forget about Nyquist frequency when interpreting spectra
- Use inappropriate window functions
- Interpolate missing beats instead of using Lomb-Scargle periodogram
- Over-interpret results without validation

### Best Practices
- Always check data quality before analysis
- Validate preprocessing on known signals
- Compare multiple methods on real data
- Document all preprocessing parameters
- Ensure frequency resolution adequate for research question
- Report uncertainty in spectral estimates

---

## Further Resources

### Comprehensive Reviews
- Task Force (1996) - PMID: 8737210 - Essential reading
- Mainardi et al. (2002) - PMID: 12650290 - Methods review
- Sammito & Böckelmann (2015) - PMID: 25298003 - Standard values

### Implementation References
- Clifford & Tarassenko (2005) - PMID: 15825865 - Practical pitfalls
- Mejía-Mejía et al. (2022) - PMID: 36569750 - PRV parameters
- Peters et al. (2011) - PMID: 21849721 - Wavelet methods

### Software & Tools
- PhysioNet: Free physiological datasets and tools
- scipy.signal: FFT, STFT, CWT implementations
- NeuroKit2: Advanced HRV analysis library
- WFDBtools: Beat annotation and processing

---

## Citation

If you use this tutorial in your research, please cite:

```bibtex
@course{TimeFrequencyTutorial2024,
  title={Time-Frequency Analysis Tutorial Series: 
         From Foundational Concepts to HRV/PRV Applications},
  author={Based on evidence-based references:
          Task Force 1996, Mainardi et al. 2002, Peters et al. 2011,
          Clifford & Tarassenko 2005, Mejía-Mejía 2022},
  year={2024}
}
```

---

## Support & Feedback

### Questions?
- Review `REFERENCES.md` for detailed citations
- Check `DATASETS.md` for data format questions
- Revisit previous notebook if concept not clear

### Reporting Issues
- Verify Python and package versions
- Test with fresh Jupyter kernel
- Check that utils module is importable

---

## License

MIT License. See [LICENSE](../LICENSE) for details.

## Attribution

This tutorial series is based on peer-reviewed scientific literature. Key references:
- Task Force of the European Society of Cardiology and North American Society of Pacing and Electrophysiology (1996). Heart rate variability: standards of measurement, physiological interpretation, and clinical use. *European Heart Journal*, 17(3), 354–381.
- All notebooks cite their sources in REFERENCES.md.

---

**Version:** 1.0  
**Last Updated:** 2024  
**Status:** Complete 8-notebook course with supporting utilities
