# References: Time-Frequency Analysis & HRV/PRV

All evidence-based parameters, metrics, and methodology recommendations in this tutorial series are grounded in peer-reviewed scientific literature. This document provides complete citations organized by tier and topic.

---

## Tier 1: Essential Standards (Authoritative Guidelines)

### Task Force 1996 - THE International Standard
**Full Citation:**
> Task Force of the European Society of Cardiology and North American Society of Pacing and Electrophysiology. (1996). "Heart rate variability: standards of measurement, physiological interpretation and clinical use." *European Heart Journal*, 17(3), 354-381.

**PMID:** 8737210  
**DOI:** 10.1093/oxfordjournals.eurheartj.a014868

**Key Content:**
- Defines all standard frequency bands:
  - VLF: 0.003-0.04 Hz (very low frequency)
  - LF: 0.04-0.15 Hz (low frequency)
  - HF: 0.15-0.4 Hz (high frequency)
  - Total power includes all bands
- Standard time-domain HRV metrics (SDNN, RMSSD, NN50, pNN50)
- Minimal recording duration recommendations (5 minutes for short-term)
- Explains physiological meaning of each frequency band
- **Used in:** All notebooks, especially 6-8 for metric definitions

**Impact:** This is THE international reference. All HRV software and research follows these standards.

---

## Tier 2: Methodological Foundations

### Mainardi et al. 2002 - Time-Frequency Methods Comprehensive Review
**Full Citation:**
> Mainardi, L. T., Mazzoni, G., & Cerutti, S. (2002). "Time-frequency and time-varying analysis for assessing the dynamic responses of cardiovascular control." *Critical Reviews in Biomedical Engineering*, 30(3-5), 175-217.

**PMID:** 12650290

**Key Content:**
- Comprehensive review of STFT, wavelets, and AR methods
- Explains when each method is appropriate
- Time-frequency resolution trade-offs in detail
- Applications to HRV under different physiological conditions:
  - Exercise testing
  - Sleep staging
  - Postural changes (tilt-table)
  - Stress/relaxation transitions
  - Pharmacological interventions
- **Used in:** Notebooks 4-5 (STFT, wavelets) and 8 (dynamic applications)

**Key Insight:** This is the definitive reference for comparing all time-frequency methods in HRV context.

---

### Peters et al. 2011 - Wavelet Methods for HRV with Artifacts
**Full Citation:**
> Peters, A., Döring, A., & Breitner, S. (2011). "A continuous wavelet transform-based method for time-frequency analysis of artefact-corrected heart rate variability data." *Physiological Measurement*, 32(6), 645.

**PMID:** 21849721  
**DOI:** 10.1088/0967-3334/32/6/002

**Key Content:**
- CWT applied to HRV with artifact handling
- Advantage of wavelets for physiological signals
- Comparison with STFT for HRV
- Cone of influence and edge effects management
- Real physiological response examples
- **Used in:** Notebooks 5 (wavelet theory) and 8 (HRV applications)

**Key Insight:** Wavelets are superior for HRV with transient artifacts and physiological transitions.

---

## Tier 3: Preprocessing & Modern Applications

### Clifford & Tarassenko 2005 - Critical Preprocessing Pitfalls
**Full Citation:**
> Clifford, G. D., & Tarassenko, L. (2005). "Quantifying errors in spectral estimates of HRV due to beat replacement and resampling." *IEEE Transactions on Biomedical Engineering*, 52(4), 630-638.

**PMID:** 15825865  
**DOI:** 10.1109/TBME.2005.844034

**Key Content:**
- **CRITICAL:** Demonstrates that linear interpolation for beat replacement causes spectral overestimation
- Resampling effects on spectral analysis
- Comparison of different interpolation methods
- Lomb-Scargle periodogram as alternative for irregular sampling
- Quantifies error magnitudes in spectral bands
- **Used in:** Notebook 6 (preprocessing) and throughout for artifact handling guidelines

**Key Pitfall Identified:** Many HRV analyses make spectral interpretation errors due to inappropriate beat handling.

---

### Mejía-Mejía & Kyriacou 2022 - PRV Parameters Optimization
**Full Citation:**
> Mejía-Mejía, E., & Kyriacou, P. A. (2022). "Spectral analysis for pulse rate variability assessment from simulated photoplethysmographic signals." *Frontiers in Physiology*, 13, 1072367.

**PMID:** 36569750  
**DOI:** 10.3389/fphys.2022.1072367

**Key Content:**
- **PRV-specific** optimal parameters (not necessarily same as HRV)
- FFT with cubic spline interpolation at 4 Hz is optimal
- 0.0078 Hz frequency resolution recommended
- Comparison with other interpolation methods
- Effect of signal length on spectral accuracy
- Validation against ECG-based HRV
- **Used in:** Notebook 6 (preprocessing) and 7 (PRV metrics)

**Key Insight:** PRV from PPG requires specific processing parameters different from ECG-based HRV.

---

## Tier 4: Supplementary & Application-Specific

### Kim et al. 2009 - Missing RR-Interval Effects
**Full Citation:**
> Kim, K. K., Baek, H. J., Lim, Y. G., & Park, K. S. (2009). "The effect of missing RR-interval data on heart rate variability analysis in the frequency domain." *Physiology & Measurement*, 30(10), 1039.

**PMID:** 19713596  
**DOI:** 10.1088/0967-3334/30/10/007

**Key Content:**
- Quantifies effects of missing beats on spectral analysis
- Shows acceptable limits for artifact removal percentage
- Guidelines for quality control in HRV preprocessing
- **Used in:** Notebook 6 for artifact detection thresholds

---

### Sammito & Böckelmann 2015 - Comprehensive Review with Standard Values
**Full Citation:**
> Sammito, S., & Böckelmann, I. (2015). "Parameters for the assessment of heart rate variability: a short update." *Current Cardiology Reviews*, 11(4), 289-298.

**PMID:** 25298003  
**DOI:** 10.2174/1573403X11666150630173612

**Key Content:**
- Updated standard values for healthy populations
- Age and gender effects on HRV metrics
- Practical guidance for HRV measurement
- Interpretation of frequency bands
- **Used in:** Notebook 7 for validating results against healthy ranges

---

## Topic-Specific Reference Maps

### For Notebook 1: Signals in Time Domain
- Task Force 1996 (sampling requirements)
- General signal processing principles (Oppenheim & Schafer)

### For Notebook 2: Frequency Domain
- Fourier analysis fundamentals
- Task Force 1996 (Nyquist frequency for HRV)

### For Notebook 3: Welch's Method
- Task Force 1996 (recommends Welch for HRV)
- Mainardi et al. 2002 (Welch's method in HRV context)

### For Notebook 4: STFT
- Mainardi et al. 2002 (STFT for time-varying HRV)
- Clifford & Tarassenko 2005 (window function effects)

### For Notebook 5: Wavelet Analysis
- Peters et al. 2011 (CWT for HRV)
- Mainardi et al. 2002 (wavelet methods comparison)

### For Notebook 6: HRV/PRV Introduction
- Task Force 1996 (fundamental definitions and bands)
- Clifford & Tarassenko 2005 (artifact handling)
- Mejía-Mejía & Kyriacou 2022 (PRV preprocessing)
- Kim et al. 2009 (missing data effects)

### For Notebook 7: Frequency-Domain HRV
- Task Force 1996 (metrics definitions)
- Mainardi et al. 2002 (methods comparison)
- Clifford & Tarassenko 2005 (spectral analysis pitfalls)
- Mejía-Mejía & Kyriacou 2022 (PRV parameters)

### For Notebook 8: Time-Frequency HRV
- Mainardi et al. 2002 (application scenarios)
- Peters et al. 2011 (wavelet HRV analysis)
- Practical examples from sleep, exercise, stress research

---

## Key Parameters from References

### Frequency Bands (Task Force 1996)
| Band | Range | Physiology |
|------|-------|-----------|
| VLF | 0.003-0.04 Hz | Thermoregulation, hormonal, vasomotor |
| LF | 0.04-0.15 Hz | Baroreceptor feedback, mixed autonomic |
| HF | 0.15-0.4 Hz | Respiratory sinus arrhythmia, parasympathetic |

### Preprocessing (Mejía-Mejía 2022 - PRV)
- **Interpolation:** Cubic spline
- **Sampling rate:** 4 Hz (may vary by application)
- **Frequency resolution:** 0.0078 Hz or better
- **Window length:** ≥ 256 samples for good frequency resolution

### Preprocessing (Task Force 1996 - General HRV)
- **Minimum recording duration:** 5 minutes for frequency domain
- **Maximum acceptable artifact rate:** < 5% missing beats
- **Detrending:** Recommended for long recordings (> 24 hours)

### Artifact Thresholds (Physiological Bounds)
- **Minimum interval:** 300 ms (very high heart rates)
- **Maximum interval:** 2000 ms (very low heart rates)
- **Implausible changes:** > 200 ms between successive beats (outliers)

---

## How References Are Used Across Course

### Evidence-Based Parameter Choices
All specific numerical parameters in the notebooks cite their source:

**Example: Resampling Rate**
- Mejía-Mejía 2022 recommends 4 Hz for PRV
- Code: `resample_tachogram(intervals, target_rate=4.0)` → cites Mejía-Mejía 2022

**Example: Window Function**
- Task Force 1996 and Clifford 2005 recommend Hann window
- Code: `scipy.signal.welch(..., window='hann')` → cites sources

**Example: Frequency Bands**
- Task Force 1996 defines VLF (0.003-0.04), LF (0.04-0.15), HF (0.15-0.4)
- Code: `bands = {'VLF': (0.003, 0.04), ...}` → cites Task Force 1996

### Physiological Validation
- Notebook 7 compares results to healthy population values from Sammito 2015
- Notebook 8 shows real applications from Mainardi 2002 scenarios

### Pitfall Avoidance
- Code comments reference specific pitfalls from Clifford & Tarassenko 2005
- Example: Artifact interpolation uses cubic spline (not linear) per Clifford 2005

---

## Citation Order by Publication Year

1. Task Force (1996) - Foundational standard
2. Clifford & Tarassenko (2005) - Preprocessing reality check
3. Mainardi et al. (2002) - Time-frequency methods comprehensive
4. Peters et al. (2011) - Wavelet HRV methods
5. Kim et al. (2009) - Missing data effects
6. Sammito & Böckelmann (2015) - Updated values
7. Mejía-Mejía & Kyriacou (2022) - PRV optimization (most recent)

---

## How to Access Papers

### Open Access
- **Task Force 1996:** Often freely available through European Heart Journal
- **Mainardi et al. 2002:** Check institutional access
- **Mejía-Mejía 2022:** Published in open-access journal (Frontiers)
- **Peters et al. 2011:** Check institutional access

### PhysioNet Resources
Most cited papers available through:
- PubMed (abstracts free at pubmed.ncbi.nlm.nih.gov)
- Google Scholar (scholar.google.com)
- Institutional libraries with journal subscriptions

---

## Suggested Reading Order

**For Core Understanding:**
1. Task Force 1996 (defines standards)
2. Mainardi et al. 2002 (methods overview)
3. Clifford & Tarassenko 2005 (practical pitfalls)

**For PRV Focus:**
4. Mejía-Mejía & Kyriacou 2022 (PRV parameters)

**For Time-Frequency:**
5. Peters et al. 2011 (wavelet methods)

**For Clinical Context:**
6. Sammito & Böckelmann 2015 (population values)

---

**Note:** This tutorial is designed to be self-contained. All essential concepts are explained in the notebooks. References are provided for deeper understanding and for verifying claims made in educational content.
