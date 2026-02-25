# Python Training for Research Scientists

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

A collection of self-paced tutorial courses in Python for researchers working with physiological signals, time series, and statistical modeling. Courses are designed with neuroscience applications in mind but are broadly applicable to any quantitative field.

---

## Courses

### 1. Correlation Analysis

**Location:** `Correlation/`
**Format:** 8 Jupyter notebooks
**Duration:** 18–22 hours (complete); shorter paths available
**Prerequisites:** Basic Python (NumPy, plotting), basic algebra

Teaches correlation analysis from first principles to rigorous inference on time-series data. Covers Pearson r, Spearman, partial correlation, autocorrelation, cross-correlation, effective sample size, and permutation testing — with an emphasis on *when and why* a correlation coefficient can be trusted.

| Notebooks | Topic |
|-----------|-------|
| 1–2 | Pearson r, Spearman, partial correlation, common pitfalls |
| 3–4 | Autocorrelation (ACF), AR(1), spurious regression, cross-correlation (CCF) |
| 5–7 | Effective sample size correction, permutation testing, block permutation for autocorrelated data |
| 8 | Capstone: diagnosing and correcting a flawed real-world analysis |

```bash
cd Correlation
pip install numpy scipy matplotlib jupyter
jupyter notebook  # start with notebooks/01_intro_to_correlation.ipynb
```

---

### 2. Ridge Regression

**Location:** `Ridge Regression/`
**Format:** 7 Python scripts
**Duration:** 18–24 hours (complete)
**Prerequisites:** Basic Python, NumPy, introductory statistics, OLS regression

Covers ridge regression from the geometry of L2 regularization through practical cross-validation, comparison to Lasso and ElasticNet, statistical inference on regularized models, and an applied neuroscience capstone implementing a multivariate Temporal Response Function (mTRF) for EEG analysis.

| Script | Topic |
|--------|-------|
| 01 | OLS vs ridge in high-dimensional data (p >> n) |
| 02 | Bias-variance tradeoff and the alpha parameter |
| 03 | Cross-validation for alpha selection |
| 04 | Ridge vs Lasso vs ElasticNet comparison |
| 05 | Bootstrap confidence intervals and permutation tests for regularized models |
| 06 | Time series ridge regression with lagged features |
| 07 | mTRF for EEG: stimulus-response modeling |

```bash
cd "Ridge Regression"
pip install -r requirements.txt
python 00_setup_and_requirements.py  # verify environment
python 01_ols_vs_ridge_high_dimensional.py
```

---

### 3. Time-Frequency Analysis

**Location:** `Time-Frequency/`
**Format:** 8 Jupyter notebooks
**Duration:** 16–18 hours (complete); shorter paths available
**Prerequisites:** Basic Python, basic DSP concepts (sampling, filtering)

Covers the core methods of time-frequency analysis — FFT, Welch's method, STFT, and wavelets — and applies them to heart rate variability (HRV) and pulse rate variability (PRV) analysis. Final notebooks follow the Task Force (1996) standards for clinical HRV metrics.

| Notebooks | Topic |
|-----------|-------|
| 1–2 | Digital signal representation, FFT, power spectral density |
| 3 | Welch's method: spectral leakage and windowing |
| 4–5 | STFT and spectrograms; wavelet analysis (CWT, scalograms) |
| 6 | Introduction to HRV/PRV: physiology, preprocessing pipeline |
| 7 | Frequency-domain HRV metrics (VLF, LF, HF, LF/HF ratio) |
| 8 | Time-frequency analysis of dynamic autonomic responses |

```bash
cd Time-Frequency
pip install numpy scipy matplotlib jupyter
jupyter notebook  # start with notebooks/01_signals_in_time.ipynb
```

---

## Design Principles

All courses share a common pedagogical approach:

- **Failure-driven learning** — errors are demonstrated *before* corrections are introduced
- **Conceptual first** — intuition and visualization precede formulas
- **Incremental complexity** — each notebook/script adds exactly one new skill
- **Reproducible** — fixed random seeds throughout; identical inputs produce identical outputs
- **Decision support** — explicit guidance on *when* and *why* to use each method

---

## Planned Courses

See [`future-training-modules.md`](future-training-modules.md) for planned extensions, including:

- **Time-Series Causality & Directional Inference** — Granger causality, transfer entropy, convergent cross-mapping (extends Correlation course)
- **Advanced Correlation Methods for Autocorrelated Data** — xDF, Monte Carlo parametric simulation (extends Correlation Notebooks 3–5)
- **Nonparametric Statistics for Neuroscience** — permutation tests, bootstrap, rank-based methods
- **State-Space Methods for Physiological Signals** — Kalman filtering, HMMs
- **Dimensionality Reduction for High-D Neural Data** — PCA, ICA, UMAP

---

## Repository Structure

```
Python/
├── Correlation/            # Correlation analysis course (Jupyter)
├── Ridge Regression/       # Ridge regression course (Python scripts)
└── Time-Frequency/         # Time-frequency analysis course (Jupyter)
```

---

## License

[MIT License](LICENSE) — use freely for learning, research, and teaching.
