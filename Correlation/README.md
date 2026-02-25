# Correlation Analysis Tutorial Series

## Overview

This course teaches correlation analysis from first principles to rigorous time-series inference. Designed for students with basic Python skills who need to understand *when* and *how* to trust a correlation coefficient — especially on sequential, autocorrelated data.

**Target Learner Background:**
- Basic Python (NumPy, basic plotting)
- Familiarity with scatter plots and basic statistics
- Minimal math background (basic algebra sufficient)

---

## Course Structure: 8 Jupyter Notebooks

### Foundations (Notebooks 1–4)

| Notebook | Duration | Focus | Key Concept |
|----------|----------|-------|-------------|
| **01_intro_to_correlation.ipynb** | 1.5–2 h | Foundation | Covariance → Pearson r |
| **02_correlation_pitfalls.ipynb** | 2–2.5 h | Failure modes | Outliers, nonlinearity, confounds |
| **03_autocorrelation.ipynb** | 2–2.5 h | Time-series structure | ACF, AR(1), spurious regression |
| **04_cross_correlation.ipynb** | 2–2.5 h | Lag detection | CCF, zero-lag pitfall |

### Statistical Inference (Notebooks 5–7)

| Notebook | Duration | Focus | Key Concept |
|----------|----------|-------|-------------|
| **05_effective_sample_size.ipynb** | 2–2.5 h | Corrected N | N_eff formula and calibration |
| **06_permutation_testing.ipynb** | 2–2.5 h | Assumption-free null | Exact and Monte Carlo permutation |
| **07_block_permutation.ipynb** | 2–2.5 h | Correct null for time series | Block shuffle preserves ACF |

### Capstone (Notebook 8)

| Notebook | Duration | Focus | Key Concept |
|----------|----------|-------|-------------|
| **08_capstone_case_study.ipynb** | 3–4 h | End-to-end | Diagnosing and correcting a flawed analysis |

---

## Learning Path

**Option 1: Complete Course** (18–22 hours)
- All 8 notebooks in sequence
- Best for a comprehensive, rigorous understanding

**Option 2: Correlation Basics Only** (5.5–7 hours)
- Notebooks 1–2
- Good for quick grounding in Pearson vs Spearman vs partial correlation

**Option 3: Time-Series Correlation** (12–15 hours, assumes basic stats)
- Notebooks 1, 3–8
- Best for researchers working with EEG, HRV, or other sequential physiological data

---

## Pedagogical Approach

1. **Conceptual First:** Intuition and visualization before any formulas
2. **Incremental Complexity:** Each notebook builds exactly one new skill on top of the previous
3. **Failure-Driven Learning:** Errors are demonstrated *before* the fix is introduced
4. **Heavily Visual:** Every concept illustrated with labeled plots
5. **Decision Support:** Explicit guidance on when to use each method
6. **Reproducible:** `RANDOM_SEED = 42` everywhere; all outputs are deterministic

---

## Code Organization

```
Correlation/
├── README.md                        # This file
│
├── utils/                           # Reusable utility modules
│   ├── __init__.py                  # Explicit imports + __all__
│   ├── signal_generators.py         # AR(1), random walks, lagged pairs, multi-subject
│   ├── correlation_tools.py         # ACF, CCF, N_eff, permutation test, Fisher z
│   └── plotting.py                  # ACF bars, CCF, scatter+fit, null distributions
│
└── notebooks/                       # Jupyter notebooks (run in order)
    ├── 01_intro_to_correlation.ipynb
    ├── 02_correlation_pitfalls.ipynb
    ├── 03_autocorrelation.ipynb
    ├── 04_cross_correlation.ipynb
    ├── 05_effective_sample_size.ipynb
    ├── 06_permutation_testing.ipynb
    ├── 07_block_permutation.ipynb
    └── 08_capstone_case_study.ipynb
```

---

## Setup & Requirements

### Installation

```bash
pip install numpy scipy matplotlib jupyter
```

### Quick Start

```bash
cd Correlation
jupyter notebook
# Open: notebooks/01_intro_to_correlation.ipynb
```

---

## Key Empirical Results (Verification Checks)

Run these notebooks top-to-bottom to confirm correct outputs:

| Notebook | Part | What to check |
|----------|------|---------------|
| 03 | 5 | Spurious r between random walks ≈ 0.9+; r after differencing ≈ 0 |
| 03 | 6 | False-positive rate on AR(1) data ≫ 5 % |
| 05 | 2 | Same false-positive inflation reproduced |
| 05 | 5 | Corrected (N_eff) rejection rate ≈ 5 % |
| 07 | 5 | Block permutation p differs substantially from Z-test p |
| 08 | 5–6 | Corrected analysis reaches a different conclusion than the "published" one |

---

## Methods & Concepts Covered

✓ Covariance and Pearson r (derivation + computation)
✓ Spearman rank correlation and partial correlation
✓ Autocorrelation function (ACF) and AR(1) processes
✓ Spurious regression from non-stationarity
✓ Cross-correlation function (CCF) and lag detection
✓ Effective sample size (N_eff) correction
✓ Exact and Monte Carlo permutation testing
✓ Circular block permutation for autocorrelated data
✓ Fisher z-transform for combining per-subject correlations
✓ Multi-subject inference pitfalls (concatenation bias)

---

## References

- **Fisher (1921)** — z-transform for combining correlations
- **Kunsch (1989)** — Block bootstrap for dependent data
- **Liu & Singh (1992)** — Moving block bootstrap
- **Politis & Romano (1994)** — Stationary bootstrap (geometric block lengths)
- **Brockwell & Davis (1991)** — *Time Series: Theory and Methods* (ACF, N_eff)

---

## License

MIT License. See [LICENSE](../LICENSE) for details.

---

**Version:** 1.0
**Status:** Complete 8-notebook course with supporting utilities
