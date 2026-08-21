# Ridge Regression Tutorial Series

A comprehensive tutorial series for learning ridge regression, from fundamentals to advanced applications in EEG analysis and mTRF (multivariate Temporal Response Function) modeling.

## Overview

This tutorial series provides hands-on learning of ridge regression through progressive Jupyter notebooks, combining theoretical understanding with practical applications. By the end, you'll understand when and why to use ridge regression, how to tune regularization parameters, and how to apply it to real-world neuroscience data.

### Target Audience
- Researchers with bachelor's-level understanding of mathematics and algebra
- Familiarity with Python and basic linear regression concepts
- Interest in applying regularization techniques to their research

### Learning Path
The tutorials progress from foundational concepts to practical applications in EEG analysis, with emphasis on:
- **High-dimensional data** (p >> n scenarios, common in neuroscience)
- **Time series analysis** (temporal data and lagged features)
- **Statistical inference** (confidence intervals, hypothesis testing for regularized models)

## Prerequisites

### Knowledge
- Basic linear algebra and calculus (review: [`docs/00_PREREQUISITES.md`](docs/00_PREREQUISITES.md))
- Introductory statistics
- Understanding of ordinary least squares (OLS) regression
- Python programming fundamentals
- NumPy basics

### Software
- Python 3.8 or higher
- pip or conda package manager
- Jupyter Notebook or JupyterLab

## Installation

### Quick Start
```bash
# Navigate to tutorial directory
cd /path/to/Ridge\ Regression

# Install dependencies
pip install -r requirements.txt

# Verify installation
jupyter notebook 00_setup.ipynb
```

### Individual Package Installation (if needed)
```bash
pip install numpy scipy scikit-learn matplotlib seaborn pandas mne
```

## Tutorial Structure

### 7 Core Lessons

| # | Title | Focus | Dataset | Time |
|---|-------|-------|---------|------|
| 1 | OLS vs Ridge: High-Dimensional Data | Why ridge regression? | Synthetic (p >> n) | 2-3 hrs |
| 2 | Alpha Parameter Tuning | How ridge regularization works | Diabetes | 2-3 hrs |
| 3 | Cross-Validation for Alpha Selection | Practical hyperparameter optimization | Wine | 2-3 hrs |
| 4 | Ridge vs Lasso vs ElasticNet | Method comparison and selection | Synthetic sparse | 1.5-2 hrs |
| 5 | Statistical Inference with Ridge | Confidence intervals and hypothesis testing | Diabetes (extended) | 2-3 hrs |
| 6 | Time Series Ridge Regression | Temporal data and lagged features | Time series | 2-3 hrs |
| 7 | mTRF for EEG Analysis | Advanced application in neuroscience | EEG/simulated data | 3-4 hrs |

**Total estimated time:** 18-24 hours for complete mastery

### Running the Tutorials

**In order (recommended):**
```bash
jupyter notebook 01_ols_vs_ridge_high_dimensional.ipynb
jupyter notebook 02_alpha_parameter_tuning.ipynb
jupyter notebook 03_cross_validation_alpha.ipynb
jupyter notebook 04_ridge_lasso_elasticnet_comparison.ipynb
jupyter notebook 05_statistical_inference_ridge.ipynb
jupyter notebook 06_time_series_ridge_regression.ipynb
jupyter notebook 07_mtrf_eeg_application.ipynb
```

Each notebook contains inline theory snippets with key equations, references to the full mathematical background in [`docs/`](docs/), and executable code cells.

### Behind the Scenes

The original `.py` scripts from which these notebooks were derived are archived in [`legacy/`](legacy/) for reference. The utility modules in `utils/` contain the data generation, plotting, and statistics functions.

## Theory Documents

Each lesson has a corresponding mathematical background document in `docs/`:

| Doc | Topic |
|-----|-------|
| [`docs/00_PREREQUISITES.md`](docs/00_PREREQUISITES.md) | Matrix algebra and calculus prerequisites |
| [`docs/01_THEORY.md`](docs/01_THEORY.md) | OLS vs Ridge — normal equations, eigenvalue perspective |
| [`docs/02_THEORY.md`](docs/02_THEORY.md) | The regularization parameter $\alpha$ — coefficient paths, bias-variance tradeoff |
| [`docs/03_THEORY.md`](docs/03_THEORY.md) | Cross-validation — k-fold, GCV, time series CV |
| [`docs/04_THEORY.md`](docs/04_THEORY.md) | Ridge vs Lasso vs ElasticNet — geometry of regularization |
| [`docs/05_THEORY.md`](docs/05_THEORY.md) | Statistical inference — bootstrap, permutation tests, effective df |
| [`docs/06_THEORY.md`](docs/06_THEORY.md) | Time series ridge — lagged features, TRF, convolution |
| [`docs/07_THEORY.md`](docs/07_THEORY.md) | mTRF for EEG — multivariate TRF, stimulus-response models |

These are self-contained documents with full LaTeX derivations. Each notebook references its corresponding theory doc for deeper study.

## Learning Objectives

### By Lesson Completion

**Lesson 1:** Recognize when OLS fails and how ridge regression provides a solution
- Understand multicollinearity and coefficient instability
- Recognize p >> n problems
- Conceptually grasp the L2 penalty mechanism

**Lesson 2:** Master the regularization parameter (alpha)
- Understand the bias-variance tradeoff
- Interpret coefficient paths
- Predict regularization effects

**Lesson 3:** Implement practical model selection via cross-validation
- Design k-fold and time series CV splits
- Use RidgeCV for automated alpha selection
- Interpret cross-validation scores

**Lesson 4:** Choose appropriate regularization method
- Compare L1 (Lasso), L2 (Ridge), and combined (ElasticNet) penalties
- Understand sparsity vs shrinkage
- Make method selection decisions

**Lesson 5:** Apply rigorous statistical inference to regularized models
- Generate bootstrap confidence intervals
- Perform permutation tests
- Report regularized results in scientific publications

**Lesson 6:** Apply ridge regression to temporal data
- Create lagged features for time series
- Implement time series cross-validation
- Interpret temporal coefficients

**Lesson 7:** Complete EEG analysis workflow with mTRF
- Understand stimulus-response temporal relationships
- Implement mTRF-style analysis
- Interpret temporal response functions
- Apply to real neuroscience research

## File Structure

```
Ridge Regression/
├── requirements.txt                      # Package dependencies
├── README.md                            # This file
├── 00_setup.ipynb                       # Environment verification
├── 01_ols_vs_ridge_high_dimensional.ipynb
├── 02_alpha_parameter_tuning.ipynb
├── 03_cross_validation_alpha.ipynb
├── 04_ridge_lasso_elasticnet_comparison.ipynb
├── 05_statistical_inference_ridge.ipynb
├── 06_time_series_ridge_regression.ipynb
├── 07_mtrf_eeg_application.ipynb
├── docs/
│   ├── 00_PREREQUISITES.md              # Matrix algebra prerequisites
│   ├── 01_THEORY.md                     # Math background for Lesson 1
│   ├── 02_THEORY.md                     # Math background for Lesson 2
│   ├── 03_THEORY.md                     # Math background for Lesson 3
│   ├── 04_THEORY.md                     # Math background for Lesson 4
│   ├── 05_THEORY.md                     # Math background for Lesson 5
│   ├── 06_THEORY.md                     # Math background for Lesson 6
│   └── 07_THEORY.md                     # Math background for Lesson 7
├── figures/                             # Generated output figures (created on first run)
├── legacy/                              # Original Python scripts (archived)
│   ├── 00_setup_and_requirements.py
│   ├── 01_ols_vs_ridge_high_dimensional.py
│   ├── 02_alpha_parameter_tuning.py
│   ├── 03_cross_validation_alpha.py
│   ├── 04_ridge_lasso_elasticnet_comparison.py
│   ├── 05_statistical_inference_ridge.py
│   ├── 06_time_series_ridge_regression.py
│   ├── 07_mtrf_eeg_application.py
│   └── generate_notebooks.py            # Notebook generation script
├── utils/
│   ├── __init__.py
│   ├── plotting_config.py               # Visualization configuration
│   ├── data_generators.py               # Synthetic data generation
│   └── stats_utils.py                   # Statistical inference utilities
└── .vscode/
    └── launch.json                      # VS Code debugger config
```

## Datasets Used

### Included Datasets (scikit-learn)
- **Diabetes Dataset** (442 samples, 10 features): Medical data for basic examples
- **Wine Dataset** (178 samples, 13 features): Chemical properties dataset for CV examples
- **Synthetic Data**: Generated within notebooks for controlled demonstrations

### Synthetic Data
- High-dimensional scenarios (p >> n)
- Sparse data (many irrelevant features)
- Time series with temporal dynamics
- EEG-like multichannel data

All datasets are freely available and either built into scikit-learn or generated within the notebooks.

## Visualization Standards

All notebooks produce publication-quality visualizations with:
- 300 DPI resolution for high-quality output
- Colorblind-friendly color schemes (Paul Tol palette)
- Clear axis labels with units
- Consistent styling across all lessons

Figures are saved to the `figures/` directory alongside inline display in the notebook.

## Troubleshooting

### ImportError: No module named 'scikit-learn'
```bash
pip install scikit-learn
# Or reinstall all requirements:
pip install -r requirements.txt
```

### matplotlib backend issues
The notebooks automatically select an appropriate backend. If issues persist:
```python
import matplotlib
matplotlib.use('TkAgg')  # Or 'Qt5Agg', 'Agg' depending on your system
```

### Kernel not found / Python version mismatch
When opening a notebook, select the correct Python kernel (the one where you installed dependencies). Run `python --version` to verify.

### mTRF package not available (Lesson 7)
The tutorial includes fallback implementations using scikit-learn. Full mTRF functionality requires:
```bash
pip install mtrf  # If available for your environment
```

## Key Concepts at a Glance

### Ridge Regression Objective
```
minimize: ||y - Xβ||² + α||β||²
```
- First term: prediction error (fit)
- Second term: penalty on coefficient magnitude (regularization)
- α controls the balance between fit and simplicity

### When to Use Ridge
✓ More features than samples (p >> n)
✓ Multicollinear features
✓ Want to prevent overfitting
✓ Need all features (unlike Lasso which does selection)

### When NOT to Use Ridge
✗ Need feature selection (use Lasso instead)
✗ Interpretability critical with many features
✗ Simple models with few features work well

## Additional Resources

### Official Documentation
- [scikit-learn Ridge Regression](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.Ridge.html)
- [scikit-learn Linear Models Guide](https://scikit-learn.org/stable/modules/linear_model.html)

### Key References
- **mTRF original paper**: Crosse et al. (2016). "The Multivariate Temporal Response Function Toolbox." *Frontiers in Human Neuroscience*, 10, 579.
- **Ridge regression theory**: Hoerl & Kennard (1970). "Ridge Regression: Biased Estimation for Nonorthogonal Problems." *Technometrics*, 12(1), 55-67.

### Recommended Further Reading
- "The Elements of Statistical Learning" (Hastie, Tibshirani, Friedman) — Chapters 3-4
- "An Introduction to Statistical Learning" (James, Witten, Hastie, Tibshirani) — Chapter 6

### Related Topics (future extensions)
- Bayesian ridge regression
- Group Lasso and structured sparsity
- Robust ridge regression for outliers
- Ridge regression in high-dimensional genomics

## License

MIT License.

---

**Last Updated:** June 2026
