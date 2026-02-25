# Ridge Regression Tutorial Series

A comprehensive tutorial series for learning ridge regression, from fundamentals to advanced applications in EEG analysis and mTRF (multivariate Temporal Response Function) modeling.

## Overview

This tutorial series provides hands-on learning of ridge regression through progressive lessons, combining theoretical understanding with practical applications. By the end, you'll understand when and why to use ridge regression, how to tune regularization parameters, and how to apply it to real-world neuroscience data.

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
- Basic linear algebra and calculus
- Introductory statistics
- Understanding of ordinary least squares (OLS) regression
- Python programming fundamentals
- NumPy and Pandas basics

### Software
- Python 3.8 or higher
- pip or conda package manager
- Jupyter Notebook or Python IDE (optional but recommended)

## Installation

### Quick Start
```bash
# Navigate to tutorial directory
cd /path/to/Ridge\ Regression

# Install dependencies
pip install -r requirements.txt

# Verify installation
python 00_setup_and_requirements.py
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
| 3 | Cross-Validation for Alpha Selection | Practical hyperparameter optimization | California Housing | 2-3 hrs |
| 4 | Ridge vs Lasso vs ElasticNet | Method comparison and selection | Synthetic sparse | 1.5-2 hrs |
| 5 | Statistical Inference with Ridge | Confidence intervals and hypothesis testing | Diabetes (extended) | 2-3 hrs |
| 6 | Time Series Ridge Regression | Temporal data and lagged features | Time series | 2-3 hrs |
| 7 | mTRF for EEG Analysis | Advanced application in neuroscience | EEG/simulated data | 3-4 hrs |

**Total estimated time:** 18-24 hours for complete mastery

### Running the Tutorials

**In order (recommended):**
```bash
python 01_ols_vs_ridge_high_dimensional.py
python 02_alpha_parameter_tuning.py
python 03_cross_validation_alpha.py
python 04_ridge_lasso_elasticnet_comparison.py
python 05_statistical_inference_ridge.py
python 06_time_series_ridge_regression.py
python 07_mtrf_eeg_application.py
```

**Or individual lessons:**
```bash
python 02_alpha_parameter_tuning.py  # Start with parameter tuning if already familiar with basics
```

Each script is self-contained and produces printed output and visualization figures.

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
├── 00_setup_and_requirements.py          # Environment verification
├── 01_ols_vs_ridge_high_dimensional.py
├── 02_alpha_parameter_tuning.py
├── 03_cross_validation_alpha.py
├── 04_ridge_lasso_elasticnet_comparison.py
├── 05_statistical_inference_ridge.py
├── 06_time_series_ridge_regression.py
├── 07_mtrf_eeg_application.py
├── docs/
│   ├── 01_THEORY.md                     # Math background for Lesson 1
│   └── 02_THEORY.md                     # Math background for Lesson 2
├── figures/                             # Generated output figures (created on first run)
└── utils/
    ├── __init__.py
    ├── plotting_config.py                # Visualization configuration
    ├── data_generators.py                # Synthetic data generation
    └── stats_utils.py                    # Statistical inference utilities
```

## Datasets Used

### Included Datasets (scikit-learn)
- **Diabetes Dataset** (442 samples, 10 features): Medical data for basic examples
- **California Housing** (20,640 samples, 8 features): Real estate data for large-scale examples
- **Synthetic Data**: Generated within scripts for controlled demonstrations

### Synthetic Data
- High-dimensional scenarios (p >> n)
- Sparse data (many irrelevant features)
- Time series with temporal dynamics
- EEG-like multichannel data

All datasets are freely available and either built into scikit-learn or generated within the scripts.

## Visualization Standards

All scripts produce publication-quality visualizations with:
- 300 DPI resolution for high-quality output
- Colorblind-friendly color schemes
- Clear axis labels with units
- Consistent styling across all lessons

Figures are saved to the `figures/` directory alongside console output.

## Troubleshooting

### ImportError: No module named 'scikit-learn'
```bash
pip install scikit-learn
# Or reinstall all requirements:
pip install -r requirements.txt
```

### matplotlib backend issues
The scripts automatically select an appropriate backend. If issues persist:
```python
import matplotlib
matplotlib.use('TkAgg')  # Or 'Qt5Agg', 'Agg' depending on your system
```

### Memory errors with large datasets (Lesson 3)
California Housing dataset is 20MB+. If memory is limited:
- Use smaller subset: Modify `X, y = load_housing()` to subsample
- Or skip to Lesson 4 and return to Lesson 3 later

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
- "The Elements of Statistical Learning" (Hastie, Tibshirani, Friedman) - Chapters 3-4
- "An Introduction to Statistical Learning" (James, Witten, Hastie, Tibshirani) - Chapter 6

### Related Topics (future extensions)
- Bayesian ridge regression
- Group Lasso and structured sparsity
- Robust ridge regression for outliers
- Ridge regression in high-dimensional genomics

## Getting Help

### Within the Tutorials
- Each script contains detailed comments explaining scientific rationale
- Key takeaways are printed at the end of each lesson
- Visualization titles and axis labels explain what is shown

### Common Questions

**Q: Which lesson should I start with?**
A: Start with Lesson 1. Each lesson builds on previous concepts. If you already know OLS limitations, you can skip to Lesson 2.

**Q: How long does each lesson take?**
A: 1.5-4 hours depending on engagement level. Take breaks, run the code, modify parameters, and experiment.

**Q: Can I run Lesson 7 without doing Lessons 1-6?**
A: Not recommended. Lesson 7 assumes familiarity with cross-validation, alpha tuning, and statistical inference from earlier lessons.

**Q: How is this different from just reading documentation?**
A: These tutorials emphasize hands-on learning with visualizations showing *why* ridge regression works. Documentation explains *what*; these tutorials explain *why* and *when*.

## Contributing & Feedback

If you find errors or have suggestions:
- Follow the code style: minimal, clean, descriptive naming, documented parameters

## License

MIT License. See [LICENSE](../LICENSE) for details.

---

**Last Updated:** December 2025
**For questions or issues:** Refer to individual lesson files for detailed code comments
