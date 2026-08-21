# Lesson 3: Cross-Validation for Optimal $\alpha$ — Theory

## 1. Why We Need Cross-Validation

In Lesson 2 we saw that $\alpha$ controls the bias-variance tradeoff in ridge regression. Choosing a good $\alpha$ is a **model selection** problem. A naive approach is to try many $\alpha$ values and pick the one that gives the lowest error on a held-out test set. But if we use the test set for selection, the test error is no longer an unbiased estimate of generalization performance — we have _overfit the test set_.

We need an unbiased performance estimate that uses **only the training data**. Cross-validation (CV) provides exactly this: it repeatedly partitions the training data, fits the model on one subset, and evaluates on the complement. The result is a reliable estimate of out-of-sample error for each candidate $\alpha$.

---

## 2. K-Fold Cross-Validation

K-fold CV works as follows:

1. Randomly split the $n$ training samples into $K$ roughly equal-sized **folds**.
2. For each fold $k = 1, \dots, K$:
   - Train the ridge model on the $K-1$ remaining folds.
   - Compute the mean squared error (MSE) on the held-out fold $k$.
3. Average the $K$ MSE estimates.

Let $X_k, y_k$ denote the data in fold $k$, and $\hat{\beta}_{-k}(\alpha)$ the ridge estimate trained on all data _except_ fold $k$. The CV error is:

$$
\text{CV}(\alpha) = \frac{1}{K} \sum_{k=1}^{K} \frac{1}{n_k} \| y_k - X_k \hat{\beta}_{-k}(\alpha) \|^2 ,
$$

where $n_k$ is the number of samples in fold $k$.

**Common choices:**

- $K = 5$: good balance; low variance, moderate bias.
- $K = 10$: lower bias (training set is $90\%$ of data), slightly higher variance.
- $K = n$ (LOOCV): nearly unbiased but high variance and high computation.

There is a **bias-variance tradeoff in the CV estimate itself**. Small $K$ means each training set is smaller, so the model is systematically worse — the CV estimate has _upward bias_ as an estimate of the true risk. Large $K$ reduces this bias but the folds are highly overlapping, so the $K$ error estimates are correlated, increasing variance. $K = 5$ or $10$ are pragmatic defaults.

---

## 3. Choosing the Optimal $\alpha$ via CV

The procedure is straightforward:

1. Define a **grid** of candidate $\alpha$ values (typically evenly spaced in log-space).
2. For each $\alpha$ in the grid, compute $\text{CV}(\alpha)$ via K-fold CV.
3. Select the $\alpha$ that minimizes the CV error:

$$
\alpha^* = \arg\min_{\alpha} \text{CV}(\alpha) .
$$

4. **Crucially**: retrain the ridge model on the **entire training dataset** using $\alpha^*$. The CV procedure is used only to select $\alpha$; the final model uses all available data.

```python
from sklearn.linear_model import Ridge
from sklearn.model_selection import cross_val_score

alphas = np.logspace(-3, 3, 50)
cv_scores = [cross_val_score(Ridge(alpha=a), X_train, y_train,
                             cv=5, scoring='neg_mean_squared_error').mean()
             for a in alphas]
best_alpha = alphas[np.argmax(cv_scores)]
final_model = Ridge(alpha=best_alpha).fit(X_train, y_train)
```

---

## 4. The One-Standard-Error Rule

The $\alpha$ that minimizes $\text{CV}(\alpha)$ is not always the best choice. The CV curve is often flat near the minimum, and larger $\alpha$ values produce **simpler models** (more shrinkage, smaller coefficients). Simpler models tend to generalize better.

The **one-standard-error (1-SE) rule** provides a principled way to choose a simpler model:

1. Let $\alpha_{\min}$ be the minimizer of $\text{CV}(\alpha)$, with standard error $\text{SE}(\alpha_{\min})$ computed across the $K$ folds.
2. Define the threshold $\text{CV}_{\text{thresh}} = \text{CV}(\alpha_{\min}) + \text{SE}(\alpha_{\min})$.
3. Choose $\alpha_{\text{1-SE}}$ as the **largest** $\alpha$ (most regularized) whose CV error is within this threshold:

$$
\alpha_{\text{1-SE}} = \max \{ \alpha : \text{CV}(\alpha) \leq \text{CV}(\alpha_{\min}) + \text{SE}(\alpha_{\min}) \}.
$$

This embodies the **parsimony principle**: when models are nearly equally good, prefer the simpler one.

---

## 5. Generalized Cross-Validation (GCV)

K-fold CV requires refitting the model $K$ times per $\alpha$, which is expensive. **Generalized Cross-Validation (GCV)** provides a closed-form approximation that avoids refitting.

Recall the ridge solution in SVD form (Lesson 2). Let $X = UDV^T$, and define the **effective degrees of freedom**:

$$
\text{df}(\alpha) = \sum_{j=1}^{p} \frac{d_j^2}{d_j^2 + \alpha} = \sum_{j=1}^{p} \text{shrinkage factor}_j .
$$

When $\alpha = 0$, $\text{df}(0) = p$ (no shrinkage, like OLS). As $\alpha \to \infty$, $\text{df}(\alpha) \to 0$ (complete shrinkage to zero).

GCV is defined as:

$$
\text{GCV}(\alpha) = \frac{\| y - X\hat{\beta}(\alpha) \|^2}{\left( 1 - \frac{\text{df}(\alpha)}{n} \right)^2 } .
$$

**Properties:**

- GCV is a rotation-invariant approximation to LOOCV.
- It requires only **one fit** per $\alpha$ (the ridge solution on all data) rather than $K$ refits.
- It is asymptotically optimal: as $n \to \infty$, the $\alpha$ minimizing GCV minimizes the true prediction risk.
- The denominator penalizes models with low shrinkage (high $\text{df}(\alpha)$), acting like a correction for optimism.

```python
# GCV computation using SVD
U, d, Vt = np.linalg.svd(X, full_matrices=False)
def gcv(alpha):
    df = np.sum(d**2 / (d**2 + alpha))
    residuals = y - U @ (d**2 / (d**2 + alpha)) * (U.T @ y)
    mse = np.mean(residuals**2)
    return mse / (1 - df / n)**2
```

---

## 6. Leave-One-Out CV (LOOCV)

LOOCV is the special case of K-fold CV where $K = n$ (each fold is a single observation). For linear regression (including ridge), LOOCV has a closed form without explicit refitting.

Let $h_{ii}(\alpha)$ be the $i$-th diagonal element of the **hat matrix** $H(\alpha) = X(X^TX + \alpha I)^{-1}X^T$. Then the LOOCV error is:

$$
\text{LOOCV}(\alpha) = \frac{1}{n} \sum_{i=1}^{n} \left( \frac{y_i - \hat{y}_i(\alpha)}{1 - h_{ii}(\alpha)} \right)^2 .
$$

This is a _shortcut formula_: it gives the same result as fitting $n$ separate ridge regressions, each leaving out one point, using only the single fit on all $n$ points.

Using the SVD, $h_{ii}(\alpha) = \sum_{j} \frac{d_j^2}{d_j^2 + \alpha} u_{ij}^2$, where $u_{ij}$ is the $(i, j)$ entry of $U$.

**Tradeoffs:**

- **Pros**: Nearly unbiased, deterministic (no random split), closed-form shortcut available.
- **Cons**: High variance (the $n$ training sets differ by only one point, so errors are highly correlated); expensive for large $n$ unless using the shortcut.
- Best for small datasets ($n < 100$ or so).

---

## 7. RidgeCV in scikit-learn

Scikit-learn's [`RidgeCV`](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.RidgeCV.html) implements alpha selection efficiently:

```python
from sklearn.linear_model import RidgeCV

model = RidgeCV(alphas=np.logspace(-3, 3, 50), cv=5)
model.fit(X_train, y_train)
model.alpha_  # best alpha
```

**Internal behavior:**

- When `cv=None`, it uses **GCV** (the efficient closed form).
- When `cv` is an integer (e.g., `cv=5`), it performs standard K-fold CV.
- When `cv` is a cross-validator object, that object defines the split strategy.
- Internally, `RidgeCV` uses the SVD of $X$ to compute predictions for all $\alpha$ values simultaneously, making the grid search extremely efficient. The SVD is computed once, and predictions for each $\alpha$ are obtained via cheap matrix-vector products — no repeated Cholesky decompositions.

---

## 8. Time Series Cross-Validation

Standard K-fold CV randomly shuffles data before splitting. This **leaks future information into the past**, invalidating the error estimate for time series data.

For time series (and especially **EEG data**, where temporal structure is critical), we must respect temporal order.

**`TimeSeriesSplit`** in scikit-learn implements an expanding-window approach:

- Fold 1: train on $[1, t_1]$, test on $(t_1, t_1 + h]$
- Fold 2: train on $[1, t_2]$, test on $(t_2, t_2 + h]$ (where $t_2 > t_1$)
- And so on, with an **expanding training window**.

```
Training:  [1 -------- t]
Test:                     (t+1 ----- t+h]

Training:  [1 ---------------- t']
Test:                              (t'+1 ----- t'+h]
```

**Why this matters for EEG:**

- EEG recordings are continuous time series with temporal autocorrelation.
- Standard CV would place future time points in the training set and past points in the test set, artificially inflating performance.
- Always use `TimeSeriesSplit` (or a custom `PredefinedSplit`) when evaluating models on EEG data.
- Even within a single trial, the temporal order of samples must be preserved.

```python
from sklearn.model_selection import TimeSeriesSplit

tscv = TimeSeriesSplit(n_splits=5)
for train_idx, test_idx in tscv.split(X):
    # train on X[train_idx], validate on X[test_idx]
    ...
```

---

## 9. Practical Guidelines

**Grid search spacing:**

- $\alpha$ controls shrinkage multiplicatively, so search on a **logarithmic scale**.
- A typical grid: `np.logspace(-3, 3, 50)` ($10^{-3}$ to $10^{3}$, 50 values).
- $\alpha \to 0$ approaches OLS; $\alpha \to \infty$ shrinks all coefficients near zero.

**Range selection:**

- If $n \gg p$, start with smaller $\alpha$ values (less regularization needed).
- If $p \gg n$, start with larger $\alpha$ values to combat overfitting.
- If the data are standardized (recommended), $\alpha = 1$ is a sensible midpoint.

**Interpreting the CV curve:**

- **U-shape**: The CV error decreases as regularization helps, then increases as too much shrinkage loses signal. This indicates a well-posed problem — there is a clear optimal $\alpha$.
- **Flat curve**: $\text{CV}(\alpha)$ barely changes across a wide range. The model is insensitive to regularization. Possible causes: predictor variables have similar scales, or the signal is too weak to be affected by shrinkage.
- **Monotonically decreasing**: Larger $\alpha$ keeps improving. The problem is severely ill-conditioned (e.g., $p \gg n$); try extending the grid to larger $\alpha$.
- **Monotonically increasing**: No regularization needed. $\alpha = 0$ (OLS) may be appropriate.

**Always plot the CV curve.** A plot reveals pathologies that a single number (like $\alpha^*$) hides.

---

## 10. Connection to Lesson 1 & 2

Cross-validation is the bridge that connects Lessons 1 and 2 into a complete workflow:

| Lesson | Concept | Role |
|--------|---------|------|
| **Lesson 1** | High-dimensional problems & overfitting | Why OLS fails when $p \gg n$ or collinearity is present |
| **Lesson 2** | Ridge regression & the bias-variance tradeoff | The _mechanism_ for controlling overfitting via $\alpha$ |
| **Lesson 3** | Cross-validation | The _principled method_ for selecting $\alpha$ without data leakage |

Without CV, choosing $\alpha$ is arbitrary or overfit to test data. Without ridge regression, CV has no knob to turn. Together, they form a complete pipeline:

> **Lesson 1** identifies the disease (overfitting in high dimensions).  
> **Lesson 2** offers the cure (ridge regularization).  
> **Lesson 3** prescribes the right dose (CV selects $\alpha^*$).

The final workflow:

1. Detect that OLS is unstable (Lesson 1 diagnostics).
2. Apply ridge regression (Lesson 2 formulation).
3. Use cross-validation to select $\alpha$ (this lesson).
4. Retrain on all data with $\alpha^*$.
5. (Optional) Apply the 1-SE rule for a sparser/ more stable model.

This three-lesson arc is the foundation of modern regularized regression and extends naturally to lasso, elastic net, and beyond.
