# Lesson 5: Mathematical Background — Statistical Inference for Ridge Regression

## Overview

Once we fit a ridge regression model, we rarely stop at the point estimates $\hat{\beta}(\alpha)$. In practice, we need to quantify uncertainty: *Is this coefficient significantly different from zero? What is a plausible range for the true effect? Does the model have any predictive power at all?* These are questions of **statistical inference** — drawing conclusions about population parameters from sample estimates.

In OLS, inference is straightforward and exact (under normality). In ridge regression, the introduction of bias fundamentally breaks those tools. This lesson covers why, and what we can do instead.

---

## 1. Why Inference Is Hard with Ridge

### The OLS Benchmark

Under the standard linear model $y = X\beta + \varepsilon$ with $\varepsilon \sim N(0, \sigma^2 I)$, the OLS estimator has a clean sampling distribution:

$$\hat{\beta}_{\text{OLS}} \sim N\left(\beta,\; \sigma^2 (X^T X)^{-1}\right)$$

This exact normality (in finite samples under normal errors, or asymptotically otherwise) enables:
- **$t$-tests** for individual coefficients: $t_j = \hat{\beta}_j / \widehat{\text{SE}}_j \sim t_{n-p}$
- **$F$-tests** for groups of coefficients
- **Confidence intervals**: $\hat{\beta}_j \pm t_{\alpha/2, n-p} \cdot \widehat{\text{SE}}_j$

All of these rely on unbiasedness and a known variance structure.

### What Breaks Under Ridge

The ridge estimator is:

$$\hat{\beta}(\alpha) = (X^T X + \alpha I)^{-1} X^T y$$

Its expectation is:

$$\mathbb{E}[\hat{\beta}(\alpha)] = (X^T X + \alpha I)^{-1} X^T X \beta = \beta - \alpha (X^T X + \alpha I)^{-1} \beta$$

This is **biased** unless $\beta = 0$ or $\alpha = 0$. The bias term $\alpha (X^T X + \alpha I)^{-1} \beta$ depends on the true (unknown) $\beta$.

Consequences:
- The standard $t$-statistic no longer follows a $t$-distribution
- The variance of $\hat{\beta}(\alpha)$ is *smaller* than OLS, but the MSE may be smaller or larger depending on the bias
- Naive standard errors (plugging ridge into OLS formulas) are **misleading** — they ignore bias
- Confidence intervals computed from OLS formulas will have incorrect coverage

**Key point:** The bias-variance tradeoff means we cannot simply read off $p$-values from ridge output. Inference requires specialized techniques.

---

## 2. The Bootstrap

The bootstrap is the most widely used approach for inference with ridge regression. It is a **non-parametric** method — it makes no distributional assumptions about the errors.

### Non-Parametric Bootstrap Algorithm

**Goal:** Approximate the sampling distribution of $\hat{\beta}(\alpha)$.

**Procedure:**

1. For $b = 1, \dots, B$ (e.g., $B = 1000$):
   - Draw $n$ observations **with replacement** from the original dataset $(X, y)$ to form a bootstrap sample $(X^{*}_b, y^{*}_b)$
   - Fit ridge regression with the **same** $\alpha$ on $(X^{*}_b, y^{*}_b)$
   - Store the coefficient vector $\hat{\beta}^{*}_b(\alpha)$

2. After $B$ iterations, use the empirical distribution of $\{\hat{\beta}^{*}_1, \dots, \hat{\beta}^{*}_B\}$ to approximate the true sampling distribution

### Why It Works

The bootstrap relies on the **plug-in principle**: the empirical distribution of the data is a good approximation of the true population distribution. By resampling, we simulate what would happen if we drew many new samples from the same population.

### Practical Considerations

- **$B = 1000$** is standard for confidence intervals; $B = 5000$ for more precision (especially for $p$-values near 0.05)
- Each bootstrap fit requires solving the ridge normal equations — computationally feasible for moderate $p$
- The fixed-$\alpha$ assumption is important: we use the same $\alpha$ chosen from the original data (more on this in Section 4)

---

## 3. Bootstrap Confidence Intervals

There are three common methods for constructing confidence intervals from bootstrap samples.

### 3.1 Percentile Method

The simplest approach. Sort the $B$ bootstrap estimates for coefficient $\beta_j$:

$$\hat{\beta}^{*(1)}_j \leq \hat{\beta}^{*(2)}_j \leq \dots \leq \hat{\beta}^{*(B)}_j$$

A $100(1-\alpha)\%$ confidence interval is:

$$[\hat{\beta}^{*(B \cdot \alpha/2)}_j,\; \hat{\beta}^{*(B \cdot (1-\alpha/2))}_j]$$

**Properties:**
- Transformation-invariant (works on any scale)
- Can be asymmetric (captures skew in the sampling distribution)
- Requires no variance estimate
- May have poor coverage if the bootstrap distribution is not pivotal

### 3.2 Normal Approximation Method

Compute the bootstrap standard error:

$$\widehat{\text{SE}}_{\text{boot}}(\hat{\beta}_j) = \sqrt{\frac{1}{B-1} \sum_{b=1}^B \left(\hat{\beta}^{*}_{b,j} - \bar{\hat{\beta}}^{*}_j\right)^2}$$

Then form the interval:

$$\hat{\beta}_j \pm z_{\alpha/2} \cdot \widehat{\text{SE}}_{\text{boot}}$$

**Properties:**
- Assumes the sampling distribution is approximately normal
- Forces symmetry — poor choice if the true distribution is skewed
- Often works well for ridge coefficients when $n$ is large

### 3.3 BCa Method (Bias-Corrected and Accelerated)

The BCa method adjusts for two issues:
- **Bias:** The bootstrap distribution is systematically shifted from the point estimate
- **Acceleration:** The standard error varies with the parameter value (skewness)

The BCa interval endpoints are percentiles of the bootstrap distribution, but at adjusted quantiles:

$$\alpha_1 = \Phi\left(\hat{z}_0 + \frac{\hat{z}_0 + z_{\alpha/2}}{1 - \hat{a}(\hat{z}_0 + z_{\alpha/2})}\right)$$

$$\alpha_2 = \Phi\left(\hat{z}_0 + \frac{\hat{z}_0 + z_{1-\alpha/2}}{1 - \hat{a}(\hat{z}_0 + z_{1-\alpha/2})}\right)$$

Where:
- $\hat{z}_0 = \Phi^{-1}\left(\frac{1}{B} \sum_{b=1}^B I(\hat{\beta}^{*}_{b,j} < \hat{\beta}_j)\right)$ is the bias correction
- $\hat{a}$ is the acceleration factor (estimated from jackknife or influence values)

**Properties:**
- Most accurate of the three methods
- Second-order accurate (errors shrink at rate $O(1/n)$)
- Computationally more complex
- Recommended for publication-quality inference

---

## 4. Bootstrap Limitations with Ridge

### The Double-Estimation Problem

The bootstrap procedure described above treats $\alpha$ as **fixed**. But in practice, $\alpha$ is itself estimated from the data — typically via cross-validation.

The true inference problem involves two sources of uncertainty:
1. **Coefficient uncertainty:** Given the true $\alpha$, $\hat{\beta}(\alpha)$ varies across samples
2. **Alpha uncertainty:** $\hat{\alpha}_{\text{CV}}$ varies across samples

The standard bootstrap (resample → fix $\alpha$ → fit ridge) captures only source (1). This means bootstrap confidence intervals may be **too narrow** — they do not reflect our uncertainty about $\alpha$ itself.

### Proposed Fixes

Several approaches attempt to account for $\alpha$ uncertainty, but none are universally adopted:

- **Double bootstrap:** Outer loop resamples the data, inner loop re-selects $\alpha$ via CV. Very computationally expensive ($B_1 \times B_2$ fits).
- **Nested CV + bootstrap:** Use a separate CV fold structure for $\alpha$ selection within each bootstrap iteration.
- **Bayesian approach:** Treat $\alpha$ as a hyperparameter with its own prior (see Section 9).

### Practical Impact

In most real-world datasets, the uncertainty from $\alpha$ estimation is smaller than the coefficient uncertainty, especially when:
- $n$ is large
- The CV curve has a sharp minimum (clear optimal $\alpha$)
- The signal-to-noise ratio is high

Nevertheless, it is important to **acknowledge** this limitation when reporting results.

---

## 5. Permutation Tests

Permutation tests provide a non-parametric way to test global null hypotheses without distributional assumptions.

### Testing $H_0: \beta = 0$ (Model Has No Predictive Power)

The null hypothesis is that the features have no relationship with the target — the model predictions are no better than chance.

**Algorithm:**

1. Fit ridge on the original data and compute the observed test statistic $T_{\text{obs}}$ (e.g., $R^2$ or negative MSE)

2. For $b = 1, \dots, B$:
   - Randomly permute the target vector $y$ to obtain $y^{(b)}$ (breaks any $X$-$y$ relationship)
   - Fit ridge (with the same $\alpha$) on $(X, y^{(b)})$
   - Compute the test statistic $T_b$ from this permuted fit

3. The (one-sided) $p$-value is:

$$p = \frac{1 + \sum_{b=1}^B I(T_b \geq T_{\text{obs}})}{B + 1}$$

The "+1" in both numerator and denominator ensures the $p$-value is never exactly zero (conservative correction).

### Why Permutation Tests Work

Under $H_0$, the distribution of $y$ is independent of $X$. Permuting $y$ simulates the null distribution of the test statistic. If the observed $T_{\text{obs}}$ is extreme compared to the permutation distribution, we reject $H_0$.

### Advantages and Limitations

**Advantages:**
- No distributional assumptions about $\varepsilon$
- Works with any estimator (ridge, lasso, elastic net, etc.)
- Exact finite-sample validity (not asymptotic) under exchangeability

**Limitations:**
- Tests the global null ($\beta = 0$), not individual coefficients
- May have low power if signal is concentrated in a few features (ridge spreads signal across many features)
- Computationally intensive (requires $B$ ridge fits)

---

## 6. Effective Degrees of Freedom

A fundamental concept in regularized regression: ridge uses **less than $p$ degrees of freedom** because it shrinks coefficients toward zero.

### Definition

The effective degrees of freedom for ridge regression with penalty $\alpha$ is:

$$\text{df}(\alpha) = \sum_{j=1}^p \frac{\lambda_j}{\lambda_j + \alpha} = \text{tr}\left(X(X^T X + \alpha I)^{-1} X^T\right) = \text{tr}(H_\alpha)$$

where $\lambda_1, \dots, \lambda_p$ are the eigenvalues of $X^T X$ and $H_\alpha = X(X^T X + \alpha I)^{-1} X^T$ is the ridge hat matrix.

### Intuition

Each eigenvalue ratio $\lambda_j / (\lambda_j + \alpha)$ lies in $(0, 1)$:
- If $\lambda_j$ is large (strong signal direction), the ratio is close to 1 — this direction is not heavily penalized
- If $\lambda_j$ is small (noise direction), the ratio is close to 0 — this direction is heavily shrunk

The sum of these ratios measures how many "effective parameters" the model uses.

### Boundary Cases

$$\lim_{\alpha \to 0} \text{df}(\alpha) = \sum_{j=1}^p \frac{\lambda_j}{\lambda_j + 0} = p \quad \text{(OLS — no shrinkage)}$$

$$\lim_{\alpha \to \infty} \text{df}(\alpha) = \sum_{j=1}^p \frac{\lambda_j}{\infty} = 0 \quad \text{(perfect shrinkage — intercept-only model)}$$

### Uses of Effective Degrees of Freedom

- **Model comparison:** AIC-type criteria ($\text{AIC} = n \log(\text{SSE}) + 2\,\text{df}(\alpha)$)
- **Variance estimation:** $\hat{\sigma}^2 = \|y - X\hat{\beta}(\alpha)\|^2 / (n - \text{df}(\alpha))$
- **Approximate inference:** Some methods use $\text{df}(\alpha)$ as the denominator degrees of freedom for approximate $t$-tests

---

## 7. Analytical Variance for Ridge

If we treat $\alpha$ as **fixed and known** (not estimated from data), we can derive the exact variance of $\hat{\beta}(\alpha)$.

### Derivation

Since $\hat{\beta}(\alpha) = (X^T X + \alpha I)^{-1} X^T y$, and $\text{Var}(y) = \sigma^2 I$:

$$\begin{aligned}
\text{Var}(\hat{\beta}(\alpha)) &= (X^T X + \alpha I)^{-1} X^T \cdot \text{Var}(y) \cdot X (X^T X + \alpha I)^{-1} \\
&= \sigma^2 (X^T X + \alpha I)^{-1} X^T X (X^T X + \alpha I)^{-1}
\end{aligned}$$

This is the **sandwich formula** (or "meat-hat" matrix).

### Properties of the Sandwich Variance

- Diagonal entries give $\text{Var}(\hat{\beta}_j(\alpha))$ — the variance of individual coefficients
- As $\alpha \to 0$, it reduces to $\sigma^2 (X^T X)^{-1}$ (the OLS variance)
- For $\alpha > 0$, the variance is **smaller** than OLS — this is the "variance reduction" part of the bias-variance tradeoff

### The Problem: Bias Is Missing from the Formula

The sandwich formula captures only the **variance** of $\hat{\beta}(\alpha)$. It does not account for the bias:

$$\text{MSE}(\hat{\beta}(\alpha)) = \underbrace{\text{Var}(\hat{\beta}(\alpha))}_{\text{known}} + \underbrace{\text{Bias}(\hat{\beta}(\alpha))^2}_{\text{unknown}}$$

The bias term $\alpha (X^T X + \alpha I)^{-1} \beta$ depends on the true $\beta$, which we do not know. This is why analytical confidence intervals are difficult — we would need to estimate the bias, introducing another layer of approximation.

### Practical Use

The sandwich formula is often used to produce "quick" standard errors for ridge coefficients, with the caveat that:
- They are conditional on $\alpha$
- They ignore bias
- They tend to underestimate the true MSE
- They should be interpreted with caution

---

## 8. Hypothesis Testing for Individual Coefficients

Testing $H_0: \beta_j = 0$ under ridge regression has **no exact finite-sample test**. However, several practical approaches exist.

### Approach 1: Bootstrap CI Check

If the bootstrap confidence interval for $\beta_j$ (using any method from Section 3) excludes zero, we reject $H_0$ at the corresponding level.

**Pros:** No distributional assumptions; captures bias (partially).\
**Cons:** Does not account for $\alpha$ uncertainty; computationally intensive.

### Approach 2: Permutation Test for Individual Coefficients

For each coefficient $\beta_j$:
- Permute $y$ $B$ times
- Compute $\hat{\beta}_j^{(b)}(\alpha)$ for each permutation
- $p$-value = proportion of $|\hat{\beta}_j^{(b)}| \geq |\hat{\beta}_j|$

**Pros:** Exact under $H_0$; no normality needed.\
**Cons:** $p$-value is for the full model, not specifically for $\beta_j$ in isolation (permuting $y$ breaks all $X$-$y$ relationships).

### Approach 3: Approximate $t$-Test

Compute the statistic:

$$t_j = \frac{\hat{\beta}_j(\alpha)}{\widehat{\text{SE}}_j}$$

where $\widehat{\text{SE}}_j$ is the square root of the $j$-th diagonal of the sandwich variance (Section 7). Approximate the null distribution as $t$ with $\text{df}(\alpha)$ degrees of freedom (from Section 6).

**Pros:** Fast; familiar $t$-test framework.\
**Cons:** Asymptotic approximation; ignores bias; degrees of freedom formula is heuristic.

### Approach 4: Significance Test with Modified SE

Some software (e.g., `lm.ridge` in R) computes $F_j = \hat{\beta}_j^2 / \widehat{\text{SE}}_j^2$ and compares it to an $F_{1, \text{df}(\alpha)}$ distribution. This is similar to Approach 3 but uses the $F$-distribution.

**Practical recommendation:** None of these methods are exact. Any reported $p$-values should be accompanied by a clear statement that they are **approximate** and should be interpreted cautiously.

---

## 9. Connections to Frequentist and Bayesian Perspectives

Ridge regression has a natural Bayesian interpretation that provides another route to inference.

### Ridge as Bayesian MAP

The ridge solution is the **maximum a posteriori (MAP)** estimate under the following model:

$$y|X,\beta,\sigma^2 \sim N(X\beta, \sigma^2 I)$$

$$\beta \sim N(0, \tau^2 I)$$

where $\tau^2 = \sigma^2 / \alpha$. The posterior is proportional to the likelihood times the prior:

$$\begin{aligned}
p(\beta|X,y) &\propto \underbrace{\exp\left(-\frac{1}{2\sigma^2}\|y - X\beta\|^2\right)}_{\text{likelihood}} \times \underbrace{\exp\left(-\frac{1}{2\tau^2}\|\beta\|^2\right)}_{\text{prior}} \\
&\propto \exp\left(-\frac{1}{2\sigma^2}\left(\|y - X\beta\|^2 + \alpha\|\beta\|^2\right)\right)
\end{aligned}$$

Maximizing the posterior (MAP) is equivalent to minimizing the ridge objective.

### Full Posterior (Known $\sigma^2$)

If we treat $\sigma^2$ as known (or estimate it separately), the full posterior of $\beta$ is multivariate normal:

$$\beta | X, y \sim N\left(\hat{\beta}(\alpha),\; \sigma^2 (X^T X + \alpha I)^{-1}\right)$$

### Credible Intervals vs. Confidence Intervals

From the Bayesian posterior, we can compute $100(1-\alpha)\%$ **credible intervals**:

$$\hat{\beta}_j(\alpha) \pm z_{\alpha/2} \cdot \sigma \sqrt{[(X^T X + \alpha I)^{-1}]_{jj}}$$

**Comparison with bootstrap CIs:**
- Bayesian credible intervals use the prior $N(0, \tau^2 I)$ to regularize
- Bootstrap CIs use the data distribution and resampling
- In practice, they often produce **numerically similar** intervals, especially when $n$ is large
- The interpretation differs: Bayesian intervals are statements about the posterior probability of $\beta$; frequentist intervals are about coverage across repeated sampling

### Choosing Between Perspectives

- **Frequentist (bootstrap):** Does not require specifying a prior distribution for $\beta$. Aligns with standard reporting conventions in many fields.
- **Bayesian (posterior):** Provides a principled way to account for $\alpha$ uncertainty by placing a hyperprior on $\alpha$. Enables full posterior inference (not just point estimates + intervals).

---

## 10. Practical Recommendations

### For Publications and Reports

1. **Report bootstrap confidence intervals** (BCa is best, percentile is acceptable). State the number of bootstrap replications and the method used.

2. **Use permutation tests for global significance.** Report the $p$-value alongside the permutation distribution visualization.

3. **Be transparent about $\alpha$ selection.** Clearly state that $\alpha$ was chosen via $k$-fold CV and that the reported intervals treat $\alpha$ as fixed. Acknowledge that this may lead to slightly anti-conservative intervals.

4. **Avoid relying on naive $p$-values.** Many software packages output $p$-values for ridge coefficients using OLS formulas — these are incorrect and should not be reported.

5. **When sample size is large** ($n \gg p$), ridge inference is easier: bootstrap CIs are narrower, bias is smaller, and the sandwich approximation is more reliable.

6. **When $p$ is large** (especially $p > n$), be very cautious. The bootstrap may have issues with resampling singularity (some bootstrap samples may have rank-deficient $X$). Consider the Bayesian approach with a proper prior.

### Honest Reporting

The most important principle: **report more uncertainty than you think.** If you must choose between two methods, lean toward the one that gives wider intervals. Ridge regression already reduces variance; the danger is *overconfidence* in biased estimates.

**Suggested reporting template:**

> "We fit ridge regression with $\alpha$ selected via 10-fold CV. Statistical inference was performed using the non-parametric bootstrap ($B = 5000$) with BCa confidence intervals. Reported $p$-values are from permutation tests ($B = 5000$). Note that these procedures treat $\alpha$ as fixed and thus may not fully reflect the uncertainty from tuning parameter selection."

---

## Summary

| Concept | Key Takeaway |
|---|---|
| OLS inference | Clean and exact — but breaks under ridge due to bias |
| Bootstrap | Workhorse for ridge inference; resample data, refit ridge, use empirical distribution |
| Bootstrap CIs | Percentile (simple), Normal approx (symmetry), BCa (best) |
| $\alpha$ uncertainty | Standard bootstrap ignores it — a known limitation |
| Permutation tests | Non-parametric global test; no distributional assumptions |
| Effective df | $\text{tr}(H_\alpha)$, ranges from $p$ ($\alpha=0$) to $0$ ($\alpha \to \infty$) |
| Sandwich variance | $\sigma^2 (X^T X + \alpha I)^{-1} X^T X (X^T X + \alpha I)^{-1}$, but misses bias |
| Individual CIs | No exact test exists; bootstrap CIs or approximate $t$-tests with $\text{df}(\alpha)$ |
| Bayesian view | Ridge = MAP under $N(0, \sigma^2/\alpha I)$ prior; posterior credible intervals |
| Best practice | Bootstrap CIs + permutation $p$-values; be transparent about limitations |
