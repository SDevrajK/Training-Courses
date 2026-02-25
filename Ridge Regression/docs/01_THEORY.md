# Lesson 1: Mathematical Background - OLS vs Ridge Regression

## Problem Setup

We have a dataset with:
- **n** observations (samples)
- **p** features (variables)
- Target variable **y** we want to predict

Arranged as:
- **X**: design matrix (n × p)
- **y**: target vector (n × 1)

We seek coefficients **β** that produce predictions **ŷ = Xβ**

---

## Ordinary Least Squares (OLS)

### Formulation

OLS minimizes the sum of squared residuals:

$$\min_{\beta} \text{SSE} = \min_{\beta} \|y - X\beta\|^2_2$$

Where $\|·\|_2$ denotes the L2 norm (Euclidean distance).

### Normal Equation Solution

Taking the derivative with respect to **β** and setting it to zero:

$$\frac{\partial}{\partial \beta} \|y - X\beta\|^2_2 = -2X^T(y - X\beta) = 0$$

This gives the **normal equation**:

$$X^T X \beta_{\text{OLS}} = X^T y$$

$$\beta_{\text{OLS}} = (X^T X)^{-1} X^T y$$

### Why OLS Fails: The High-Dimensional Problem (p >> n)

#### Issue 1: Matrix Singularity
When **p > n** (more features than samples):
- The matrix $(X^T X)$ is **(n × n)** in size
- But it has rank at most **n**, while we have **p > n** unknowns
- Result: $(X^T X)$ is **singular** (non-invertible) → solution doesn't exist

#### Issue 2: Multicollinearity
When features are highly correlated:
- $(X^T X)$ becomes **ill-conditioned** (nearly singular)
- Computing $(X^T X)^{-1}$ amplifies numerical errors
- Tiny changes in data → huge changes in $\beta_{\text{OLS}}$
- **Why this happens:** Correlated features cause small eigenvalues of $(X^T X)$, which create huge entries in its inverse

**Background: Eigenvalues and Singularity**

An eigenvalue $\lambda$ is a scaling factor: when the matrix multiplies certain vectors (eigenvectors), it just scales them by $\lambda$. The **determinant equals the product of all eigenvalues**:
$$\det(X^T X) = \lambda_1 \times \lambda_2 \times \cdots \times \lambda_p$$

A matrix is **singular** ($\det = 0$) if ANY eigenvalue equals 0. It's **near-singular** ($\det \approx 0$) if ANY eigenvalue is very small (e.g., 0.001).

**Why multicollinearity causes small eigenvalues:**

When features are redundant or highly correlated, they don't provide independent information. The Gram matrix $(X^T X)$ captures feature correlations. Redundancy means some "directions" in the data carry almost no information → those directions correspond to small eigenvalues.

**The Amplification Mechanism:**

The inverse contains reciprocals of eigenvalues: $(X^T X)^{-1} = U \Lambda^{-1} U^T$ where $\Lambda^{-1}$ has diagonal entries $\frac{1}{\lambda_i}$

When multicollinearity makes $\lambda_i$ very small (e.g., $\lambda = 0.001$), the reciprocal explodes:
$$\frac{1}{0.001} = 1000$$

These huge entries in $(X^T X)^{-1}$ get multiplied by $X^T y$ to compute $\beta$, causing coefficients to blow up. Even tiny changes in data (noise) get amplified 1000× through this inverse, making $\beta$ highly unstable.

#### Issue 3: Overfitting
OLS fits training data perfectly (achieves zero training error when p ≥ n), but:
- Captures noise rather than true signal
- Coefficients are extremely large in magnitude
- **Poor generalization to test data**

---

## Ridge Regression

### Formulation

Ridge adds an **L2 penalty** to the OLS objective:

$$\min_{\beta} \text{RSS}(\alpha) = \min_{\beta} \left\|y - X\beta\|^2_2 + \alpha \|β\|^2_2\right)$$

Where:
- $\alpha \geq 0$ is the **regularization parameter** (strength of penalty)
- $\|\beta\|^2_2 = \sum_{j=1}^{p} \beta_j^2$ is the sum of squared coefficients

**Intuition:** We allow slightly worse fit on training data (larger first term) in exchange for smaller coefficients (smaller second term).

### Closed-Form Solution

Taking the derivative and setting to zero:

$$\frac{\partial}{\partial \beta} \left(\|y - X\beta\|^2_2 + \alpha\|\beta\|^2_2\right) = -2X^T(y - X\beta) + 2\alpha\beta = 0$$

This gives:

$$(X^T X + \alpha I) \beta_{\text{Ridge}} = X^T y$$

$$\beta_{\text{Ridge}} = (X^T X + \alpha I)^{-1} X^T y$$

### Key Difference: The Regularization Term

Compare to OLS:

| Method | Solution |
|--------|----------|
| **OLS** | $(X^T X)^{-1} X^T y$ |
| **Ridge** | $(X^T X + \alpha I)^{-1} X^T y$ |

Adding **αI** to the diagonal of $(X^T X)$:
1. **Makes the matrix non-singular** even when p > n
2. **Improves conditioning** by adding α to all eigenvalues
3. **Stabilizes the inverse** → more stable coefficients

---

## How Ridge Solves Each Problem

### Problem 1: Singularity ✓ Solved

When p > n and $(X^T X)$ has rank < p:
- $(X^T X)$ has eigenvalues: $\lambda_1, \lambda_2, \ldots, \lambda_p$ where some $\lambda_i = 0$
- $(X^T X + \alpha I)$ has eigenvalues: $\lambda_1 + \alpha, \lambda_2 + \alpha, \ldots, \lambda_p + \alpha$
- All eigenvalues become $\geq \alpha > 0$ → invertible!

### Problem 2: Multicollinearity ✓ Solved

**The Problem:** Small eigenvalues create huge reciprocals in the inverse:
$$\text{OLS: } \frac{1}{\lambda_{\text{min}} = 0.001} = 1000 \quad \Rightarrow \quad \text{huge } (X^T X)^{-1} \text{ entries}$$

**The Solution:** Ridge shifts all eigenvalues up by $\alpha$:
$$\text{Ridge: } \frac{1}{\lambda_{\text{min}} + \alpha = 1.001} \approx 0.999 \quad \Rightarrow \quad \text{bounded } (X^T X + \alpha I)^{-1} \text{ entries}$$

The reciprocals stay bounded, preventing coefficient explosion.

We can also measure this by the **condition number**:
$$\text{condition number} = \frac{\lambda_{\text{max}}}{\lambda_{\text{min}}}$$

- Old: $\frac{1000}{0.001} = 1,000,000$ ← terrible conditioning
- New (with α=1): $\frac{1001}{1.001} \approx 1000$ ← much better

Better conditioning → stable inverse entries → stable coefficients

### Problem 3: Overfitting ✓ Solved (Trade-off)

Ridge trades two competing goals:
$$\min_{\beta} \underbrace{\|y - X\beta\|^2}_{\text{fit}} + \underbrace{\alpha\|\beta\|^2}_{\text{shrinkage}}$$

**Coefficient Shrinkage:** For features with small regression weights, ridge pushes coefficients toward zero. This:
- Reduces variance (less sensitivity to data noise)
- Adds small bias (biased toward zero)
- Improves test performance despite worse training fit

---

## The Bias-Variance Tradeoff

### OLS Perspective
- **Bias:** Zero (unbiased estimator)
- **Variance:** High (coefficients vary wildly across different samples)
- **Test Error:** High due to overfitting

### Ridge Perspective
- **Bias:** Non-zero (biased toward zero by amount determined by α)
- **Variance:** Low (coefficients are stable across samples)
- **Test Error:** Often lower despite bias, because variance reduction dominates

**Mathematically:**

$$\text{MSE} = \text{Bias}^2 + \text{Variance}$$

Ridge accepts small increase in Bias² in exchange for large decrease in Variance, yielding lower total MSE.

---

## Coefficient Shrinkage: Intuition

Ridge solutions are smaller in magnitude than OLS:

$$\|\beta_{\text{Ridge}}\|_2 \leq \|\beta_{\text{OLS}}\|_2$$

This happens because:
1. The penalty term $\alpha\|\beta\|^2$ grows with coefficient size
2. Ridge optimization must balance: "good fit" vs "small coefficients"
3. Non-essential coefficients (weak predictors) are driven toward zero
4. Important coefficients are preserved but shrunk

**Amount of shrinkage depends on α:**
- α = 0 → OLS (no shrinkage)
- α → ∞ → all coefficients → 0 (complete shrinkage)

---

## SVD Perspective (Advanced)

Using the Singular Value Decomposition of X = UDV^T:

**OLS solution:**
$$\beta_{\text{OLS}} = VD^{-1}U^Ty = \sum_{j=1}^{p} \frac{u_j^T y}{d_j} v_j$$

**Ridge solution:**
$$\beta_{\text{Ridge}} = V(D^2 + \alpha I)^{-1}DU^Ty = \sum_{j=1}^{p} \frac{d_j}{d_j^2 + \alpha} u_j^T y \, v_j$$

Key insight: Ridge applies **adaptive shrinkage**:
- Features with **large singular values** $d_j$ → shrinkage factor ≈ 1 (kept)
- Features with **small singular values** $d_j$ → shrinkage factor ≈ 0 (discarded)

This automatically down-weights noisy features!

---

## Connection to Visualizations

### Coefficient Magnitudes (Lesson 1, Step 6)
- **Why Ridge coefficients are smaller:** The $\alpha\|\beta\|^2$ penalty explicitly shrinks them
- **Why OLS coefficients are large:** No penalty; they're free to be as large as needed to fit training noise

### Coefficient Stability (Lesson 1, Step 5)
- **Why OLS coefficients vary:** Multicollinearities make $(X^T X)$ ill-conditioned
  - Different bootstrap samples → slightly different data → huge coefficient changes
- **Why Ridge coefficients are stable:** Adding αI improves conditioning
  - Different bootstrap samples → same regularization structure → small coefficient changes

### Prediction Performance (Lesson 1, Step 4)
- **Why Ridge generalizes better:** Doesn't overfit by fitting noise
- **Why OLS overfits:** No constraint on coefficient magnitude allows fitting of training noise

---

## Choosing α: Preview

The value of α is critical:

$$\beta_{\text{Ridge}}(\alpha) = (X^T X + \alpha I)^{-1} X^T y$$

- **α too small:** Ridge behaves like OLS (unstable, overfit)
- **α too large:** All coefficients → 0 (underfitting)
- **α optimal:** Balance between bias and variance

**Coming in Lesson 2:** How to visualize this trade-off
**Coming in Lesson 3:** How to find optimal α using cross-validation

---

## Summary Table

| Property | OLS | Ridge |
|----------|-----|-------|
| **Objective** | $\min \{\|y-X\beta\|^2\}$ | $\min \{\|y-X\beta\|^2 + \alpha\|\beta\|^2\}$ |
| **Solution** | $(X^TX)^{-1}X^Ty$ | $(X^TX + \alpha I)^{-1}X^Ty$ |
| **Bias** | 0 | Nonzero |
| **Variance** | High | Low |
| **Works when p > n?** | No (singular) | Yes ✓ |
| **Handles multicollinearity?** | No (unstable) | Yes ✓ |
| **Generalizes well?** | No (overfits) | Yes ✓ |

---

## Key Equations to Remember

1. **OLS:** $\beta = (X^TX)^{-1}X^Ty$
2. **Ridge objective:** $\min_\beta \|y - X\beta\|^2 + \alpha\|\beta\|^2$
3. **Ridge solution:** $\beta = (X^TX + \alpha I)^{-1}X^Ty$
4. **Bias-variance:** MSE = Bias² + Variance
