# Lesson 4: Mathematical Background — Ridge vs Lasso vs ElasticNet

## 1. The Three Penalty Functions

All three methods modify the OLS objective by adding a penalty term, but each uses a different form:

### Ridge Regression (L2)

$$\min_{\beta} \; \|y - X\beta\|^2 + \alpha \sum_{j=1}^{p} \beta_j^2$$

Penalty: $\alpha \|\beta\|_2^2 = \alpha \sum \beta_j^2$

### Lasso Regression (L1)

$$\min_{\beta} \; \|y - X\beta\|^2 + \alpha \sum_{j=1}^{p} |\beta_j|$$

Penalty: $\alpha \|\beta\|_1 = \alpha \sum |\beta_j|$

### ElasticNet (L1 + L2)

$$\min_{\beta} \; \|y - X\beta\|^2 + \alpha \Big( \rho \sum_{j=1}^{p} |\beta_j| + \frac{1-\rho}{2} \sum_{j=1}^{p} \beta_j^2 \Big)$$

Penalty: $\alpha \big( \rho \|\beta\|_1 + \frac{1-\rho}{2} \|\beta\|_2^2 \big)$

Where:
- $\alpha \geq 0$ controls the **total regularization strength**
- $\rho \in [0, 1]$ (called `l1_ratio` in scikit-learn) controls the **mixing** between L1 and L2

---

## 2. Geometric Interpretation (Constraint Form)

Each penalized objective has an equivalent **constraint formulation**:

| Method | Optimization | Constraint |
|--------|-------------|------------|
| **Ridge** | $\min \|y - X\beta\|^2$ s.t. | $\|\beta\|_2 \leq t$ |
| **Lasso** | $\min \|y - X\beta\|^2$ s.t. | $\|\beta\|_1 \leq t$ |

For every $\alpha$ there exists a corresponding $t$ such that the two formulations produce the same solution.

### Visualizing in 2D ($\beta_1, \beta_2$)

```
            β₂                      β₂
            │                       │
           ╱│╲                      │
          ╱ │ ╲                    ╱ │ ╲
         ╱  │  ╲     ┌──── elliptical contours
        ╱   │   ╲   │    of SSE
       ╱    │    ╲  │
      ╱     │     ╲│
──╂──┼──╂──┼───────╂── β₁    ──╂──●──╂───╂── β₁
      │    ╱     ○←ridge        │  ╱     │
       │   ╱   solution         │ ╱      │
        │  ╱                    │╱       │
         │ ╱                    │        │
         │╱                     │        │
                                │
     L2 ball (circle)         L1 ball (diamond)
```

- **L2 constraint (circle):** The solution is where the elliptical contour of the loss touches the circle. This point generally has $\beta_1 \neq 0$ and $\beta_2 \neq 0$.
- **L1 constraint (diamond):** The diamond has **corners at the axes**. The elliptical contour can touch at a corner, making one coefficient exactly zero.

---

## 3. Why L1 Induces Sparsity

### KKT Conditions for Lasso

The Lasso objective is not differentiable at $\beta_j = 0$ due to the absolute value. We use **subgradients**:

$$0 \in -2 X^T(y - X\beta) + \alpha \cdot \partial \|\beta\|_1$$

where the subgradient of $|\beta_j|$ is:
- $\text{sign}(\beta_j)$ if $\beta_j \neq 0$
- $[-1, 1]$ if $\beta_j = 0$

### The Sparsity Mechanism

For a given feature $j$, let $r_{-j} = y - \sum_{k \neq j} X_{:,k} \beta_k$ be the partial residual. The optimality condition gives:

$$\beta_j = \frac{S(2 X_{:,j}^T r_{-j}, \alpha)}{2 \|X_{:,j}\|^2}$$

where $S(z, \gamma) = \text{sign}(z)(|z| - \gamma)_+$ is the **soft-thresholding operator**.

If $|2 X_{:,j}^T r_{-j}| \leq \alpha$, then $\beta_j = 0$ **exactly**. The L1 penalty creates a "dead zone" around zero where coefficients are set to zero.

### Geometric Intuition

The elliptical contour of the SSE touches the L1 diamond at a **corner** (axis intersection). At that point, one coordinate is zero. In high dimensions, the diamond has many corners (one per axis, plus combinations), making sparse solutions likely.

---

## 4. Why L2 Does Not Induce Sparsity

### Smoothness of the L2 Ball

The L2 penalty $\|\beta\|_2^2$ is differentiable everywhere. The constraint region is a **sphere** — a smooth surface with no corners. The elliptical contour of the loss touches this sphere at a point where **all coordinates are non-zero** (with probability 1).

### Closed-Form Solution

Because the objective is quadratic and differentiable, we can derive an analytic solution:

$$\frac{\partial}{\partial \beta} \big( \|y - X\beta\|^2 + \alpha \|\beta\|^2 \big) = -2X^T(y - X\beta) + 2\alpha\beta = 0$$

$$(X^T X + \alpha I)\beta = X^T y$$

$$\hat{\beta}_{\text{ridge}} = (X^T X + \alpha I)^{-1} X^T y$$

This closed form exists because adding $\alpha I$ to $X^T X$ keeps the problem **strictly convex and quadratic** — a unique solution exists and is computable directly.

---

## 5. The Lasso Has No Closed-Form Solution

The L1 penalty breaks the differentiability needed for a direct matrix solution. While the Lasso problem is convex, there is no closed-form expression for $\hat{\beta}_{\text{lasso}}$ in terms of $X$ and $y$.

### Standard Solvers

| Algorithm | Description |
|-----------|-------------|
| **Coordinate Descent** | Optimize one coefficient at a time while holding others fixed. Each update uses the soft-thresholding formula. This is scikit-learn's default. |
| **LARS (Least Angle Regression)** | A forward stagewise algorithm that computes the full solution path efficiently for $p \leq n$. |
| **ADMM** | Alternating Direction Method of Multipliers — splits the objective into separable subproblems. |
| **ISTA / FISTA** | Proximal gradient methods. FISTA (Fast ISTA) accelerates convergence. |

Scikit-learn uses **coordinate descent** (implemented in Cython in `sklearn.linear_model._cd_fast`) because it scales well to large datasets and handles both Lasso and ElasticNet efficiently.

### Why No Closed Form

If we try to take the gradient and set to zero, we get:

$$-2X^T(y - X\beta) + \alpha \cdot s = 0, \quad s_j \in \partial |\beta_j|$$

The subgradient $s_j$ depends on whether $\beta_j$ is zero, positive, or negative — which is unknown ahead of time. This "if-else" structure prevents a single matrix formula.

---

## 6. ElasticNet: Combining L1 and L2

### The Objective

$$\min_{\beta} \; \|y - X\beta\|^2 + \alpha \Big( \rho \|\beta\|_1 + \frac{1-\rho}{2} \|\beta\|_2^2 \Big)$$

### The Grouping Effect

A key weakness of Lasso: when features are highly correlated, Lasso tends to **pick one arbitrarily** from the group and set the others to zero. ElasticNet solves this by adding the L2 term:

- **L1 component** drives the overall solution toward sparsity
- **L2 component** encourages correlated features to have similar coefficients (the "grouping effect")

**Formally** (Zou & Hastie, 2005): For standardized data, if $\beta_i, \beta_j > 0$, then

$$|\hat{\beta}_i - \hat{\beta}_j| \leq \frac{\|y\|}{\alpha(1-\rho)} \sqrt{2(1 - \rho_{ij})}$$

where $\rho_{ij}$ is the correlation between features $i$ and $j$. As correlation increases ($\rho_{ij} \to 1$), the coefficient difference shrinks to zero — they are selected or dropped together.

### Why ElasticNet Works Better for Correlated Groups

| Method | Behavior with correlated features |
|--------|----------------------------------|
| **Ridge** | Shrinks all correlated features together (no sparsity) |
| **Lasso** | Picks one from the group, zeros rest (unstable) |
| **ElasticNet** | Selects or drops the group as a whole (stable + sparse) |

---

## 7. When to Use Each Method

### Ridge Regression (L2)

| Scenario | Reason |
|----------|--------|
| All features are potentially relevant | Dense signal, no need for feature selection |
| p >> n but all features matter | Ridge still works (adds $\alpha I$ to make $X^T X$ invertible) |
| Multicollinearity is present | Ridge shrinks correlated coefficients together |
| Prediction accuracy is the only goal | Ridge often has lower variance than Lasso for dense signals |

**Use Ridge when:** You believe every feature has some signal and you want stable predictions.

### Lasso Regression (L1)

| Scenario | Reason |
|----------|--------|
| Only a few features are relevant | Sparse signal — Lasso zeros out irrelevant ones |
| Feature selection / interpretation desired | Lasso produces a sparse model you can interpret |
| Many irrelevant features | Lasso automatically removes them |

**Use Lasso when:** You believe most features are noise and you want a simple, interpretable model.

### ElasticNet

| Scenario | Reason |
|----------|--------|
| Correlated features + want sparsity | Grouping effect + feature selection — best of both |
| Genomics (thousands of correlated genes) | Classic application — correlated gene pathways selected together |
| You don't know if signal is dense or sparse | Let $\rho$ be tuned via cross-validation |
| More features than samples (p >> n) | More stable than Lasso alone |

**Use ElasticNet when:** You have correlated features, want sparsity, and can afford to tune two parameters.

---

## 8. Degrees of Freedom

Degrees of freedom (df) quantifies the **effective number of parameters** used by a model — important for model comparison and information criteria (AIC, BIC).

### Ridge

For ridge regression, the df at a given $\alpha$ is:

$$\text{df}_{\text{ridge}}(\alpha) = \sum_{j=1}^{p} \frac{d_j^2}{d_j^2 + \alpha}$$

where $d_j$ are the singular values of $X$.

- When $\alpha = 0$: $\text{df} = p$ (all parameters active, like OLS)
- When $\alpha \to \infty$: $\text{df} \to 0$ (all parameters shrunk to zero)
- In between: df shrinks smoothly, with directions of low variance penalized more

### Lasso

For Lasso, an unbiased estimate of the degrees of freedom is:

$$\text{df}_{\text{lasso}} = \text{number of non-zero coefficients}$$

This is **exact** (unbiased) under certain regularity conditions (Zou, Hastie, Tibshirani, 2007). The Lasso actively sets coefficients to zero, and each non-zero coefficient counts as one degree of freedom.

### ElasticNet

The effective df for ElasticNet lies **between** Lasso and Ridge:

- $\rho = 1$ (pure Lasso): df = number of non-zero coefficients
- $\rho = 0$ (pure Ridge): df = $\sum d_j^2/(d_j^2 + \alpha)$
- $0 < \rho < 1$: approximately the number of non-zero coefficients, adjusted for the grouping effect (correlated groups use slightly fewer effective df than their count)

---

## 9. Tuning the Mixing Parameter $\rho$ (l1_ratio)

ElasticNet has **two hyperparameters**:

| Parameter | Role | Range |
|-----------|------|-------|
| $\alpha$ | Total regularization strength | $[0, \infty)$ |
| $\rho$ (l1_ratio) | Mixing between L1 and L2 | $[0, 1]$ |

### Effect of $\rho$

- $\rho = 1$ → pure Lasso
- $\rho = 0$ → pure Ridge
- $\rho = 0.5$ → equal L1 and L2 contributions
- $\rho = 0.2$ → mostly Ridge with a touch of Lasso (mild sparsity + grouping)

### Tuning Strategy

**Option 1: Cross-validate over both**
```python
param_grid = {
    'alpha': np.logspace(-3, 1, 50),
    'l1_ratio': [0.1, 0.3, 0.5, 0.7, 0.9, 1.0]
}
```

**Option 2: Set $\rho$ by domain knowledge**
- If you know the signal is sparse, set $\rho$ high (close to 1)
- If you know features are highly correlated, set $\rho$ low (0.2–0.5)
- If you want stability without sparsity, set $\rho = 0$ (Ridge)

**Option 3: Hierarchical tuning**
1. First explore $\alpha$ with a fixed $\rho$ (e.g., 0.5)
2. Then refine $\rho$ around the optimal $\alpha$ region

---

## 10. Key References

- **Tibshirani, R.** (1996). "Regression Shrinkage and Selection via the Lasso." *Journal of the Royal Statistical Society, Series B*, 58(1), 267–288. — The original Lasso paper. Introduced L1 regularization for regression, showing its variable selection property.

- **Zou, H. & Hastie, T.** (2005). "Regularization and Variable Selection via the Elastic Net." *Journal of the Royal Statistical Society, Series B*, 67(2), 301–320. — Introduced ElasticNet. Proved the grouping effect and showed that combining L1 + L2 penalties outperforms Lasso on correlated data.

- **Hastie, T., Tibshirani, R., & Friedman, J.** (2009). *The Elements of Statistical Learning* (2nd ed.). Springer. — Chapters 3 (Shrinkage Methods) and 18 (High-Dimensional Problems). Contains the geometric interpretation of L1 vs L2 constraints, the bias-variance analysis, and degrees of freedom derivations. The circle-and-diamond diagram originates here.

- **Zou, H., Hastie, T., & Tibshirani, R.** (2007). "On the Degrees of Freedom of the Lasso." *The Annals of Statistics*, 35(5), 2173–2192. — Proves that the number of non-zero coefficients is an unbiased estimate of Lasso's degrees of freedom.

---

## Summary Table

| Property | Ridge (L2) | Lasso (L1) | ElasticNet |
|----------|-----------|------------|------------|
| **Penalty** | $\alpha \sum \beta_j^2$ | $\alpha \sum |\beta_j|$ | $\alpha (\rho \|\beta\|_1 + \frac{1-\rho}{2}\|\beta\|_2^2)$ |
| **Closed-form solution?** | Yes | No | No |
| **Sparsity?** | No | Yes | Yes (controlled by $\rho$) |
| **Grouping effect?** | Yes | No | Yes |
| **Degrees of freedom** | $\sum d_j^2/(d_j^2+\alpha)$ | \# non-zero coefs | Between Ridge and Lasso |
| **Best when…** | Dense signal, all features matter | Sparse signal, feature selection | Correlated groups + sparsity |
