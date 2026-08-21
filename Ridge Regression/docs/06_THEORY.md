# Lesson 6: Mathematical Background — Time Series Ridge Regression & TRFs

## 1. Temporal Dependencies in Data

Standard regression assumes observations are **independent and identically distributed (i.i.d.)**. Time series data violates this assumption: the value at time $t$ depends on values at times $t-1, t-2, \ldots$ (autocorrelation).

For a time series $x(1), x(2), \ldots, x(T)$:

$$x(t) = f(x(t-1), x(t-2), \ldots) + \epsilon(t)$$

This temporal structure means:
- **OLS assumption violated:** Residuals are correlated, standard errors are wrong
- **Information is shared across time points:** You cannot treat each row of the design matrix as independent
- **Lagged dependencies must be modeled explicitly:** The solution is to expand each feature into multiple lagged copies

---

## 2. Lagged Features

The standard approach for time series regression is to create **lagged versions** of each predictor. For a univariate time series $x(t)$, the lagged feature vector at time $t$ is:

$$\mathbf{x}(t) = [x(t), x(t-1), \ldots, x(t-L+1)]^T$$

where $L$ is the **maximum lag** (the number of past time steps we include).

### Multivariate Extension

If we have $p$ original features $x_1, x_2, \ldots, x_p$, each is expanded into $L$ lagged versions:

| Original | Lag 0 | Lag 1 | ... | Lag $L-1$ |
|----------|-------|-------|-----|-----------|
| $x_1$    | $x_1(t)$ | $x_1(t-1)$ | ... | $x_1(t-L+1)$ |
| $x_2$    | $x_2(t)$ | $x_2(t-1)$ | ... | $x_2(t-L+1)$ |
| $\vdots$ | $\vdots$ | $\vdots$ | $\ddots$ | $\vdots$ |
| $x_p$    | $x_p(t)$ | $x_p(t-1)$ | ... | $x_p(t-L+1)$ |

The design matrix $X$ has $T - L + 1$ rows (valid time points after lagging) and $p \times L$ columns. Each row contains the stimulus history at a single time point.

---

## 3. The Temporal Response Function (TRF)

The TRF is the core model in time series neural encoding. It describes how a stimulus at past times contributes to the current neural response:

$$y(t) = \sum_{\tau=0}^{L-1} \beta(\tau) \, x(t-\tau) + \epsilon(t)$$

where:
- $y(t)$ is the response at time $t$ (e.g., neural firing rate, EEG voltage)
- $x(t-\tau)$ is the stimulus value $\tau$ time steps in the past
- $\beta(\tau)$ is the **TRF weight at lag $\tau$** — the contribution of the stimulus $\tau$ steps ago
- $\epsilon(t)$ is the residual (noise)

### Convolution Form

The TRF model is a discrete convolution of the stimulus with a temporal filter:

$$y = \beta * x + \epsilon$$

where $*$ denotes convolution. The TRF $\beta(\tau)$ is the **impulse response** of the system: it tells us how a brief pulse at time $t-\tau$ affects the response at time $t$.

---

## 4. Convolution Formulation as Ridge Regression

The TRF model is exactly a linear regression with a lagged design matrix. Writing it in matrix form:

$$\mathbf{y} = X \boldsymbol{\beta} + \boldsymbol{\epsilon}$$

where $X$ is the $(T-L+1) \times (pL)$ lagged design matrix and $\boldsymbol{\beta}$ is the $(pL) \times 1$ vector of TRF weights, arranged as:

$$\boldsymbol{\beta} = [\beta_1(0), \ldots, \beta_1(L-1), \beta_2(0), \ldots, \beta_p(L-1)]^T$$

Ridge regression solves this with the L2 penalty:

$$\hat{\boldsymbol{\beta}}(\alpha) = \arg\min_{\boldsymbol{\beta}} \left\{ \|\mathbf{y} - X\boldsymbol{\beta}\|^2_2 + \alpha \|\boldsymbol{\beta}\|^2_2 \right\}$$

with the closed-form solution:

$$\hat{\boldsymbol{\beta}}(\alpha) = (X^T X + \alpha I)^{-1} X^T \mathbf{y}$$

The estimated $\hat{\boldsymbol{\beta}}$ contains $p \times L$ entries forming the **estimated TRFs** — one per feature, each with $L$ lag weights.

---

## 5. Why Ridge is Essential for TRF Estimation

Lagged features are **highly correlated** by construction:
- $x(t)$ and $x(t-1)$ are nearly identical for smooth stimuli
- Adjacent lags share most of their information
- This creates **severe multicollinearity** in $X$

### Without Regularization (OLS)

$$\hat{\boldsymbol{\beta}}_{\text{OLS}} = (X^T X)^{-1} X^T \mathbf{y}$$

The Gram matrix $X^T X$ is ill-conditioned due to lag correlations. Small eigenvalues in $X^T X$ produce huge entries in its inverse. The resulting TRF is **extremely noisy** — adjacent lag weights oscillate wildly, and the estimated response function is dominated by noise rather than signal.

### With Ridge Regularization

$$\hat{\boldsymbol{\beta}}(\alpha) = (X^T X + \alpha I)^{-1} X^T \mathbf{y}$$

Adding $\alpha I$ shifts all eigenvalues upward, bounding the inverse. This:
- **Stabilizes adjacent lag weights** — correlated lags are shrunk together
- **Produces smooth, interpretable TRFs** — the temporal filter becomes physiologically plausible
- **Prevents overfitting** — without it, the model fits noise in individual time points

**Without ridge, TRF estimation is essentially unusable for noisy neural data.**

---

## 6. Time Series Cross-Validation

Standard $k$-fold cross-validation randomly shuffles data into folds. This **destroys temporal structure**: a model trained on fold 1-4 and tested on fold 5 is using future data to predict the past.

### TimeSeriesSplit (Expanding Window)

For fold $k$, the train-test split is:

$$\text{Train: } [1, t_k], \quad \text{Test: } (t_k, t_k + h]$$

where:
- $h$ is the test window size (e.g., one block of consecutive time points)
- $t_k$ is the cutoff for fold $k$
- The training set **grows** with each fold (expanding window)

| Fold | Train indices | Test indices |
|------|--------------|--------------|
| 1 | $[1, t_1]$ | $(t_1, t_1 + h]$ |
| 2 | $[1, t_2]$ | $(t_2, t_2 + h]$ |
| 3 | $[1, t_3]$ | $(t_3, t_3 + h]$ |
| $\vdots$ | $\vdots$ | $\vdots$ |

### Why This Works

TimeSeriesSplit evaluates the model's ability to **predict the future from the past** — which is the realistic use case. The model never sees future data during training, so performance estimates are unbiased.

---

## 7. Data Leakage in Time Series

If you apply standard $k$-fold CV to time series data:

### The Problem

Suppose you have 10 seconds of EEG data and fold 5 contains seconds 5-6 (test) while training on seconds 1-5 and 6-10. The model sees second 7 during training and is tested on second 5. Since EEG is autocorrelated, second 7 contains information about second 5. The model can "predict" the past from the future — trivially easy when the signal is smooth.

### Consequences

- **Optimistically biased performance estimate** — test error appears artificially low
- **Hyperparameter $\alpha$ selected is wrong** — it overfits to temporal leakage
- **Model doesn't generalize** — to new, non-overlapping recordings, performance collapses

### The Fix

**Never shuffle time points.** Always maintain temporal order. TimeSeriesSplit ensures that for every prediction, the model only has access to data from earlier time points.

---

## 8. Interpreting TRFs

A well-estimated TRF reveals the temporal dynamics of the stimulus-response relationship:

### Sign

- **$\beta(\tau) > 0$:** Stimulus at lag $\tau$ **increases** the response (excitatory)
- **$\beta(\tau) < 0$:** Stimulus at lag $\tau$ **decreases** the response (suppressive/inhibitory)

### Peak Latency

The lag $\tau^*$ where $|\beta(\tau)|$ is maximized indicates the **time delay** of the neural response:

$$\tau^* = \arg\max_{\tau} |\beta(\tau)|$$

Example: In auditory cortex, the TRF typically peaks at $\tau \approx 100\text{ ms}$, reflecting the time it takes for sound to travel from the ear to auditory cortex.

### Temporal Integration Window

The range of lags where $\beta(\tau) \neq 0$ defines the **temporal window of integration** — how far back in time the stimulus influences the current response.

For a sensory system:
- **Short window** ($\sim$50-100 ms): Fast, transient responses (e.g., early visual cortex)
- **Long window** ($\sim$200-500 ms): Sustained, integrative processing (e.g., language, music)

### Smoothness of the TRF

A physiologically plausible TRF should be **smooth** — adjacent lags should have similar weights. Noisy, jagged TRFs are a sign of:
- Insufficient regularization ($\alpha$ too small)
- Too few training data
- Overfitting to noise

---

## 9. Forward vs Backward Models

### Forward (Encoding) Model

The TRF as presented is a **forward model**:

$$y(t) = \sum_{\tau} \beta(\tau) x(t-\tau) + \epsilon(t)$$

**Direction:** Stimulus $\rightarrow$ Brain response
**Goal:** Predict neural activity from stimuli
**Use case:** Understanding how the brain represents sensory input

### Backward (Decoding) Model

A **backward model** reverses the relationship — it reconstructs the stimulus from the neural response:

$$x(t) = \sum_{\tau} \gamma(\tau) y(t-\tau) + \epsilon(t)$$

**Direction:** Brain response $\rightarrow$ Stimulus
**Goal:** Reconstruct what stimulus was presented from neural data
**Use case:** Brain-computer interfaces, speech decoding from ECoG

### Ridge in Both Cases

Both forward and backward models involve the same lagged-design structure and suffer from the same multicollinearity. Ridge regularization is essential for both:

$$\hat{\boldsymbol{\beta}}_{\text{forward}} = (X^T X + \alpha I)^{-1} X^T \mathbf{y}$$

$$\hat{\boldsymbol{\gamma}}_{\text{backward}} = (Y^T Y + \alpha I)^{-1} Y^T \mathbf{x}$$

where $Y$ is the lagged neural response matrix.

---

## 10. Connection to Lesson 7 (EEG)

Lesson 7 extends the TRF to **multiple response channels** — the multivariate TRF (mTRF). For EEG data with $C$ channels:

$$y_c(t) = \sum_{\tau=0}^{L-1} \beta_c(\tau) \, x(t-\tau) + \epsilon_c(t), \quad c = 1, 2, \ldots, C$$

Each channel $c$ has its own TRF $\beta_c(\tau)$. The full model estimates $C \times L$ parameters simultaneously:

| Channel | Lag 0 | Lag 1 | ... | Lag $L-1$ |
|---------|-------|-------|-----|-----------|
| Channel 1 | $\beta_1(0)$ | $\beta_1(1)$ | ... | $\beta_1(L-1)$ |
| Channel 2 | $\beta_2(0)$ | $\beta_2(1)$ | ... | $\beta_2(L-1)$ |
| $\vdots$ | $\vdots$ | $\vdots$ | $\ddots$ | $\vdots$ |
| Channel C | $\beta_C(0)$ | $\beta_C(1)$ | ... | $\beta_C(L-1)$ |

### Why Ridge is Even More Critical Here

With 64 EEG channels and $L=200$ lags (200 ms at 1000 Hz sampling):

$$p \times L = 1 \times 200 = 200 \text{ parameters (univariate)}$$

$$C \times L = 64 \times 200 = 12{,}800 \text{ parameters (multivariate)}$$

The mTRF has far more parameters than the univariate TRF, and the channels themselves are correlated (nearby electrodes measure overlapping neural activity). Ridge regularization is **absolutely essential** to prevent overfitting and produce interpretable spatiotemporal response profiles.

### Channel-Wise Regularization

In practice, the same $\alpha$ is often used for all channels (selected via time series CV on a held-out set), but the approach can be extended to channel-specific or spatially regularized penalties:

$$\min_{\{\beta_c\}} \sum_{c=1}^C \left[ \|y_c - X\beta_c\|^2_2 + \alpha \|\beta_c\|^2_2 \right]$$

Each channel's TRF is estimated independently but with the same regularization strength, producing a **smooth spatiotemporal map** of stimulus processing across the scalp.

---

## Summary

| Concept | Key Equation | Purpose |
|---------|-------------|---------|
| **Lagged design matrix** | $\mathbf{x}(t) = [x(t), \ldots, x(t-L+1)]^T$ | Capture temporal dependencies |
| **TRF model** | $y(t) = \sum_{\tau} \beta(\tau) x(t-\tau) + \epsilon(t)$ | Model stimulus → response mapping |
| **Ridge TRF** | $\hat{\beta} = (X^T X + \alpha I)^{-1} X^T y$ | Stabilize estimate via L2 penalty |
| **TimeSeriesSplit** | Train $[1, t_k]$, Test $(t_k, t_k + h]$ | Prevent temporal data leakage |
| **mTRF** | $y_c(t) = \sum_{\tau} \beta_c(\tau) x(t-\tau)$ | Extend TRF to multiple channels |

Ridge regression makes TRF estimation feasible by handling the multicollinearity inherent in lagged features — without it, the estimated temporal response functions would be dominated by noise and physiologically uninterpretable.
