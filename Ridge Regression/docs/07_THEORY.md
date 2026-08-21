# Lesson 7 — Mathematical Background: Multivariate Temporal Response Functions (mTRF)

## 7.1 The Neuroscience Problem

A central question in cognitive neuroscience is: *How does a continuous, naturalistic stimulus predict ongoing brain activity?*

When a subject listens to a story, the acoustic waveform of speech enters the ear, is transduced by the cochlea, and propagates through the auditory pathway to the cortex. The EEG recorded at the scalp reflects the summed electrical activity of millions of neurons responding to this stimulus — but with **temporal delays** (latencies) that vary by brain region:

| Modality | Typical latency range |
|---|---|
| Auditory cortex | 50–300 ms |
| Visual cortex | 60–200 ms |
| Higher-order / frontal | 150–400 ms |

We need a model that captures these delays explicitly. The input is a known stimulus $s(t)$ (e.g., the speech envelope), and the output is the EEG signal $y(t)$ measured at one or more electrodes. The goal is to estimate, at each time lag $\tau$, how much the stimulus at $t-\tau$ contributes to the brain response at time $t$.

This is fundamentally a **system identification** problem: given input and output signals, identify the impulse response function of the linear system (the brain).

---

## 7.2 From TRF to mTRF

### 7.2.1 Univariate TRF

For a single EEG channel, the **Temporal Response Function** (TRF) assumes a linear convolutional model:

$$
y(t) = \sum_{\tau=0}^{L-1} \beta(\tau) \, s(t-\tau) + \epsilon(t), \qquad t = L, L+1, \ldots, T
$$

where:

- $y(t)$ is the EEG voltage at time $t$ (single channel),
- $s(t)$ is the stimulus value at time $t$,
- $\beta(\tau)$ is the TRF coefficient at lag $\tau$ — the weight applied to the stimulus $\tau$ samples in the past,
- $L$ is the maximum lag (the duration of the temporal integration window),
- $\epsilon(t)$ is Gaussian noise.

This is equivalent to a standard linear regression problem once the stimulus is expanded into a **lagged design matrix** (see §7.3).

### 7.2.2 The Multivariate Extension (mTRF)

EEG records from $C$ channels simultaneously. Different channels capture different neural sources with different temporal response profiles. The **multivariate TRF** extends the model to all channels:

$$
y_c(t) = \sum_{\tau=0}^{L-1} \beta_c(\tau) \, s(t-\tau) + \epsilon_c(t), \qquad c = 1, \ldots, C
$$

In matrix form:

$$
Y = X B + E
$$

where:

- $Y$ is $(T-L+1) \times C$ — each column is one channel's response,
- $X$ is $(T-L+1) \times L$ — the lagged design matrix (shared across channels),
- $B$ is $L \times C$ — each **column** $B_{:,c} = \beta_c$ is one channel's TRF,
- $E$ is $(T-L+1) \times C$ — noise.

The key insight: all channels share the **same design matrix** $X$, but each channel has its own coefficient vector. This makes the mTRF computationally efficient — the expensive matrix inversion is shared.

---

## 7.3 The Lagged Design Matrix for mTRF

Given a stimulus vector $s \in \mathbb{R}^T$ and a maximum lag $L$, the lagged design matrix $X \in \mathbb{R}^{(T-L+1) \times L}$ is constructed as:

$$
X = \begin{bmatrix}
s(L)     & s(L-1)   & \cdots & s(1)     \\
s(L+1)   & s(L)     & \cdots & s(2)     \\
\vdots   & \vdots   & \ddots & \vdots   \\
s(T)     & s(T-1)   & \cdots & s(T-L+1)
\end{bmatrix}
$$

Each row $t$ contains the stimulus values at lags $0, 1, \ldots, L-1$ relative to time $t$:

$$
X_{t,\tau+1} = s(t - \tau), \qquad \tau = 0, \ldots, L-1
$$

The response matrix $Y \in \mathbb{R}^{(T-L+1) \times C}$ is simply the EEG data trimmed to the same time range:

$$
Y_{t,c} = y_c(t+L), \qquad t = 1, \ldots, T-L+1
$$

The model $Y = XB$ can now be solved as a multivariate linear regression.

---

## 7.4 Ridge Solution for mTRF

Because channels are conditionally independent given $X$, the mTRF can be solved **channel-by-channel**. For channel $c$, the ridge estimate is:

$$
\hat{\beta}_c = (X^T X + \alpha I)^{-1} X^T y_c
$$

where $\alpha > 0$ is the ridge penalty controlling the $L_2$ shrinkage.

### 7.4.1 Computational trick

The term $(X^T X + \alpha I)^{-1} X^T$ does **not** depend on $c$. It can be computed once and applied to every column of $Y$:

$$
\hat{B} = (X^T X + \alpha I)^{-1} X^T Y
$$

This is the full mTRF coefficient matrix ($L \times C$), where $B_{:,c} = \hat{\beta}_c$. For $C = 64$ channels and a single $X$, this means one $L \times L$ matrix inversion instead of $C$ separate inversions.

### 7.4.2 Selecting $\alpha$

In practice, the same $\alpha$ is used across all channels. It is selected via cross-validation on a subset of channels (e.g., 3–5 channels) or on the concatenated response. The $\alpha$ that minimises the average CV error across the sampled channels is then applied to all $C$ channels.

---

## 7.5 Why mTRF is High-Dimensional

Consider a typical experiment:

| Parameter | Value |
|---|---|
| Channels $C$ | 64 |
| Maximum lag $L$ | 200 (200 ms at 1000 Hz) |
| TRF coefficients | $64 \times 200 = 12,800$ |
| Trials | 50 |
| Time points per trial | 1000 |
| Total time points $T$ | $50 \times 1000 = 50,000$ |
| Usable time points | $50,000 - 200 + 1 = 49,801$ |

The ratio of samples to parameters is $49,801 / 12,800 \approx 3.9$ — manageable, but the lagged features are **highly multicollinear** (adjacent time points in a speech envelope are autocorrelated). This multicollinearity inflates the variance of OLS estimates. Ridge regression mitigates this by shrinking coefficients and stabilising the $(X^T X)^{-1}$ inversion.

---

## 7.6 The Stimulus Envelope

For natural speech, the raw audio waveform $x(t)$ is not a good predictor of EEG. The brain primarily tracks the **amplitude envelope** — the slow fluctuations in acoustic energy over time.

A standard approach uses the **Hilbert transform** to extract the envelope:

$$
s(t) = \sqrt{\mathcal{H}[x(t)]^2 + x(t)^2}
$$

where $\mathcal{H}[x(t)]$ is the Hilbert transform of $x(t)$. The result $s(t)$ is the instantaneous amplitude (the analytic magnitude).

The envelope is typically:

- Downsampled to match the EEG sampling rate (e.g., 1000 Hz),
- Low-pass filtered at ~30 Hz (the range of the cortical tracking of speech),
- Optionally compressed (e.g., by taking the $n$-th root) to reduce the dynamic range.

In this tutorial, a **synthetic envelope** is used in place of real speech processing, so these steps are simulated rather than performed on real audio.

---

## 7.7 EEG Preprocessing for mTRF

Real EEG data requires several preprocessing steps before mTRF estimation:

1. **Bandpass filter** — 0.5–30 Hz (typical for speech-tracking studies; removes slow drift and high-frequency noise).
2. **Epoching** — Segment continuous data into trials around stimulus onset.
3. **Baseline correction** — Subtract the mean of a pre-stimulus window from each trial.
4. **Artifact rejection** — Remove trials contaminated by eye blinks, muscle activity, or electrode jumps (via thresholding, ICA, or FASTER).
5. **Rereferencing** — Convert to average reference or linked-mastoids.

The tutorial uses **synthetic data** that bypasses all of these steps. In a real analysis, preprocessing quality is the single largest factor influencing mTRF reliability.

---

## 7.8 Interpreting mTRF Results

The estimated TRF for channel $c$ is:

$$
\hat{\beta}_c(\tau), \qquad \tau = 0, \ldots, L-1
$$

**Interpretation:**

- $\hat{\beta}_c(\tau) > 0$: a larger stimulus value at time $t-\tau$ predicts a **larger** (more positive) EEG voltage at time $t$.
- $\hat{\beta}_c(\tau) < 0$: a larger stimulus at $t-\tau$ predicts a **smaller** (more negative) voltage at $t$.
- $\hat{\beta}_c(\tau) \approx 0$: the stimulus at lag $\tau$ does not predict the response at channel $c$.

### 7.8.1 Topographic maps

For a fixed lag $\tau$, the vector $[\hat{\beta}_1(\tau), \hat{\beta}_2(\tau), \ldots, \hat{\beta}_C(\tau)]^T$ can be interpolated onto a scalp map. These **topographic plots** reveal which brain regions respond at each latency.

Typical findings for speech:

| Latency | Topography | Interpretation |
|---|---|---|
| ~50 ms | Temporal (auditory) | Early auditory evoked response |
| ~100 ms | Bilateral temporal | Auditory cortex (N1-like) |
| ~200 ms | Frontal-central | Higher-order / phonological processing |

### 7.8.2 The TRF waveform

Plotting $\hat{\beta}_c(\tau)$ vs. $\tau$ for a single channel reveals the channel's temporal impulse response. Peaks in this waveform correspond to latencies where the stimulus maximally predicts neural activity.

---

## 7.9 Model Evaluation

### 7.9.1 Per-channel $R^2$

For a held-out test set (or via cross-validation), the prediction accuracy for channel $c$ is:

$$
R^2_c = 1 - \frac{\sum_{t} (y_c(t) - \hat{y}_c(t))^2}{\sum_{t} (y_c(t) - \bar{y}_c)^2}
$$

where $\hat{y}_c$ is the model prediction $X\hat{\beta}_c$ and $\bar{y}_c$ is the mean of $y_c$ in the test set.

$R^2_c$ ranges from $(-\infty, 1]$. A value of 0 means the model performs at chance (predicting the mean).

### 7.9.2 Overall $R^2$

The overall prediction accuracy can be reported as:

- **Average** $R^2$: $\frac{1}{C} \sum_{c=1}^{C} R^2_c$
- **Concatenated** $R^2$: flatten all channels and time points into one vector, compute $R^2$ once.

The two metrics differ: averaging per-channel $R^2$ penalises channels with low variance equally, while concatenated $R^2$ is dominated by high-variance channels.

### 7.9.3 Permutation testing

To assess statistical significance, the stimulus is shifted relative to the response by a random offset (breaking the temporal alignment), and the $R^2$ is recomputed. Repeating this ~1000 times yields a null distribution. The true $R^2$ is significant if it exceeds the $95^\text{th}$ (or $99^\text{th}$) percentile of the null.

---

## 7.10 Relation to Canonical Methods

The mTRF framework sits at the intersection of several well-established methodologies:

### 7.10.1 Receptive fields (STRF)

In sensory neuroscience, the **spatiotemporal receptive field** (STRF) models how a neuron responds to a stimulus in both space and time. The mTRF is the EEG analogue: it is the **temporal receptive field** at each electrode. If the stimulus had a spatial dimension (e.g., a spectrogram), the model would become a full STRF:

$$
y_c(t) = \sum_f \sum_\tau \beta_c(f, \tau) \, s(f, t-\tau) + \epsilon_c(t)
$$

### 7.10.2 System identification

In control theory, estimating the impulse response of a linear time-invariant (LTI) system from input-output data is a classic problem. The mTRF is a regularised least-squares solution to this problem, with the brain as the LTI system.

### 7.10.3 Regularisation alternatives

Ridge regression ($L_2$ penalty) is the most common regulariser for mTRF, but alternatives exist:

| Method | Penalty | Property |
|---|---|---|
| Ridge ($L_2$) | $\alpha \|\beta\|_2^2$ | Shrinks all coefficients uniformly |
| Lasso ($L_1$) | $\lambda \|\beta\|_1$ | Sparse solutions; unstable with autocorrelated features |
| Elastic net | $\lambda_1 \|\beta\|_1 + \lambda_2 \|\beta\|_2^2$ | Compromise between sparsity and stability |
| Group Lasso | $\lambda \sum_g \sqrt{p_g} \|\beta_g\|_2$ | Selects groups of lags (e.g., neural latencies) |
| Variational Bayes | Automatic relevance determination | Full posterior over coefficients |

### 7.10.4 The Crosse et al. (2016) formulation

The original mTRF Toolbox paper formulates the ridge solution as:

$$
\hat{B} = (X^T X + \alpha I)^{-1} X^T Y
$$

where $X$ is the lagged design matrix and $Y$ is the EEG response matrix (see §7.4.1). The same paper introduces the **forward** model (stimulus $\to$ EEG, as described here) and the **backward** model (EEG $\to$ stimulus), which reverses the role of $X$ and $Y$ for stimulus reconstruction.

---

## 7.11 Limitations and Extensions

### 7.11.1 Linearity

The standard mTRF assumes a **linear** relationship between stimulus envelope and EEG. This is a strong simplification: the auditory system exhibits adaptation, nonlinear gain, and contextual effects. However, the linear model is surprisingly effective for speech tracking at the group level, and it provides an interpretable impulse response.

### 7.11.2 Nonlinear extensions

- **Basis expansion** — Replace the linear stimulus $s(t-\tau)$ with a nonlinear transformation: $s(t-\tau)$, $s(t-\tau)^2$, $s(t-\tau) \cdot s(t-\tau-1)$, etc. This is equivalent to a Volterra series.
- **Deep neural network TRFs** — Use a convolutional or recurrent neural network to learn the mapping from stimulus to EEG, treating the linear TRF as a first-layer convolution.
- **Multilayer mTRF** — Stack multiple TRF layers, where the output of one layer (e.g., auditory cortex) feeds into the next (e.g., frontal cortex).

### 7.11.3 Other limitations

- **Stationarity** — The TRF is assumed constant over the entire recording. In reality, neural responses adapt and change over time.
- **Temporal resolution** — The model operates at the sampling rate of the EEG (typically 500–1024 Hz). Coarser or finer lags may be physiologically meaningful.
- **Multivariate stimulus** — Real-world stimuli are high-dimensional (spectrograms, visual features). The mTRF is easily extended to multiple stimulus features by concatenating separate lagged design matrices.

---

## 7.12 References

1. **Crosse, M. J., Di Liberto, G. M., Bednar, A., & Lalor, E. C.** (2016). The multivariate temporal response function (mTRF) toolbox: a MATLAB toolbox for relating neural signals to continuous stimuli. *Frontiers in Human Neuroscience*, 10, 604.

2. **Di Liberto, G. M., O'Sullivan, J. A., & Lalor, E. C.** (2015). Low-frequency cortical entrainment to speech reflects phoneme-level processing. *Current Biology*, 25(19), 2457–2465.

3. **Lalor, E. C., & Foxe, J. J.** (2010). Electrical responses of the human brain to continuous natural speech: a temporal response function analysis. *Frontiers in Human Neuroscience*, 4, 143.

4. **Ding, N., & Simon, J. Z.** (2012). Emergence of neural encoding of auditory objects while listening to competing speakers. *PNAS*, 109(29), 11854–11859.

5. **Theunissen, F. E., David, S. V., Singh, N. C., Hsu, A., Vinje, W. E., & Gallant, J. L.** (2001). Estimating spatio-temporal receptive fields of auditory and visual neurons from their responses to natural stimuli. *Network: Computation in Neural Systems*, 12(3), 289–316.

6. **Hoerl, A. E., & Kennard, R. W.** (1970). Ridge regression: biased estimation for nonorthogonal problems. *Technometrics*, 12(1), 55–67.
