"""
Lesson 7: mTRF for EEG Analysis - Complete Neuroscience Application

Learning Objectives:
- Complete mTRF (multivariate Temporal Response Function) workflow
- Apply ridge regression to EEG data
- Interpret TRFs in neuroscience context
- Understand stimulus-response temporal relationships
- Publication-ready analysis

Prerequisites: All lessons 1-6
Estimated time: 3-4 hours

Scientific Context:
mTRF models the relationship between stimulus and neural response using
ridge regression with temporal lags. Brain responses have latency (50-300ms),
so we model how past stimulus values predict current neural activity.
Ridge regression is critical for stable TRF estimation in high-dimensional
EEG data (many channels).
"""

import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import Ridge, RidgeCV
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import cross_val_score, TimeSeriesSplit
from sklearn.metrics import mean_squared_error, r2_score
import sys
sys.path.append('..')
os.makedirs('figures', exist_ok=True)
from utils.plotting_config import set_plot_style, get_figure_size, plot_eeg_topomap
from utils.data_generators import generate_synthetic_eeg, create_lagged_features

set_plot_style()
RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)

def main():
    print("="*70)
    print("LESSON 7: mTRF for EEG Analysis - Advanced Application")
    print("="*70)

    # Generate synthetic EEG data
    print("\nGenerating synthetic EEG data matching typical experimental structure...")
    n_channels = 64
    n_timepoints = 1000
    n_trials = 50
    stimulus_length = 200  # Time lags to include

    eeg, stimulus, channel_trf = generate_synthetic_eeg(
        n_channels=n_channels, n_timepoints=n_timepoints, n_trials=n_trials,
        stimulus_length=stimulus_length, noise_std=0.5, random_state=RANDOM_SEED
    )

    print(f"  - EEG data shape: {eeg.shape} (samples × channels)")
    print(f"  - Stimulus shape: {stimulus.shape}")
    print(f"  - True TRF shape: {channel_trf.shape} (lags × channels)")
    print(f"  - High-dimensional: {eeg.shape[1]} channels >> {eeg.shape[0]//stimulus_length} effective samples")

    # Create lagged features (stimulus history)
    print("\nCreating lagged stimulus features (stimulus history)...")
    X_lagged, y_aligned = create_lagged_features(stimulus.reshape(-1, 1), eeg, n_lags=stimulus_length)
    print(f"  - Augmented features: {X_lagged.shape}")
    print(f"  - {stimulus_length} time lags × {n_channels} channels = {X_lagged.shape[1]} features")

    # Standardize
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_lagged)
    y_aligned = StandardScaler().fit_transform(y_aligned)

    # Time series cross-validation (proper for EEG data)
    print("\nApplying time series cross-validation (respects temporal order)...")
    tscv = TimeSeriesSplit(n_splits=5)

    # Ridge CV with cross-validation
    alphas = np.logspace(-1, 3, 50)
    ridge_cv = RidgeCV(alphas=alphas, cv=tscv)
    ridge_cv.fit(X_scaled, y_aligned[:, 0])  # Use first channel for demo

    optimal_alpha = ridge_cv.alpha_
    print(f"  ✓ Optimal α: {optimal_alpha:.4f}")

    # Fit final model on all data
    ridge_final = Ridge(alpha=optimal_alpha)
    ridge_final.fit(X_scaled, y_aligned)

    # Extract TRF (how stimulus history predicts each channel)
    estimated_trf = ridge_final.coef_.reshape(stimulus_length, n_channels)

    # Model performance
    y_pred = ridge_final.predict(X_scaled)
    overall_r2 = r2_score(y_aligned, y_pred)
    print(f"  - Overall model R²: {overall_r2:.4f}")

    # Per-channel performance
    channel_r2 = []
    for ch in range(n_channels):
        r2 = r2_score(y_aligned[:, ch], y_pred[:, ch])
        channel_r2.append(r2)

    print(f"  - Mean channel R²: {np.mean(channel_r2):.4f}")
    print(f"  - Best channel R²: {np.max(channel_r2):.4f}")

    # Visualizations
    fig = plt.figure(figsize=(16, 12))
    gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3)

    # 1. Stimulus and neural response (sample)
    ax1 = fig.add_subplot(gs[0, :2])
    ax1.plot(stimulus[:500], label='Stimulus', linewidth=2, color='#EE7733', alpha=0.8)
    ax1.plot(eeg[:500, 0] * 0.1, label='EEG (Ch1, scaled)', linewidth=2, color='#0077BB', alpha=0.8)
    ax1.set_xlabel('Sample', fontweight='bold')
    ax1.set_ylabel('Value', fontweight='bold')
    ax1.set_title('Stimulus and Neural Response (Sample)', fontweight='bold')
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # 2. Cross-validation scores
    ax2 = fig.add_subplot(gs[0, 2])
    cv_scores = []
    for alpha in alphas:
        scores = cross_val_score(Ridge(alpha=alpha), X_scaled, y_aligned[:, 0],
                                cv=tscv, scoring='r2')
        cv_scores.append(np.mean(scores))

    ax2.semilogx(alphas, cv_scores, 'o-', linewidth=2, markersize=5, color='#0077BB')
    ax2.axvline(optimal_alpha, color='green', linestyle='--', linewidth=2, alpha=0.7)
    ax2.set_xlabel('α', fontweight='bold')
    ax2.set_ylabel('CV R²', fontweight='bold')
    ax2.set_title('Model Selection', fontweight='bold')
    ax2.grid(True, alpha=0.3)

    # 3. TRF for best performing channels
    ax3 = fig.add_subplot(gs[1, 0])
    best_channels = np.argsort(-np.array(channel_r2))[:3]
    for ch in best_channels:
        ax3.plot(estimated_trf[:, ch], label=f'Channel {ch}', linewidth=2)

    ax3.set_xlabel('Lag (ms, ~1ms/sample)', fontweight='bold')
    ax3.set_ylabel('TRF Amplitude', fontweight='bold')
    ax3.set_title('TRFs: Best Channels', fontweight='bold')
    ax3.legend()
    ax3.grid(True, alpha=0.3)

    # 4. Channel R² ranking
    ax4 = fig.add_subplot(gs[1, 1])
    sorted_r2 = np.sort(channel_r2)[::-1]
    ax4.plot(sorted_r2, linewidth=2, color='#0077BB')
    ax4.set_xlabel('Channel Rank', fontweight='bold')
    ax4.set_ylabel('R²', fontweight='bold')
    ax4.set_title('Model Performance by Channel', fontweight='bold')
    ax4.grid(True, alpha=0.3)

    # 5. TRF topography (first peak)
    ax5 = fig.add_subplot(gs[1, 2])
    peak_lag_idx = np.argmax(np.abs(estimated_trf), axis=0)
    peak_amplitudes = [estimated_trf[peak_lag_idx[ch], ch] for ch in range(n_channels)]

    # Simple 2D layout for EEG channels (would use actual electrode positions in real analysis)
    channel_layout = np.random.randn(n_channels, 2) * 2
    scatter = ax5.scatter(channel_layout[:, 0], channel_layout[:, 1],
                         c=peak_amplitudes, cmap='RdBu_r', s=200, edgecolors='black', linewidth=1)
    ax5.set_title('TRF Peak Amplitude Topomap', fontweight='bold')
    ax5.set_xlabel('Position X', fontweight='bold')
    ax5.set_ylabel('Position Y', fontweight='bold')
    plt.colorbar(scatter, ax=ax5, label='Amplitude')

    # 6. True vs estimated TRF (one channel)
    ax6 = fig.add_subplot(gs[2, 0])
    ch_demo = best_channels[0]
    ax6.plot(channel_trf[:, ch_demo], 'o-', label='True TRF', linewidth=2, markersize=4, alpha=0.8)
    ax6.plot(estimated_trf[:, ch_demo], 's-', label='Estimated TRF', linewidth=2, markersize=4, alpha=0.8)
    ax6.set_xlabel('Lag', fontweight='bold')
    ax6.set_ylabel('Amplitude', fontweight='bold')
    ax6.set_title(f'TRF Recovery: Channel {ch_demo}', fontweight='bold')
    ax6.legend()
    ax6.grid(True, alpha=0.3)

    # 7. Predictions vs actual (demo channel)
    ax7 = fig.add_subplot(gs[2, 1])
    ch_demo = best_channels[0]
    sample_range = slice(0, 100)
    ax7.plot(y_aligned[sample_range, ch_demo], label='Actual', linewidth=2, alpha=0.8)
    ax7.plot(y_pred[sample_range, ch_demo], label='Predicted', linewidth=2, alpha=0.8, linestyle='--')
    ax7.set_xlabel('Sample', fontweight='bold')
    ax7.set_ylabel('Normalized Activity', fontweight='bold')
    ax7.set_title(f'Predictions: Channel {ch_demo}', fontweight='bold')
    ax7.legend()
    ax7.grid(True, alpha=0.3)

    # 8. Summary statistics
    ax8 = fig.add_subplot(gs[2, 2])
    ax8.axis('off')

    summary_text = f"""
    MODEL SUMMARY

    Dataset:
      • {n_channels} EEG channels
      • {eeg.shape[0]} total samples
      • {n_trials} trials × {n_timepoints} timepoints

    Regularization:
      • Method: Ridge Regression (L2)
      • Optimal α: {optimal_alpha:.4f}
      • CV Strategy: Time Series Split

    Performance:
      • Overall R²: {overall_r2:.4f}
      • Mean channel R²: {np.mean(channel_r2):.4f}
      • Best channel R²: {np.max(channel_r2):.4f}

    High-Dimensional Challenge:
      • Features: {X_scaled.shape[1]}
      • Samples: {X_scaled.shape[0]}
      • Ratio: {X_scaled.shape[1]/X_scaled.shape[0]:.2f}
      → Ridge handles this with regularization!
    """

    ax8.text(0.1, 0.5, summary_text, transform=ax8.transAxes,
            fontfamily='monospace', fontsize=10, verticalalignment='center',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

    fig.suptitle('Complete mTRF for EEG Analysis: Stimulus-Response Modeling with Ridge Regression',
                fontsize=14, fontweight='bold', y=0.995)
    fig.savefig('figures/07_mtrf_eeg_complete.png', dpi=300, bbox_inches='tight')
    print("\n✓ Saved: figures/07_mtrf_eeg_complete.png")

    print("\nKEY TAKEAWAYS:")
    print("  ✓ mTRF models how stimulus history predicts brain activity")
    print("  ✓ Ridge regression essential: high-dimensional (many channels)")
    print("  ✓ Temporal lags capture neural response latency (50-300ms)")
    print("  ✓ Time series CV prevents data leakage in temporal models")
    print("  ✓ Per-channel TRFs reveal distributed neural processing")
    print("  ✓ Topographic maps show spatial patterns of effects")
    print("\n" + "="*70)
    print("CONGRATULATIONS!")
    print("="*70)
    print("""
You have completed the Ridge Regression Tutorial Series!

You now understand:
  1. Why ridge regression (Lesson 1)
  2. How regularization works (Lesson 2)
  3. How to select parameters (Lesson 3)
  4. When to use which method (Lesson 4)
  5. How to infer from regularized models (Lesson 5)
  6. How to apply it to time series (Lesson 6)
  7. Complete neuroscience application (Lesson 7)

Next steps for your research:
  • Apply to your own EEG data
  • Extend to other neuroscience paradigms
  • Explore Bayesian ridge regression
  • Try group-level mTRF analysis
  • Combine with decoding frameworks

References:
  • Crosse et al. (2016): "The multivariate temporal response function
    toolbox for relating neural signals to continuous stimuli." Frontiers
    in Human Neuroscience, 10, 579.
  • Hastie et al. (2009): "The Elements of Statistical Learning"
  • James et al. (2013): "An Introduction to Statistical Learning"
    """)

if __name__ == "__main__":
    main()
