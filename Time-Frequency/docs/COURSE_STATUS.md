# Course Status

## Notebook Progress

| Notebook | Status | Notes |
|----------|--------|-------|
| 01_signals_in_time | ✅ Complete | Run with outputs |
| 02_frequency_domain | ✅ Complete | Run with outputs |
| 03_welch_method | ✅ Complete | Run with outputs |
| 04_stft_spectrograms | ✅ Complete | Run with outputs |
| 05_wavelet_analysis | ✅ Complete | Run with outputs |
| 06_intro_to_hrv_prv | ✅ Revised | Needs re-run — pipeline, text, and bug fixes applied |
| 07_frequency_domain_hrv | ✅ Revised | Needs re-run — pipeline updated, text expanded |
| 08_timefreq_hrv_advanced | ✅ Revised | Needs re-run — Morlet replaced, scenario regenerated |

---

## Changes This Session

### Notebooks 1–5 (previously completed)
Minor fixes carried over — see git history.

### Notebook 6 — `06_intro_to_hrv_prv`
- **New preprocessing pipeline**: detect → delete → resample (pandas cubicspline) → high-pass filter at 0.035 Hz
- **Bug fixes in `utils/preprocessing.py`**:
  - `detect_artifacts`: rolling mean used `np.convolve` with zero-padding (edge artifacts); replaced with pandas rolling median — robust to outliers and no edge effects
  - `preprocess_pipeline`: always filtered `beat_times` with `~artifact_mask` regardless of method; now only filters when `method='remove'`
  - `resample_tachogram`: used `beat_times[1:]` creating off-by-one length mismatch; fixed to use `beat_times` directly
- Added linear drift (+60 ms over 5 min) to demo signal to make high-pass filtering visually meaningful
- Part 5 text: explains the pipeline variant used (Option D), why filtering requires uniform sampling, caveat on large artifact gaps
- Part 6 text: clarifies which time-domain metrics survive resampling (mean, std) vs which do not (RMSSD, pNN50) and why

### Notebook 7 — `07_frequency_domain_hrv`
- Replaced `preprocess_pipeline` with `preprocess_hrv` helper (same 3-step pipeline as NB6), defined in setup cell and reused throughout
- Fixed `np.trapz` → `np.trapezoid` (deprecation)
- Removed unused utils imports (`plot_psd`, `plot_hrv_bands`, `preprocess_pipeline`)
- Added `pandas`, `butter`, `filtfilt` to imports
- Text expanded across all parts (band table, Welch parameter rationale, duration effects, LF/HF caveat)

### Notebook 8 — `08_timefreq_hrv_advanced`
- Replaced `scipy.signal.morlet2` + `cwt` with `adaptive_cwt` (numpy Morlet from NB5), log-spaced frequencies 0.01–0.5 Hz, n_cycles ramp 5→15
- Replaced `preprocess_pipeline` with `preprocess_hrv` (consistent with NB6/7)
- Scenario generation rewritten: beat-by-beat with sigmoid HR transitions (tau=45s) to avoid abrupt RR discontinuities that caused wideband CWT artefacts at phase boundaries
- Added Mayer wave oscillation (0.1 Hz, LF band) during recovery phase — amplitude ramps up via sigmoid
- STFT spectrogram: switched from dB scale (`vmax=0`) to `LogNorm` — dB scale was clipping since RR power is far above 0 dB
- Colorbars removed from STFT and CWT panels that share a time axis with a time-series plot (misalignment fix)
- Both STFT and CWT y-axes set to log scale, `ylim = [0.01, 0.5]` Hz for direct comparability
- Text added to all parts

---

## Utility Modules

| Module | Functions | Description |
|--------|-----------|-------------|
| `utils/synthetic_signals.py` | 8 | Sine, composite, chirp, noise, transitions, bursts, AM, tachogram |
| `utils/preprocessing.py` | 6 | Artifact detection/removal, detrending, resampling, pipeline |
| `utils/plotting.py` | 6 | Time domain, PSD, spectrogram, scalogram, HRV bands, comparison |
| `utils/data_loader.py` | 5 | Load/save CSV/NPY/TXT, synthetic datasets, dataset info |
| `utils/__init__.py` | — | Exports all functions |

---

## Documentation

| File | Purpose |
|------|---------|
| `README.md` | Course overview, learning paths, setup |
| `docs/REFERENCES.md` | Peer-reviewed citations with evidence mapping |
| `docs/DATASETS.md` | Data formats, public dataset access guides |
| `docs/COURSE_STATUS.md` | This file |
| `QUICK_REFERENCE.md` | Common patterns and function reference |
| `START_HERE.md` | Entry point and quick start guide |

---

## Next Steps

Notebooks 6–8 need to be re-run in Jupyter (Kernel → Restart & Run All) to regenerate outputs with all revisions applied.

---

## Course Status: ✅ Complete

All 8 notebooks written, revised, and content-complete. Re-run notebooks 6–8 to generate final outputs.

**Last Updated:** 2026-02-25
