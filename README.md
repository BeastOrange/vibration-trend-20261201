[![make.fun](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08.svg)](https://make.fun/c/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![rank](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/BeastOrange/vibration-trend-20261201/rank.svg)](https://make.fun/c/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![reward](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/BeastOrange/vibration-trend-20261201/reward.svg)](https://make.fun/c/u-quick-pika-95-7579-vibration-trend-20261201)

# Vibration Trend Classification and Onset Estimation

Classifies irregularly sampled machine vibration time series into `sustained_rise`, `step_stable`, `spike_recovery`, `no_change`, or `insufficient_data`, and estimates the baseline departure `onset_time` when a change occurs. Implemented in pure Python standard library (`O(n log n)` worst case).

## How It Works

1. **Inactive Floor Filtering (`detect_floor`)**: Searches log-amplitude distributions using gap and 1D Otsu bimodality criteria to separate low inactive floor readings from active periods while preserving monotonic steps and spikes.
2. **Sufficiency Checks (Rules A & B)**: Rejects series with fewer than 15 active readings or an active time span under 14 days.
3. **Glitch Suppression & Time-Binning (`detect_glitches`, `build_bins`)**: Filters isolated single-reading sensor glitches for trend modeling (while retaining full active timestamps for span/Rule C calculations) and summarizes active log-amplitudes into time-binned medians to handle uneven sampling and dense bursts.
4. **Change-Point & Spike Search (`analyze`)**: Scans confirmed pre/post splits (`>= 6` readings and `>= 10` days pre-onset; `>= 7` readings and `>= 14` days post-onset) on 1-day bins and 7-day smoothed blocks using robust MAD/L1/quantile criteria, while filtering out recurring operating-level revisits.
5. **Shape Classification & Onset Refinement**: Distinguishes `spike_recovery` (multi-day peak followed by recovery), `sustained_rise` (continued post-onset upward progression), and `step_stable` (persistent higher plateau), refining `onset_time` on clean active readings (piecewise constant split / ramp start / baseline departure).
6. **Rule C Tail Departure (`check_rule_c`)**: When no earlier confirmed change exists, checks for 2–5 elevated active readings at the end spanning less than 7 days from the pre-departure midpoint, excluding lone glitches, restart transients, and returns to earlier regimes.

## How to Run

Reads `.in` files from `MAKEFUN_INPUT_DIR` (default `/input`) and writes matching `.out` files to `MAKEFUN_OUTPUT_DIR` (default `/output`):

```bash
MAKEFUN_INPUT_DIR=/path/to/input MAKEFUN_OUTPUT_DIR=/path/to/output python3 main.py
```
