# Signal processing and features

## What the authors had already done

The dataset supplies windows, not raw recordings. Before release, the authors:

1. sampled both sensors at 50 Hz;
2. removed noise with a median filter and a third-order Butterworth low-pass filter at 20 Hz;
3. separated gravity with a Butterworth low-pass filter at 0.3 Hz;
4. cut the recordings into 128-sample (2.56 s) windows that overlap by 50%.

None of these steps is repeated. Filtering again would distort the ends of each short window and
remove nothing new: at 50 Hz the highest measurable frequency is 25 Hz, and everything above
20 Hz is already reduced.

## Signals

For each window there are nine channels: total acceleration and body acceleration in g, and angular
velocity in rad/s, each on x, y and z. The magnitudes are

$$A = \sqrt{A_x^2 + A_y^2 + A_z^2}, \qquad G = \sqrt{G_x^2 + G_y^2 + G_z^2}$$

Magnitude does not depend on how the phone is rotated, which makes it robust to small differences in
placement. The price is that it says nothing about posture.

The authors' gravity estimate can be recovered as total minus body acceleration. Its magnitude
averages 1.02 g, close to the expected 1 g.

## Spectrum

`power_spectrum` returns the one-sided periodogram after removing the mean and applying a Hann
window $w_n$:

$$P(f_k) = \frac{c_k}{f_s \sum_n w_n^2}
\left| \sum_{n=0}^{N-1} w_n (x_n - \bar{x}) e^{-2\pi i k n / N} \right|^2$$

with $c_k = 2$, except $c_k = 1$ at 0 Hz and 25 Hz. This scaling makes the area under $P$
approximately equal to the signal variance, so power in g²/Hz can be compared between windows.

**Resolution is limited.** Bins are $f_s / N = 50 / 128 = 0.39$ Hz apart, and the Hann window
widens each peak to about four bins. Two cadences 0.2 Hz apart look the same, and only a few steps
fit in one window. A single periodogram is also a noisy estimate. Welch averaging would reduce the
noise but would make the resolution worse still.

## The 252 extracted features

Twelve signals (x, y, z and magnitude for each of three sensor groups) each give 20 features. Each
sensor group adds its signal magnitude area and three axis correlations: $12 \times 20 + 3 \times 4 = 252$.
Names follow `<sensor>_<axis or mag>_<statistic>`, for example `gyro_z_rms`.

Below, $\bar{x}$ is the window mean, $\sigma^2$ the variance with divisor $N$, and
$p_k = P(f_k) / \sum_j P(f_j)$ the share of power in bin $k$, leaving out 0 Hz.

| Suffix | Definition | What it reflects |
|---|---|---|
| `mean`, `median` | $\bar{x}$; middle value | Orientation, for total acceleration |
| `std`, `var` | $\sigma$; $\sigma^2$ | Intensity of movement |
| `min`, `max`, `range` | extremes; max − min | Impacts such as foot strike |
| `iqr` | 75th − 25th percentile | Spread, ignoring brief spikes |
| `rms` | $\sqrt{\frac1N \sum x_n^2}$ | Overall size, offset included |
| `mad` | $\frac1N \sum \lvert x_n - \bar{x} \rvert$ | Mean absolute deviation |
| `zcr` | share of steps where $x_n - \bar{x}$ changes sign | Rough measure of how fast it varies |
| `skew` | $\frac1N \sum (x_n-\bar{x})^3 / \sigma^3$ | Asymmetry, as in sharp one-sided impacts |
| `kurtosis` | $\frac1N \sum (x_n-\bar{x})^4 / \sigma^4 - 3$ | How spiky the signal is |
| `dom_freq` | $f_k$ with the largest $P(f_k)$ | Main rhythm, usually a multiple of stride rate |
| `spec_energy` | $\Delta f \sum_k P(f_k)$ | Total movement power, close to $\sigma^2$ |
| `spec_entropy` | $-\sum p_k \log_2 p_k / \log_2 K$ | 0 for a pure tone, near 1 for noise |
| `spec_centroid` | $\sum f_k p_k$ | Average frequency |
| `power_low`, `_mid`, `_high` | power in 0.3–3, 3–8 and 8–20 Hz | Stepping, harmonics, impacts |
| `sma` | $\frac1N \sum (\lvert x_n \rvert + \lvert y_n \rvert + \lvert z_n \rvert)$ | Combined activity on all axes |
| `corr_xy`, `_xz`, `_yz` | Pearson correlation of two axes | Coordination between directions |

`mad` in the supplied features means *median* absolute deviation; here it means *mean* absolute
deviation. Some of these features repeat each other by design (`var` and `spec_energy`, for example).
The models tolerate that, but it affects how importance should be read.

`dom_freq` always returns the strongest bin, even in a still window where that bin is only noise.
It describes a rhythm only when `spec_energy` shows that there is movement.

**Undefined cases.** A constant signal has no skewness, kurtosis, correlation or spectral shape.
These return 0 when the variance is below $10^{-12}$. Windows with missing or infinite samples are
rejected with an error.

The code is in [`signal_processing.py`](../src/wearable_har/signal_processing.py) and
[`feature_extraction.py`](../src/wearable_har/feature_extraction.py). The tests compare it with
SciPy, NumPy and sine waves whose answers are known.
