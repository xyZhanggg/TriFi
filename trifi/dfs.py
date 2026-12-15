"""From multi-antenna CSI to DFS images (paper sections "CSI Preprocessing" and "DFS Image Extraction").

For every receiver the steps are:

1. choose the reference antenna (the antenna whose amplitude varies least relative to its mean);
2. form three CSI ratios: each non-reference antenna divided by the reference antenna (ratios 1 and 2)
   and the first non-reference antenna divided by the second (ratio 3);
3. band-pass filter each ratio along time;
4. take the first principal component (PC1) over the subcarriers of each ratio;
5. compute the STFT of each PC1 sequence, keep the Doppler bins inside the pass band, normalize the
   squared magnitude to sum to one in every time frame, and resample the time axis.

The result is one DFS image per (receiver, CSI ratio), ordered receiver-major:
image index = receiver * 3 + ratio. Nothing here is specific to one dataset; the radio parameters are
passed in through :class:`DFSConfig`.
"""
from dataclasses import dataclass
from functools import lru_cache
from typing import Tuple

import numpy as np
from scipy.interpolate import interp1d
from scipy.signal import butter, lfilter, stft, windows

NUM_RATIOS = 3  # CSI ratios per receiver (three antennas)


@dataclass(frozen=True)
class DFSConfig:
    """Radio and filter parameters of the DFS computation.

    fs: CSI sampling rate in Hz. The STFT uses fs FFT bins, i.e. a 1 Hz bin spacing.
    n_antennas, n_subcarriers: CSI layout of one receiver; the last CSI axis is antenna-major
        (all subcarriers of antenna 1, then antenna 2, ...).
    high_cut: low-pass cut-off in Hz; also the largest Doppler shift kept in the image
        (bins -high_cut .. +high_cut, i.e. 2 * high_cut + 1 bins).
    low_cut: high-pass cut-off in Hz (removes the static component).
    out_len: number of time frames after resampling.
    clip_resampled: clip the cubic time resampling to the input range of every Doppler bin. The two
        datasets were preprocessed differently for the paper: the Widar 3.0 images are clipped, the
        XRF55 images are not; the flag reproduces each.
    """

    fs: float
    n_antennas: int
    n_subcarriers: int
    high_cut: float = 60.0
    low_cut: float = 2.0
    lowpass_order: int = 6
    highpass_order: int = 3
    out_len: int = 100
    clip_resampled: bool = True


def select_reference_antenna(csi: np.ndarray, cfg: DFSConfig) -> np.ndarray:
    """Return the 0-based reference antenna of every receiver.

    csi: complex array (n_rx, T, n_antennas * n_subcarriers).
    The score of an antenna is the mean over its subcarriers of mean(|CSI|) / std(|CSI|) along time;
    the antenna with the highest score is the reference.
    """
    amp = np.abs(csi)
    score = amp.mean(axis=1) / (amp.std(axis=1) + 1e-12)                  # (n_rx, A * S)
    per_antenna = score.reshape(csi.shape[0], cfg.n_antennas, cfg.n_subcarriers).mean(axis=2)
    return np.argmax(per_antenna, axis=1)


def _safe_divide(num: np.ndarray, den: np.ndarray) -> np.ndarray:
    """Complex division that returns 0 where the denominator is (numerically) zero."""
    out = np.zeros(np.broadcast(num, den).shape, dtype=np.complex128)
    np.divide(num, den, out=out, where=np.abs(den) > np.finfo(np.float64).eps)
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


def csi_ratios(csi: np.ndarray, ref: np.ndarray, cfg: DFSConfig) -> Tuple[np.ndarray, np.ndarray]:
    """Compute the three CSI ratios of every receiver (three-antenna receivers only).

    Returns:
        to_ref: (n_rx, T, 2 * S), the two non-reference antennas (in antenna order) divided by the
            reference antenna, antenna-major along the last axis (ratios 1 and 2).
        between: (n_rx, T, S), first non-reference antenna divided by the second (ratio 3).
    """
    if cfg.n_antennas != NUM_RATIOS:
        raise ValueError(f"three CSI ratios need three antennas, got {cfg.n_antennas}")
    n_rx, n_t, _ = csi.shape
    by_ant = csi.reshape(n_rx, n_t, cfg.n_antennas, cfg.n_subcarriers)
    to_ref, between = [], []
    for r in range(n_rx):
        others = np.delete(by_ant[r], ref[r], axis=1)                     # (T, 2, S)
        to_ref.append(_safe_divide(others, by_ant[r, :, ref[r], :][:, np.newaxis, :]).reshape(n_t, -1))
        between.append(_safe_divide(others[:, 0, :], others[:, 1, :]))
    return np.stack(to_ref), np.stack(between)


@lru_cache(maxsize=8)
def _bandpass_coefficients(fs, high_cut, low_cut, lowpass_order, highpass_order):
    b_lp, a_lp = butter(lowpass_order, high_cut, btype="lowpass", fs=fs, output="ba")
    b_hp, a_hp = butter(highpass_order, low_cut, btype="highpass", fs=fs, output="ba")
    return b_lp, a_lp, b_hp, a_hp


def bandpass(x: np.ndarray, cfg: DFSConfig, axis: int = 1) -> np.ndarray:
    """Butterworth low-pass followed by high-pass filtering along the time axis."""
    b_lp, a_lp, b_hp, a_hp = _bandpass_coefficients(
        float(cfg.fs), cfg.high_cut, cfg.low_cut, cfg.lowpass_order, cfg.highpass_order)
    return lfilter(b_hp, a_hp, lfilter(b_lp, a_lp, x, axis=axis), axis=axis)


def first_principal_score(x: np.ndarray) -> np.ndarray:
    """PC1 score over the last axis: x (n_rx, T, F) complex -> U[:, :, 0] * s[0], shape (n_rx, T)."""
    u, s, _ = np.linalg.svd(x, full_matrices=False)
    return u[..., 0] * s[..., 0][:, None]


@lru_cache(maxsize=8)
def _stft_layout(fs: float, high_cut: float):
    """Window and Doppler-bin selection of the STFT (1 Hz bins, Gaussian window of fs / 4 samples)."""
    window_size = int(round(fs / 4.0 + 1))
    if window_size % 2 == 0:
        window_size += 1
    window = windows.gaussian(window_size, std=window_size / 6.0, sym=False)
    nfft = int(fs)
    # FFT bin frequencies (in units of fs) in FFT order: 0 .. fs/2-1, -fs/2 .. -1
    freqs = np.concatenate([np.arange(0, int(fs / 2)), np.arange(-int(fs / 2), 0)]) / fs
    keep = (freqs <= high_cut / fs) & (freqs >= -high_cut / fs)
    n_pos = int(np.sum(keep[1:len(keep) // 2]))
    n_neg = int(np.sum(keep[len(keep) // 2:]))
    kept_bins = np.concatenate([np.arange(0, n_pos + 1), np.arange(-n_neg, 0)])
    order = np.argsort(kept_bins)                                          # -high_cut .. +high_cut
    return window, nfft, keep, order


def _resample_time(x: np.ndarray, out_len: int, clip: bool) -> np.ndarray:
    """Cubic resampling of the last axis to out_len points.

    With clip, the result is clipped to the input range, which removes the overshoot of the cubic spline.
    """
    t_len = x.shape[-1]
    if t_len == out_len:
        return x
    src, dst = np.linspace(0, 1, t_len), np.linspace(0, 1, out_len)
    y = interp1d(src, x, kind="cubic", axis=-1, fill_value="extrapolate", assume_sorted=True)(dst)
    if clip:
        y = np.clip(y, x.min(axis=-1, keepdims=True), x.max(axis=-1, keepdims=True))
    return y.astype(x.dtype)


def doppler_spectrum(series: np.ndarray, cfg: DFSConfig) -> np.ndarray:
    """DFS images of complex sequences: series (n, T) -> float32 (n, 2 * high_cut + 1, out_len)."""
    window, nfft, keep, order = _stft_layout(float(cfg.fs), cfg.high_cut)
    n_win = len(window)
    # pad so that the STFT (hop 1, no boundary extension) yields one frame per input sample
    padded = np.pad(series, ((0, 0), (n_win // 2, n_win - 1 - n_win // 2)), mode="constant")
    _, _, zxx = stft(padded, fs=float(cfg.fs), window=window, nperseg=n_win, noverlap=n_win - 1,
                     nfft=nfft, return_onesided=False, boundary=None, padded=False, axis=-1)
    power = (np.abs(zxx) ** 2)[:, keep, :]
    power = power / (np.sum(power, axis=1, keepdims=True) + 1e-12)        # each time frame sums to one
    return _resample_time(power[:, order, :], cfg.out_len, cfg.clip_resampled).astype(np.float32)


def compute_dfs_images(csi: np.ndarray, cfg: DFSConfig) -> np.ndarray:
    """DFS images of one recording.

    csi: complex array (n_rx, T, n_antennas * n_subcarriers).
    Returns float32 (n_rx * 3, 2 * high_cut + 1, out_len); image index = receiver * 3 + ratio, with
    ratios 1 and 2 against the reference antenna and ratio 3 between the non-reference antennas.
    """
    n_rx, n_t, n_tot = csi.shape
    if n_tot != cfg.n_antennas * cfg.n_subcarriers:
        raise ValueError(f"CSI last axis {n_tot} != {cfg.n_antennas} antennas x {cfg.n_subcarriers} subcarriers")
    ref = select_reference_antenna(csi, cfg)
    to_ref, between = csi_ratios(csi, ref, cfg)
    to_ref = bandpass(to_ref, cfg).reshape(n_rx, n_t, NUM_RATIOS - 1, cfg.n_subcarriers)
    between = bandpass(between, cfg)
    pc1 = [first_principal_score(to_ref[:, :, a, :]) for a in range(NUM_RATIOS - 1)]
    pc1.append(first_principal_score(between))
    series = np.stack(pc1, axis=1).reshape(n_rx * NUM_RATIOS, n_t)        # receiver-major
    return doppler_spectrum(series, cfg)
