"""
Audio feature extraction shared by training and the ESP32 firmware.

The firmware (firmware/attendance/features.cpp) implements EXACTLY the same
steps with the constants exported to model_config.h, so the model sees the
same numbers on the laptop and on the chip.

Steps for one 1-second clip (16 kHz):
  1. Split into 49 frames of 512 samples (32 ms), hop 320 samples (20 ms)
  2. Hann window -> 512-point FFT -> power spectrum (257 bins)
  3. 40 mel filters (60 Hz - 7600 Hz) -> log
  4. Subtract the mean of each mel band over time (removes mic/volume differences)
  5. Divide by one global scale (FEATURE_SCALE, computed on the training set)
"""
import numpy as np

SR = 16000            # sample rate
CLIP_LEN = 16000      # 1 second
FRAME_LEN = 512       # 32 ms
HOP_LEN = 320         # 20 ms
N_FFT = 512
N_BINS = N_FFT // 2 + 1
N_MEL = 40
N_FRAMES = 1 + (CLIP_LEN - FRAME_LEN) // HOP_LEN   # 49
F_MIN, F_MAX = 60.0, 7600.0
LOG_EPS = 1e-6

# Word detection (same on device): 20 ms energy frames
E_FRAME = 320
PRE_ROLL = 4000       # clip starts 250 ms before the word onset


def hann_window(n=FRAME_LEN):
    i = np.arange(n, dtype=np.float64)
    return (0.5 - 0.5 * np.cos(2.0 * np.pi * i / (n - 1))).astype(np.float32)


def _hz_to_mel(f):
    return 2595.0 * np.log10(1.0 + f / 700.0)


def _mel_to_hz(m):
    return 700.0 * (10.0 ** (m / 2595.0) - 1.0)


def mel_filterbank():
    """Triangular mel filters, shape [N_MEL, N_BINS] (float32)."""
    mels = np.linspace(_hz_to_mel(F_MIN), _hz_to_mel(F_MAX), N_MEL + 2)
    hz = _mel_to_hz(mels)
    bin_hz = np.arange(N_BINS) * SR / N_FFT
    fb = np.zeros((N_MEL, N_BINS), dtype=np.float64)
    for m in range(N_MEL):
        lo, ce, hi = hz[m], hz[m + 1], hz[m + 2]
        up = (bin_hz - lo) / (ce - lo)
        down = (hi - bin_hz) / (hi - ce)
        fb[m] = np.maximum(0.0, np.minimum(up, down))
    return fb.astype(np.float32)


_WIN = hann_window()
_FB = mel_filterbank()


def sparse_filterbank():
    """For the C export: per filter (first_bin, n_bins) + flat weight list."""
    starts, lens, weights = [], [], []
    for m in range(N_MEL):
        nz = np.nonzero(_FB[m] > 0)[0]
        s, e = int(nz[0]), int(nz[-1]) + 1
        starts.append(s)
        lens.append(e - s)
        weights.extend(_FB[m, s:e].tolist())
    return starts, lens, weights


def log_mel(clip):
    """clip: float32 array of length CLIP_LEN in [-1, 1] -> [N_FRAMES, N_MEL] (no global scaling)."""
    x = np.asarray(clip, dtype=np.float32)
    if len(x) < CLIP_LEN:
        x = np.pad(x, (0, CLIP_LEN - len(x)))
    x = x[:CLIP_LEN]
    idx = np.arange(FRAME_LEN)[None, :] + HOP_LEN * np.arange(N_FRAMES)[:, None]
    frames = x[idx] * _WIN[None, :]
    spec = np.abs(np.fft.rfft(frames, n=N_FFT, axis=1)).astype(np.float32) ** 2
    mel = spec @ _FB.T
    lm = np.log(mel + LOG_EPS)
    lm = lm - lm.mean(axis=0, keepdims=True)
    return lm.astype(np.float32)


def frame_db(x):
    """Energy (dBFS) of consecutive 20 ms frames."""
    n = len(x) // E_FRAME
    if n == 0:
        return np.zeros(0, dtype=np.float32)
    f = np.asarray(x[: n * E_FRAME], dtype=np.float32).reshape(n, E_FRAME)
    rms = np.sqrt(np.mean(f * f, axis=1) + 1e-12)
    return (20.0 * np.log10(rms + 1e-9)).astype(np.float32)
