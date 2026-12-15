"""Pure-NumPy FastConformer 128-mel log-filterbank frontend (offline and causal streaming).

Matches NVIDIA NeMo / Hugging Face ``ParakeetFeatureExtractor`` (per-feature Bessel
z-normalized) and ``NemotronAsrStreamingFeatureExtractor`` (unnormalized, strictly causal)
without requiring PyTorch, SciPy, or torchaudio.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Final

import numpy as np
from numpy.typing import NDArray

FASTCONFORMER_SAMPLE_RATE_HZ: Final[int] = 16_000
FASTCONFORMER_MEL_BINS: Final[int] = 128
FASTCONFORMER_N_FFT: Final[int] = 512
FASTCONFORMER_WIN_LENGTH: Final[int] = 400
FASTCONFORMER_HOP_LENGTH: Final[int] = 160
FASTCONFORMER_PREEMPHASIS: Final[float] = 0.97
FASTCONFORMER_LOG_GUARD: Final[float] = float(2**-24)
FASTCONFORMER_NORM_EPS: Final[float] = 1e-5
_STFT_WIN_PAD: Final[int] = (FASTCONFORMER_N_FFT - FASTCONFORMER_WIN_LENGTH) // 2  # 56
_STFT_HALF_FFT: Final[int] = FASTCONFORMER_N_FFT // 2  # 256
_STFT_CAUSAL_NEED: Final[int] = _STFT_WIN_PAD + FASTCONFORMER_WIN_LENGTH  # 456


def _hertz_to_mel_slaney(freq: NDArray[np.float64] | float) -> NDArray[np.float64]:
    f_sp = 200.0 / 3.0
    min_log_hz = 1000.0
    min_log_mel = min_log_hz / f_sp
    logstep = float(np.log(6.4) / 27.0)
    f = np.asarray(freq, dtype=np.float64)
    linear = f / f_sp
    logged = min_log_mel + np.log(np.maximum(f, 1e-12) / min_log_hz) / logstep
    return np.asarray(np.where(f >= min_log_hz, logged, linear), dtype=np.float64)


def _mel_to_hertz_slaney(mels: NDArray[np.float64]) -> NDArray[np.float64]:
    f_sp = 200.0 / 3.0
    min_log_hz = 1000.0
    min_log_mel = min_log_hz / f_sp
    logstep = float(np.log(6.4) / 27.0)
    m = np.asarray(mels, dtype=np.float64)
    linear = f_sp * m
    logged = min_log_hz * np.exp(logstep * (m - min_log_mel))
    return np.asarray(np.where(m >= min_log_mel, logged, linear), dtype=np.float64)


@lru_cache(maxsize=4)
def build_slaney_mel_filterbank(
    *,
    num_frequency_bins: int = FASTCONFORMER_N_FFT // 2 + 1,
    num_mel_filters: int = FASTCONFORMER_MEL_BINS,
    min_frequency: float = 0.0,
    max_frequency: float = FASTCONFORMER_SAMPLE_RATE_HZ / 2.0,
    sampling_rate: int = FASTCONFORMER_SAMPLE_RATE_HZ,
) -> NDArray[np.float32]:
    """Builds a read-only ``(num_mel_filters, num_frequency_bins)`` float32 Slaney filterbank."""
    fft_freqs = np.linspace(0.0, sampling_rate / 2.0, num_frequency_bins, dtype=np.float64)
    mel_min = float(_hertz_to_mel_slaney(min_frequency))
    mel_max = float(_hertz_to_mel_slaney(max_frequency))
    mel_pts = np.linspace(mel_min, mel_max, num_mel_filters + 2, dtype=np.float64)
    hz_pts = _mel_to_hertz_slaney(mel_pts)
    f_diff = np.diff(hz_pts)
    slopes = np.expand_dims(hz_pts, 0) - np.expand_dims(fft_freqs, 1)
    down = (-slopes[:, :-2]) / f_diff[:-1]
    up = slopes[:, 2:] / f_diff[1:]
    fb = np.maximum(0.0, np.minimum(down, up))
    enorm = 2.0 / (hz_pts[2 : num_mel_filters + 2] - hz_pts[:num_mel_filters])
    fb *= enorm[None, :]
    out = np.ascontiguousarray(fb.T, dtype=np.float32)
    out.setflags(write=False)
    return out


@lru_cache(maxsize=2)
def build_hann_window_400_in_512() -> NDArray[np.float32]:
    """Builds a read-only periodic=False 400-sample Hann window centered inside n_fft=512."""
    n = np.arange(FASTCONFORMER_WIN_LENGTH, dtype=np.float64)
    win400 = (0.5 - 0.5 * np.cos(2.0 * np.pi * n / float(FASTCONFORMER_WIN_LENGTH - 1))).astype(
        np.float32
    )
    win512 = np.zeros(FASTCONFORMER_N_FFT, dtype=np.float32)
    win512[_STFT_WIN_PAD : _STFT_WIN_PAD + FASTCONFORMER_WIN_LENGTH] = win400
    win512.setflags(write=False)
    return win512


def _frames_to_log_mel(
    buf: NDArray[np.float32],
    *,
    n_frames: int,
    win400: NDArray[np.float32],
    mel_fb: NDArray[np.float32],
) -> NDArray[np.float32]:
    if n_frames <= 0:
        return np.zeros((0, mel_fb.shape[0]), dtype=np.float32)
    fft_in = np.zeros((n_frames, FASTCONFORMER_N_FFT), dtype=np.float32)
    starts = np.arange(n_frames, dtype=np.intp) * FASTCONFORMER_HOP_LENGTH + _STFT_WIN_PAD
    idx = starts[:, None] + np.arange(FASTCONFORMER_WIN_LENGTH, dtype=np.intp)[None, :]
    fft_in[:, _STFT_WIN_PAD : _STFT_WIN_PAD + FASTCONFORMER_WIN_LENGTH] = buf[idx] * win400[None, :]
    spec = np.fft.rfft(fft_in, n=FASTCONFORMER_N_FFT, axis=-1)
    power = spec.real.astype(np.float32) ** 2 + spec.imag.astype(np.float32) ** 2
    mel = power @ mel_fb.T
    return np.ascontiguousarray(np.log(mel + FASTCONFORMER_LOG_GUARD), dtype=np.float32)


def extract_fastconformer_log_mel(
    audio: NDArray[np.float32],
    *,
    normalize_per_feature: bool = False,
    preemphasis: float = FASTCONFORMER_PREEMPHASIS,
) -> NDArray[np.float32]:
    """Extracts ``(T, 128)`` float32 log-mel features matching HF FastConformer extractors."""
    x = np.asarray(audio, dtype=np.float32).reshape(-1)
    n_samp = int(x.size)
    if n_samp == 0:
        return np.zeros((0, FASTCONFORMER_MEL_BINS), dtype=np.float32)
    pre = np.empty_like(x)
    pre[0] = x[0]
    if n_samp > 1:
        pre[1:] = x[1:] - np.float32(preemphasis) * x[:-1]
    padded = np.pad(pre, (_STFT_HALF_FFT, _STFT_HALF_FFT), mode="constant", constant_values=0.0)
    n_valid = n_samp // FASTCONFORMER_HOP_LENGTH
    if n_valid == 0:
        # Preserve at least one frame on ultra-short padded clips
        padded = np.pad(padded, (0, max(0, FASTCONFORMER_N_FFT - padded.size)))
        n_valid = 1
    win400 = build_hann_window_400_in_512()[
        _STFT_WIN_PAD : _STFT_WIN_PAD + FASTCONFORMER_WIN_LENGTH
    ]
    mel_fb = build_slaney_mel_filterbank()
    log_mel = _frames_to_log_mel(padded, n_frames=n_valid, win400=win400, mel_fb=mel_fb)
    if normalize_per_feature and n_valid > 1:
        mean = log_mel.mean(axis=0, keepdims=True)
        var = ((log_mel - mean) ** 2).sum(axis=0, keepdims=True) / float(n_valid - 1)
        log_mel = np.ascontiguousarray(
            (log_mel - mean) / (np.sqrt(var) + FASTCONFORMER_NORM_EPS), dtype=np.float32
        )
    return log_mel


class StreamingCausalMelFrontend:
    """Strictly causal incremental 128-mel extractor matching offline ``center=True`` Nemotron mel.

    Pre-seeds ``256`` leading zero samples matching ``torch.stft(..., center=True,
    pad_mode="constant")`` so every frame emitted by arbitrary-size ``push`` calls and
    final ``flush`` matches ``extract_fastconformer_log_mel(..., normalize_per_feature=False)``
    with zero future leak beyond the 12.5 ms STFT half-window.
    """

    def __init__(self, *, preemphasis: float = FASTCONFORMER_PREEMPHASIS) -> None:
        self._preemphasis = np.float32(preemphasis)
        self._mel_fb = build_slaney_mel_filterbank()
        self._win400 = build_hann_window_400_in_512()[
            _STFT_WIN_PAD : _STFT_WIN_PAD + FASTCONFORMER_WIN_LENGTH
        ]
        self._started = False
        self._last_raw = np.float32(0.0)
        self._total_raw_samples = 0
        self._emitted_frames = 0
        self._pre_buf = np.zeros(_STFT_HALF_FFT, dtype=np.float32)

    def reset(self) -> None:
        """Clears filter and STFT window state for a new utterance."""
        self._started = False
        self._last_raw = np.float32(0.0)
        self._total_raw_samples = 0
        self._emitted_frames = 0
        self._pre_buf = np.zeros(_STFT_HALF_FFT, dtype=np.float32)

    def push(self, pcm: NDArray[np.float32]) -> NDArray[np.float32]:
        """Consumes mono 16 kHz float32 PCM and returns newly complete ``(T, 128)`` mel frames."""
        x = np.asarray(pcm, dtype=np.float32).reshape(-1)
        if x.size == 0:
            return np.zeros((0, FASTCONFORMER_MEL_BINS), dtype=np.float32)
        pre = np.empty_like(x)
        if not self._started:
            pre[0] = x[0]
            self._started = True
        else:
            pre[0] = x[0] - self._preemphasis * self._last_raw
        if x.size > 1:
            pre[1:] = x[1:] - self._preemphasis * x[:-1]
        self._last_raw = x[-1]
        self._total_raw_samples += int(x.size)

        buf = np.concatenate([self._pre_buf, pre])
        if buf.size < _STFT_CAUSAL_NEED:
            self._pre_buf = buf
            return np.zeros((0, FASTCONFORMER_MEL_BINS), dtype=np.float32)
        n_frames = (int(buf.size) - _STFT_CAUSAL_NEED) // FASTCONFORMER_HOP_LENGTH + 1
        out = _frames_to_log_mel(buf, n_frames=n_frames, win400=self._win400, mel_fb=self._mel_fb)
        self._emitted_frames += n_frames
        self._pre_buf = buf[n_frames * FASTCONFORMER_HOP_LENGTH :]
        return out

    def flush(self) -> NDArray[np.float32]:
        """Flushes trailing frames at utterance end matching ``center=True`` right zero padding."""
        if not self._started or self._total_raw_samples == 0:
            return np.zeros((0, FASTCONFORMER_MEL_BINS), dtype=np.float32)
        target_total = self._total_raw_samples // FASTCONFORMER_HOP_LENGTH
        remaining = target_total - self._emitted_frames
        if remaining <= 0:
            return np.zeros((0, FASTCONFORMER_MEL_BINS), dtype=np.float32)
        needed_buf = (remaining - 1) * FASTCONFORMER_HOP_LENGTH + _STFT_CAUSAL_NEED
        pad_right = max(_STFT_HALF_FFT, needed_buf - int(self._pre_buf.size))
        buf = np.concatenate([self._pre_buf, np.zeros(pad_right, dtype=np.float32)])
        out = _frames_to_log_mel(buf, n_frames=remaining, win400=self._win400, mel_fb=self._mel_fb)
        self._emitted_frames += remaining
        self._pre_buf = np.zeros(_STFT_HALF_FFT, dtype=np.float32)
        return out


__all__ = [
    "FASTCONFORMER_HOP_LENGTH",
    "FASTCONFORMER_LOG_GUARD",
    "FASTCONFORMER_MEL_BINS",
    "FASTCONFORMER_N_FFT",
    "FASTCONFORMER_NORM_EPS",
    "FASTCONFORMER_PREEMPHASIS",
    "FASTCONFORMER_SAMPLE_RATE_HZ",
    "FASTCONFORMER_WIN_LENGTH",
    "StreamingCausalMelFrontend",
    "build_hann_window_400_in_512",
    "build_slaney_mel_filterbank",
    "extract_fastconformer_log_mel",
]
