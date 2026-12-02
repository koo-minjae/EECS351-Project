#!/usr/bin/env python3
"""Generate reproducible synthetic real-world-style noise WAVs.

These are signal models, not recordings of actual environments. They are useful
for prototyping paired training mixtures; generalization should later be checked
with held-out real noise recordings.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from scipy import signal
from scipy.io import wavfile


FS = 16_000
DEFAULT_DURATION = 30.0
ROOT = Path(__file__).resolve().parent
OUT = ROOT / "ml_noise_samples"


def normalize(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    x -= np.mean(x)
    peak = np.max(np.abs(x))
    return x / peak if peak > 0 else x


def colored_noise(rng: np.random.Generator, n: int, fs: int,
                  low: float, high: float) -> np.ndarray:
    """Band-limit random noise to approximate a broad environmental sound."""
    x = rng.standard_normal(n)
    sos = signal.butter(4, [low, high], btype="bandpass", fs=fs, output="sos")
    return signal.sosfiltfilt(sos, x)


def modulate(x: np.ndarray, fs: int, rng: np.random.Generator,
             rate: float = 0.5, depth: float = 0.35) -> np.ndarray:
    t = np.arange(len(x)) / fs
    phase = rng.uniform(0, 2 * np.pi)
    envelope = 1 - depth + depth * (0.5 + 0.5 * np.sin(2 * np.pi * rate * t + phase))
    return x * envelope


def make_noise(kind: str, n: int, fs: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t = np.arange(n) / fs
    white = rng.standard_normal(n)

    if kind == "traffic":
        # Low rumble plus slowly changing broadband engine/tire wash.
        low = signal.sosfiltfilt(signal.butter(4, 180, fs=fs, output="sos"), white)
        wash = colored_noise(rng, n, fs, 180, min(2400, fs / 2 - 1))
        x = low + 0.45 * modulate(wash, fs, rng, 0.12, 0.6)
    elif kind == "fan_ac":
        x = colored_noise(rng, n, fs, 70, 900)
        for f, a in [(60, 0.22), (120, 0.09), (180, 0.04)]:
            x += a * np.sin(2 * np.pi * f * t + rng.uniform(0, 2 * np.pi))
        x = modulate(x, fs, rng, 0.08, 0.12)
    elif kind == "crowd_babble":
        # Many independent speech-band noise streams with asynchronous syllabic envelopes.
        x = np.zeros(n)
        for _ in range(10):
            voice = colored_noise(rng, n, fs, 180, min(3800, fs / 2 - 1))
            rate = rng.uniform(2.0, 5.0)
            voice = modulate(voice, fs, rng, rate, 0.85)
            x += voice / np.sqrt(10)
    elif kind == "competing_speech":
        x = colored_noise(rng, n, fs, 120, min(4000, fs / 2 - 1))
        # Speech-like phrase gaps and syllabic amplitude changes.
        envelope = np.zeros(n)
        cursor = 0
        while cursor < n:
            phrase = int(rng.uniform(1.0, 3.0) * fs)
            gap = int(rng.uniform(0.15, 0.6) * fs)
            end = min(n, cursor + phrase)
            envelope[cursor:end] = 0.25 + 0.75 * modulate(
                np.ones(end - cursor), fs, rng, rng.uniform(2, 5), 0.7
            )
            cursor = end + gap
        x *= envelope
    elif kind == "wind":
        gust = rng.standard_normal(n)
        # Smooth random envelope gives broadband gusts with strong low-frequency energy.
        smooth_n = max(3, int(0.8 * fs) | 1)
        envelope = np.convolve(np.abs(gust), np.ones(smooth_n) / smooth_n, mode="same")
        envelope /= max(np.max(envelope), 1e-12)
        low = signal.sosfiltfilt(signal.butter(4, 500, fs=fs, output="sos"), white)
        x = low * (0.15 + 1.5 * envelope)
    elif kind == "rain":
        x = colored_noise(rng, n, fs, 400, min(7000, fs / 2 - 1))
        # Sparse small transients approximate individual drops on a continuous bed.
        impulses = np.zeros(n)
        count = max(1, n // 1800)
        idx = rng.integers(0, n, count)
        impulses[idx] = rng.uniform(0.2, 1.0, count)
        kernel = signal.windows.gaussian(81, std=12)
        x += 0.12 * signal.fftconvolve(impulses, kernel, mode="same")
    elif kind == "birds_insects":
        x = 0.18 * colored_noise(rng, n, fs, 1000, min(6500, fs / 2 - 1))
        for _ in range(max(8, int(n / fs * 2))):
            start = int(rng.integers(0, max(1, n - fs // 8)))
            length = int(rng.uniform(0.025, 0.12) * fs)
            stop = min(n, start + length)
            tt = np.arange(stop - start) / fs
            freq = rng.uniform(1800, 5000)
            env = np.sin(np.linspace(0, np.pi, stop - start)) ** 2
            x[start:stop] += env * np.sin(2 * np.pi * freq * tt)
    elif kind == "machinery":
        x = colored_noise(rng, n, fs, 70, min(2500, fs / 2 - 1))
        base = rng.choice([30.0, 50.0, 60.0, 90.0])
        for harmonic in range(1, 9):
            f = base * harmonic
            if f < fs / 2:
                x += (0.35 / harmonic) * np.sin(2 * np.pi * f * t + rng.uniform(0, 2 * np.pi))
        x = modulate(x, fs, rng, 0.4, 0.15)
    elif kind == "keyboard_office":
        x = 0.12 * colored_noise(rng, n, fs, 100, min(5000, fs / 2 - 1))
        impulses = np.zeros(n)
        count = max(1, int(n / fs * 3))
        impulses[rng.integers(0, n, count)] = rng.uniform(0.3, 1.0, count)
        x += signal.fftconvolve(impulses, signal.windows.exponential(120, 0, 0.018 * fs), mode="same")
    elif kind == "footsteps_handling":
        x = 0.06 * white
        spacing = int(0.55 * fs)
        for start in range(int(rng.integers(0, spacing)), n, spacing):
            length = min(int(0.12 * fs), n - start)
            env = np.exp(-np.arange(length) / (0.025 * fs))
            thump = colored_noise(rng, length, fs, 45, min(800, fs / 2 - 1))
            x[start:start + length] += 0.8 * env * thump
    elif kind == "electronic_hiss_hum":
        x = 0.55 * white
        for f, a in [(50, 0.4), (60, 0.35), (100, 0.15), (120, 0.12)]:
            x += a * np.sin(2 * np.pi * f * t + rng.uniform(0, 2 * np.pi))
    elif kind == "room_reverb":
        # Diffuse synthetic reverberant tail; apply to a noise bed, not target speech.
        dry = colored_noise(rng, n, fs, 120, min(5000, fs / 2 - 1))
        ir_len = int(1.2 * fs)
        ir_t = np.arange(ir_len) / fs
        ir = rng.standard_normal(ir_len) * np.exp(-6.91 * ir_t / 0.55)
        ir[0] += 2.0
        ir /= np.sqrt(np.sum(ir ** 2))
        x = signal.fftconvolve(dry, ir, mode="full")[:n]
    else:
        raise ValueError(f"Unknown noise type: {kind}")
    return normalize(x)


NOISE_TYPES = ["traffic", "fan_ac", "crowd_babble", "competing_speech", "wind",
               "rain", "birds_insects", "machinery", "keyboard_office",
               "footsteps_handling", "electronic_hiss_hum", "room_reverb"]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--duration", type=float, default=DEFAULT_DURATION)
    p.add_argument("--sample-rate", type=int, default=FS)
    p.add_argument("--seed", type=int, default=351)
    p.add_argument("--output-dir", type=Path, default=OUT)
    p.add_argument("--types", nargs="+", choices=NOISE_TYPES, default=NOISE_TYPES)
    args = p.parse_args()
    if args.duration <= 0 or args.sample_rate < 8000:
        p.error("duration must be positive and sample rate at least 8000 Hz")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    n = round(args.duration * args.sample_rate)
    for i, kind in enumerate(args.types):
        x = make_noise(kind, n, args.sample_rate, args.seed + i)
        wavfile.write(args.output_dir / f"{kind}.wav", args.sample_rate,
                      np.round(x * 32767).astype(np.int16))
    print(f"Wrote {len(args.types)} noise WAVs to {args.output_dir}")


if __name__ == "__main__":
    main()
