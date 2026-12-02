#!/usr/bin/env python3
"""Plot clean speech, a generated noise, and their noisy mixture in time and DFT.

Example:
  python plot_noise_mixing.py --noise traffic --snr-db 5
  python plot_noise_mixing.py --noise crowd_babble --snr-db 0 --duration 2

If the requested generated noise WAV is missing, it is created with the same
generator and seed as generate_noises.py. The figure is saved under outputs/.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import signal
from scipy.io import wavfile

from generate_noises import FS as DEFAULT_FS, NOISE_TYPES, OUT as NOISE_DIR, make_noise


ROOT = Path(__file__).resolve().parent
CLEAN_DIR = ROOT / "data"
OUTPUT_DIR = ROOT / "outputs" / "figures"


def read_mono(path: Path, target_fs: int) -> tuple[np.ndarray, int]:
    fs, x = wavfile.read(path)
    if x.ndim == 2:
        x = x.astype(np.float64).mean(axis=1)
    elif np.issubdtype(x.dtype, np.integer):
        x = x.astype(np.float64) / max(abs(np.iinfo(x.dtype).min), np.iinfo(x.dtype).max)
    else:
        x = x.astype(np.float64)
    x = x - np.mean(x)
    if fs != target_fs:
        g = np.gcd(fs, target_fs)
        x = signal.resample_poly(x, target_fs // g, fs // g)
    return x, target_fs


def one_sided_dft(x: np.ndarray, fs: int) -> tuple[np.ndarray, np.ndarray]:
    """Return Hann-windowed, one-sided amplitude spectrum with coherent gain removed."""
    window = signal.windows.hann(len(x), sym=False)
    spectrum = np.fft.rfft(x * window)
    amplitude = np.abs(spectrum) / max(np.sum(window), 1e-12)
    if len(amplitude) > 2:
        amplitude[1:-1] *= 2
    frequencies = np.fft.rfftfreq(len(x), d=1 / fs)
    return frequencies, 20 * np.log10(np.maximum(amplitude, 1e-10))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--noise", choices=NOISE_TYPES, default="traffic")
    parser.add_argument("--clean", type=Path, default=CLEAN_DIR / "5703-47212-0000.wav")
    parser.add_argument("--snr-db", type=float, default=5.0)
    parser.add_argument("--duration", type=float, default=3.0)
    parser.add_argument("--seed", type=int, default=351)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    if args.duration <= 0:
        parser.error("duration must be positive")
    fs = DEFAULT_FS
    clean, _ = read_mono(args.clean, fs)
    n = min(len(clean), round(args.duration * fs))
    if n < 2:
        parser.error("The selected clean recording is too short")
    clean = clean[:n]

    noise_path = NOISE_DIR / f"{args.noise}.wav"
    if noise_path.exists():
        noise, _ = read_mono(noise_path, fs)
        if len(noise) < n:
            reps = int(np.ceil(n / len(noise)))
            noise = np.tile(noise, reps)
        noise = noise[:n]
    else:
        noise = make_noise(args.noise, n, fs, args.seed)
    noise = noise - np.mean(noise)

    # SNR_dB = 10 log10(P_clean / P_noise); solve for the noise scale alpha.
    alpha = np.sqrt(np.sum(clean ** 2) /
                    (np.sum(noise ** 2) * 10 ** (args.snr_db / 10) + 1e-15))
    scaled_noise = alpha * noise
    mixture = clean + scaled_noise
    measured_snr = 10 * np.log10(np.sum(clean ** 2) / (np.sum(scaled_noise ** 2) + 1e-15))

    time = np.arange(n) / fs
    series = [("Clean speech", clean), (f"Generated {args.noise} noise (scaled)", scaled_noise),
              ("Noisy mixture = speech + noise", mixture)]
    fig, axes = plt.subplots(3, 2, figsize=(14, 10), constrained_layout=True,
                             sharex="col")
    colors = ["#2876aa", "#d68432", "#218574"]
    for row, ((label, samples), color) in enumerate(zip(series, colors)):
        axes[row, 0].plot(time, samples, lw=0.8, color=color)
        axes[row, 0].set_ylabel("Amplitude")
        axes[row, 0].set_title(label)
        axes[row, 0].grid(alpha=0.25)
        freq, mag_db = one_sided_dft(samples, fs)
        axes[row, 1].plot(freq, mag_db, lw=0.9, color=color)
        axes[row, 1].set_ylabel("Magnitude (dBFS)")
        axes[row, 1].set_title(f"One-sided DFT magnitude — {label}")
        axes[row, 1].set_xlim(0, fs / 2)
        axes[row, 1].grid(alpha=0.25)
    axes[0, 0].set_title("Clean speech — time domain")
    axes[1, 0].set_title(f"Scaled {args.noise} noise — time domain")
    axes[2, 0].set_title("Noisy mixture = speech + noise — time domain")
    axes[0, 1].set_title("Clean speech — DFT")
    axes[1, 1].set_title(f"Scaled {args.noise} noise — DFT")
    axes[2, 1].set_title("Noisy mixture — DFT")
    axes[0, 0].set_xlabel("Time (s)")
    axes[1, 0].set_xlabel("Time (s)")
    axes[2, 0].set_xlabel("Time (s)")
    for row in range(3):
        axes[row, 1].set_xlabel("Frequency (Hz)")
    fig.suptitle(
        f"Noise mixing at target SNR {args.snr_db:g} dB "
        f"(measured {measured_snr:.2f} dB); each signal shown separately",
        fontsize=14,
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output = args.output or OUTPUT_DIR / f"noise_mixing_{args.noise}_{args.snr_db:g}dB.png"
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180)
    plt.close(fig)
    print(f"Saved plot: {output}")
    print(f"Noise scale alpha: {alpha:.6g}; measured SNR: {measured_snr:.2f} dB")
    print("Mixing: x[n] = s[n] + alpha*v[n]")


if __name__ == "__main__":
    main()
