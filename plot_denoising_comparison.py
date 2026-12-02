#!/usr/bin/env python3
"""Create a noisy mixture, run the trained selector, and plot before/after.

Example:
  python plot_denoising_comparison.py --noise traffic --snr-db 5
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import signal

from generate_noises import NOISE_TYPES, make_noise
from train_filter_selector import (
    FS, MODEL_PATH, SEGMENT_SECONDS, features, read_wav, run_pipeline, joblib,
)

ROOT = Path(__file__).resolve().parent
DEFAULT_CLEAN = ROOT / "data" / "5703-47212-0000.wav"
OUTPUT_DIR = ROOT / "outputs" / "figures"


def dft_db(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    window = signal.windows.hann(len(x), sym=False)
    spec = np.fft.rfft(x * window)
    mag = np.abs(spec) / max(np.sum(window), 1e-12)
    if len(mag) > 2:
        mag[1:-1] *= 2
    freq = np.fft.rfftfreq(len(x), 1 / FS)
    return freq, 20 * np.log10(np.maximum(mag, 1e-10))


def select_and_filter(model, x: np.ndarray) -> tuple[np.ndarray, list[str]]:
    block_n = int(SEGMENT_SECONDS * FS)
    output, choices = [], []
    for start in range(0, len(x), block_n):
        block = x[start:start + block_n]
        model_block = block if len(block) >= FS // 2 else np.pad(block, (0, FS // 2 - len(block)))
        name = str(model.predict(features(model_block)[None, :])[0])
        output.append(run_pipeline(block, name))
        choices.append(name)
    return np.concatenate(output)[:len(x)], choices


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--noise", choices=NOISE_TYPES, default="traffic")
    parser.add_argument("--clean", type=Path, default=DEFAULT_CLEAN)
    parser.add_argument("--snr-db", type=float, default=5.0)
    parser.add_argument("--duration", type=float, default=6.0)
    parser.add_argument("--seed", type=int, default=947)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    if not MODEL_PATH.exists():
        parser.error(f"Trained model missing: {MODEL_PATH}. Run train_filter_selector.py train first.")
    if args.duration <= 0:
        parser.error("duration must be positive")

    _, clean = read_wav(args.clean)
    n = min(len(clean), round(args.duration * FS))
    if n < FS // 2:
        parser.error("Need at least 0.5 seconds of clean speech")
    clean = clean[:n]
    noise = make_noise(args.noise, n, FS, args.seed)
    noise *= np.sqrt(np.sum(clean ** 2) /
                     (np.sum(noise ** 2) * 10 ** (args.snr_db / 10) + 1e-15))
    noisy = clean + noise
    measured_snr = 10 * np.log10(np.sum(clean ** 2) / (np.sum(noise ** 2) + 1e-15))

    bundle = joblib.load(MODEL_PATH)
    denoised, choices = select_and_filter(bundle["model"], noisy)
    time = np.arange(n) / FS
    fig, axes = plt.subplots(2, 2, figsize=(14, 8), constrained_layout=True)
    axes[0, 0].plot(time, noisy, color="#d68432", lw=0.7)
    axes[0, 0].set(title="Before denoising: noisy mixture (time domain)", xlabel="Time (s)", ylabel="Amplitude")
    freq, mag = dft_db(noisy)
    axes[0, 1].plot(freq, mag, color="#d68432", lw=0.8)
    axes[0, 1].set(title="Before denoising: one-sided DFT", xlabel="Frequency (Hz)", ylabel="Magnitude (dBFS)", xlim=(0, FS / 2))
    axes[1, 0].plot(time, denoised, color="#218574", lw=0.7)
    axes[1, 0].set(title="After denoising: selected DSP pipeline (time domain)", xlabel="Time (s)", ylabel="Amplitude")
    freq, mag = dft_db(denoised)
    axes[1, 1].plot(freq, mag, color="#218574", lw=0.8)
    axes[1, 1].set(title="After denoising: one-sided DFT", xlabel="Frequency (Hz)", ylabel="Magnitude (dBFS)", xlim=(0, FS / 2))
    for ax in axes.flat:
        ax.grid(alpha=0.25)
    fig.suptitle(
        f"{args.noise} at target {args.snr_db:g} dB SNR "
        f"(measured {measured_snr:.2f} dB); selected: {', '.join(choices)}",
        fontsize=13,
    )
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output_path = args.output or OUTPUT_DIR / f"denoising_comparison_{args.noise}_{args.snr_db:g}dB.png"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180)
    plt.close(fig)
    print(f"Saved: {output_path}")
    print(f"Selected pipeline by block: {choices}")
    print(f"Measured input SNR: {measured_snr:.2f} dB")


if __name__ == "__main__":
    main()
