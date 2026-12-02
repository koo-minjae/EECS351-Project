#!/usr/bin/env python3
"""Train and run an ML selector over small DSP filter pipelines.

Examples:
  python generate_noises.py
  python train_filter_selector.py train
  python train_filter_selector.py denoise input.wav output.wav

Training labels use clean-reference reconstruction SNR to identify the best
candidate pipeline. At inference, the clean reference is unavailable; a random
forest predicts the pipeline from features of the noisy audio.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
from scipy import signal
from scipy.io import wavfile
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import GroupShuffleSplit
import joblib


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
NOISE_DIR = ROOT / "ml_noise_samples"
OUT = ROOT / "ml_selector"
MODEL_PATH = OUT / "filter_selector.joblib"
FS = 16_000
SNR_LEVELS = (-5, 0, 5, 10, 15)
SEGMENT_SECONDS = 3.0

# Keep the configuration bank deliberately small and interpretable.
# Cascade order is explicit; these are alternatives for the ML selector.
PIPELINES = {
    "identity": [],
    "voice_band_100_5000": ["band_100_5000"],
    "voice_band_150_4000": ["band_150_4000"],
    "voice_band_250_3400": ["band_250_3400"],
    "notch_60": ["notch_60"],
    "notch_then_100_5000": ["notch_60", "band_100_5000"],
    "notch_then_150_4000": ["notch_60", "band_150_4000"],
    "notch_then_250_3400": ["notch_60", "band_250_3400"],
}
FILTERS = {
    "band_100_5000": ("band", (100, 5000)),
    "band_150_4000": ("band", (150, 4000)),
    "band_250_3400": ("band", (250, 3400)),
    "notch_60": ("notch", 60),
}


def read_wav(path: Path) -> tuple[int, np.ndarray]:
    fs, x = wavfile.read(path)
    if x.ndim == 2:
        x = x.astype(np.float64).mean(axis=1)
    elif np.issubdtype(x.dtype, np.integer):
        x = x.astype(np.float64) / max(abs(np.iinfo(x.dtype).min), np.iinfo(x.dtype).max)
    else:
        x = x.astype(np.float64)
    if fs != FS:
        g = math.gcd(fs, FS)
        x = signal.resample_poly(x, FS // g, fs // g)
    x = np.nan_to_num(x)
    return FS, x - np.mean(x)


def apply_filter(x: np.ndarray, spec: tuple[str, object]) -> np.ndarray:
    kind, value = spec
    if kind == "band":
        # SOS filtering is stable and zero-phase for offline WAV processing.
        sos = signal.butter(4, value, btype="bandpass", fs=FS, output="sos")
        pad = min(len(x) - 1, 3 * (2 * len(sos) + 1))
        return signal.sosfiltfilt(sos, x, padlen=pad)
    b, a = signal.iirnotch(float(value), Q=30, fs=FS)
    pad = min(len(x) - 1, 3 * max(len(a), len(b)))
    return signal.filtfilt(b, a, x, padlen=pad)


def run_pipeline(x: np.ndarray, name: str) -> np.ndarray:
    y = x.copy()
    for filter_name in PIPELINES[name]:
        y = apply_filter(y, FILTERS[filter_name])
    return y


def reconstruction_snr(clean: np.ndarray, estimate: np.ndarray) -> float:
    error = clean - estimate
    return float(10 * np.log10((np.sum(clean ** 2) + 1e-15) / (np.sum(error ** 2) + 1e-15)))


def features(x: np.ndarray) -> np.ndarray:
    """Extract robust short-clip level and spectral shape features."""
    eps = 1e-12
    f, p = signal.welch(x, fs=FS, nperseg=min(1024, len(x)))
    bands = [(0, 80), (80, 250), (250, 1000), (1000, 3000), (3000, 7000)]
    total = np.sum(p) + eps
    ratios = [np.sum(p[(f >= lo) & (f < hi)]) / total for lo, hi in bands]
    zcr = np.mean(np.signbit(x[1:]) != np.signbit(x[:-1])) if len(x) > 1 else 0.0
    rms = np.sqrt(np.mean(x ** 2) + eps)
    peak = np.max(np.abs(x)) + eps
    crest = peak / rms
    frames = [x[i:i + FS // 2] for i in range(0, len(x) - FS // 2 + 1, FS // 2)]
    frame_rms = np.array([np.sqrt(np.mean(fr ** 2) + eps) for fr in frames])
    modulation = float(np.std(frame_rms) / (np.mean(frame_rms) + eps)) if len(frame_rms) else 0.0
    spectral_centroid = float(np.sum(f * p) / total)
    return np.asarray([np.log10(rms), crest, zcr, spectral_centroid, modulation, *ratios], dtype=float)


def clean_sources() -> list[tuple[str, np.ndarray]]:
    files = sorted(DATA.glob("*.wav"))
    if not files:
        raise FileNotFoundError(f"No clean WAV files found under {DATA}")
    result = []
    for path in files:
        _, x = read_wav(path)
        if len(x) >= int(SEGMENT_SECONDS * FS):
            result.append((path.stem, x))
    return result


def noise_sources() -> list[tuple[str, np.ndarray]]:
    files = sorted(NOISE_DIR.glob("*.wav"))
    if not files:
        raise FileNotFoundError(f"No noise WAV files found under {NOISE_DIR}; run generate_noises.py first")
    return [(path.stem, read_wav(path)[1]) for path in files]


def crop_pair(clean: np.ndarray, noise: np.ndarray, rng: np.random.Generator,
              n: int) -> tuple[np.ndarray, np.ndarray]:
    if len(clean) < n:
        clean = np.tile(clean, int(np.ceil(n / len(clean))))
    if len(noise) < n:
        noise = np.tile(noise, int(np.ceil(n / len(noise))))
    s0 = int(rng.integers(0, len(clean) - n + 1))
    n0 = int(rng.integers(0, len(noise) - n + 1))
    return clean[s0:s0 + n].copy(), noise[n0:n0 + n].copy()


def make_dataset(seed: int = 351) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    rng = np.random.default_rng(seed)
    clean_files, noises = clean_sources(), noise_sources()
    n = int(SEGMENT_SECONDS * FS)
    x_rows, labels, groups, descriptions = [], [], [], []
    for clean_id, clean in clean_files:
        for noise_id, noise in noises:
            for snr_db in SNR_LEVELS:
                s, v = crop_pair(clean, noise, rng, n)
                v *= np.sqrt(np.sum(s ** 2) / (np.sum(v ** 2) * 10 ** (snr_db / 10) + 1e-15))
                noisy = s + v
                scores = {name: reconstruction_snr(s, run_pipeline(noisy, name)) for name in PIPELINES}
                best = max(scores, key=scores.get)
                x_rows.append(features(noisy))
                labels.append(best)
                # Group split by clean source + noise source to reduce leakage.
                groups.append(f"{clean_id}::{noise_id}")
                descriptions.append(f"{clean_id}|{noise_id}|{snr_db}dB|best={best}")
    return np.vstack(x_rows), np.asarray(labels), np.asarray(groups), descriptions


def train(seed: int = 351) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    x, y, groups, descriptions = make_dataset(seed)
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=seed)
    train_idx, test_idx = next(splitter.split(x, y, groups))
    model = RandomForestClassifier(n_estimators=300, min_samples_leaf=2,
                                   class_weight="balanced", random_state=seed,
                                   n_jobs=-1)
    model.fit(x[train_idx], y[train_idx])
    predicted = model.predict(x[test_idx])
    result = {
        "sample_rate": FS,
        "pipeline_names": list(PIPELINES),
        "filters": {k: [v[0], v[1]] for k, v in FILTERS.items()},
        "pipelines": PIPELINES,
        "feature_count": int(x.shape[1]),
        "snr_levels_db": list(SNR_LEVELS),
        "segment_seconds": SEGMENT_SECONDS,
        "seed": seed,
        "group_split_accuracy": float(accuracy_score(y[test_idx], predicted)),
        "train_examples": int(len(train_idx)),
        "test_examples": int(len(test_idx)),
        "limitations": "Noise WAVs are synthetic approximations; validation must include independent real noise and speech recordings.",
    }
    joblib.dump({"model": model, "metadata": result}, MODEL_PATH)
    (OUT / "training_summary.json").write_text(json.dumps(result, indent=2))
    (OUT / "training_examples.txt").write_text("\n".join(descriptions) + "\n")
    print(json.dumps(result, indent=2))


def denoise(input_path: Path, output_path: Path) -> None:
    bundle = joblib.load(MODEL_PATH)
    _, x = read_wav(input_path)
    segment = int(SEGMENT_SECONDS * FS)
    # One prediction per three-second block allows conditions to change over time.
    chunks = []
    selected = []
    for start in range(0, len(x), segment):
        block = x[start:start + segment]
        if len(block) < FS // 2:
            block = np.pad(block, (0, FS // 2 - len(block)))
        name = bundle["model"].predict(features(block)[None, :])[0]
        chunks.append(run_pipeline(x[start:start + segment], name))
        selected.append(name)
    y = np.concatenate(chunks)[:len(x)]
    peak = max(np.max(np.abs(x)), np.max(np.abs(y)), 1e-12)
    gain = min(1.0, 0.98 / peak)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    wavfile.write(output_path, FS, np.round(np.clip(y * gain, -1, 1) * 32767).astype(np.int16))
    print(json.dumps({"output": str(output_path), "sample_rate": FS,
                      "selected_pipelines_by_block": selected,
                      "shared_gain": float(gain)}, indent=2))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    tr = sub.add_parser("train")
    tr.add_argument("--seed", type=int, default=351)
    dn = sub.add_parser("denoise")
    dn.add_argument("input", type=Path)
    dn.add_argument("output", type=Path)
    args = p.parse_args()
    if args.command == "train":
        train(args.seed)
    else:
        if not MODEL_PATH.exists():
            p.error(f"Model not found at {MODEL_PATH}; run the train command first")
        denoise(args.input, args.output)


if __name__ == "__main__":
    main()
