#!/usr/bin/env python3

from pathlib import Path

import librosa
import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf
from scipy import signal


FS = 16_000
DURATION = 5
INPUT_SNR_DB = 5
NUM_TAPS = 513
PROJECT_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = PROJECT_DIR / "speech_filter_results"


def energy_ratio_db(numerator, denominator):
    return 10 * np.log10(np.sum(numerator**2) / np.sum(denominator**2))


# Load the first five seconds of the reference speech at 16 kHz.
audio_path = librosa.ex("libri1")
speech, _ = librosa.load(audio_path, sr=FS, mono=True, duration=DURATION)
speech = speech.astype(np.float64)
if len(speech) <= FS:
    raise ValueError("The speech clip must be longer than one second for evaluation.")
t = np.arange(len(speech)) / FS

# Generate low-frequency rumble and add a 60 Hz tone.
rng = np.random.default_rng(351)
rumble_sos = signal.butter(4, 300, fs=FS, output="sos")
rumble = signal.sosfilt(rumble_sos, rng.standard_normal(len(speech)))

# Start with equal RMS contributions from rumble and hum.
rumble /= np.sqrt(np.mean(rumble**2))
hum = np.sqrt(2) * np.sin(2 * np.pi * 60 * t)
raw_noise = rumble + hum

# Scale the combined noise to the requested input SNR.
scale = np.linalg.norm(speech) / np.linalg.norm(raw_noise)
noise = raw_noise * scale * 10 ** (-INPUT_SNR_DB / 20)
noisy = speech + noise

# Each entry contains the numerator, denominator, and FIR delay in samples.
fir_delay = (NUM_TAPS - 1) // 2
bandpass = signal.firwin(
    NUM_TAPS, [150, 4000], pass_zero=False, window="hamming", fs=FS
)
highpass = signal.firwin(
    NUM_TAPS, 150, pass_zero=False, window="hamming", fs=FS
)
notch_b, notch_a = signal.iirnotch(60, Q=10, fs=FS)

filters = {
    "fir_bandpass": (bandpass, [1.0], fir_delay),
    "fir_highpass": (highpass, [1.0], fir_delay),
    "iir_notch": (notch_b, notch_a, 0),
}

# Use the same interior interval for every filter and the noisy baseline.
# This leaves time for the notch's startup transient to decay.
edge = int(0.5 * FS)
valid = slice(edge, len(speech) - edge)
reference = speech[valid]
clips = {"reference": reference, "noisy": noisy[valid]}

print(f"Input SNR on evaluation interval: "
      f"{energy_ratio_db(reference, noise[valid]):.2f} dB")
print(f"{'Filter':<16} {'Output SNR':>12} {'Recon. SNR':>12}")

fig, (ax_response, ax_psd) = plt.subplots(2, 1, figsize=(9, 7))

for name, (b, a, delay) in filters.items():
    # Evaluate the FIR output 'delay' samples later to align it to the input.
    # The causal IIR keeps its frequency-dependent phase response.
    aligned = slice(valid.start + delay, valid.stop + delay)
    speech_out = signal.lfilter(b, a, speech)[aligned]
    noise_out = signal.lfilter(b, a, noise)[aligned]
    output = speech_out + noise_out
    clips[name] = output

    output_snr = energy_ratio_db(speech_out, noise_out)
    recon_snr = energy_ratio_db(reference, output - reference)
    print(f"{name:<16} {output_snr:>9.2f} dB {recon_snr:>9.2f} dB")

    # Include 60 Hz exactly so the frequency grid captures the notch.
    frequencies = np.sort(np.r_[np.linspace(0, FS / 2, 8193), 60])
    f, response = signal.freqz(b, a, worN=frequencies, fs=FS)
    ax_response.plot(
        f, 20 * np.log10(np.maximum(np.abs(response), 1e-8)), label=name
    )

for label, samples in {"Reference speech": speech, "Added noise": noise}.items():
    f, psd = signal.welch(samples, fs=FS, nperseg=8192)
    ax_psd.plot(f, 10 * np.log10(np.maximum(psd, 1e-20)), label=label)

ax_response.set(xlim=(0, FS / 2), ylim=(-80, 5),
                xlabel="Frequency (Hz)", ylabel="Filter magnitude (dB)")
ax_psd.set(xlim=(0, 1000), xlabel="Frequency (Hz)", ylabel="PSD (dB/Hz)")
for ax in (ax_response, ax_psd):
    ax.grid(alpha=0.3)
    ax.legend()

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
fig.tight_layout()
fig.savefig(OUTPUT_DIR / "filter_comparison.png", dpi=150)

# Use one playback gain for all files so loudness differences are preserved.
peak = max(np.max(np.abs(samples)) for samples in clips.values())
playback_gain = min(1.0, 0.98 / peak)
for name, samples in clips.items():
    sf.write(OUTPUT_DIR / f"{name}.wav", playback_gain * samples, FS)

# Display the figure in interactive IDE sessions. In a terminal/headless run,
# the saved PNG is the deliverable and there is no GUI window to open.
if plt.isinteractive():
    plt.show()
else:
    plt.close(fig)
