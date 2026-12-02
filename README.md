# Speech Noise Reduction

EECS 351 project on reducing steady background noise using FIR band-pass and 60 Hz notch filters. Two narration excerpts are mixed with synthetic rumble/hum or white noise at 0, 5, and 10 dB input SNR. Settings are selected on development excerpts and evaluated on separate excerpts from the same speakers.

[Project website](https://sites.google.com/view/eecs351-speech-reduction-noise/final-results)

| Noise | Selected filter | Mean SNR change | Improved |
| --- | --- | ---: | ---: |
| Rumble/hum | 60 Hz notch + 80–6000 Hz FIR | +1.09 dB | 5/6 |
| White noise | 80–4000 Hz FIR | +1.42 dB | 5/6 |

Ten of twelve test mixtures improved. Both failures occurred for Garth at 10 dB input SNR. Reconstruction SNR counts residual noise and speech distortion. This is a small controlled study with synthetic interference; no human listening or intelligibility study is claimed.

![Development and final-test results](outputs/figures/01_final_performance.png)

## View the work

- [index.html](index.html): website report, four figures, two audio triplets, and code. Open locally and keep the folders together.
- [Final_Report.html](Final_Report.html): self-contained report with all 36 audio clips.

## Setup and verification

Python 3.12 was used. All source WAVs and outputs are included; no dataset download is required.

## Reproduce the study

```sh
python final_analysis.py develop
python final_analysis.py evaluate
python build_deliverables.py
python build_website.py
```

## Experimental ML filter selector

The following scripts are a separate extension; they do not change the frozen
DSP study above. `generate_noises.py` creates reproducible, synthetic WAV
approximations for traffic, fan/AC, crowd babble, competing speech, wind, rain,
birds/insects, machinery, office keyboard sounds, footsteps/handling, electronic
hiss/hum, and a reverberant noise bed. These are simulations, not environmental
recordings. Room reverberation in particular is an acoustic effect; this script
generates a reverberant noise example, not reverberated clean speech.

```sh
python generate_noises.py
python plot_noise_mixing.py --noise traffic --snr-db 5
python train_filter_selector.py train
python train_filter_selector.py denoise path/to/noisy.wav path/to/filtered.wav
```

`plot_noise_mixing.py` shows the clean speech, the SNR-scaled generated noise,
and their sum in separate rows, each with a time-domain plot and a one-sided
DFT magnitude spectrum. It saves the figure to
`outputs/figures/noise_mixing_<noise>_<snr>dB.png` by default. The mix uses

\[
x[n]=s[n]+\alpha v[n],\qquad
\alpha=\sqrt{\frac{\sum_n s[n]^2}{\sum_n v[n]^2\,10^{\mathrm{SNR}_{dB}/10}}}.
\]

You can choose another generated category with `--noise`, another clean source
with `--clean`, and another SNR with `--snr-db`. Each invocation creates one
mixture at the single requested SNR. To inspect multiple SNRs, run the command
once per level, for example `--snr-db -5`, `--snr-db 0`, `--snr-db 5`, and
`--snr-db 10`; the output filenames include the chosen level.

Training mixes the clean WAVs in `data/` with the generated noise files at -5,
0, 5, 10, and 15 dB SNR. For each mixture, it scores a small bank of interpretable
filter pipelines against the known clean reference, then trains a random forest
to predict the best pipeline from features of the noisy audio. At runtime, it
selects a pipeline independently for each three-second block. A pipeline can
combine a 60 Hz notch and a voice-band filter in sequence. The training model,
summary, and example labels are written under `ml_selector/`.

The selector is an experimental baseline, not a general-purpose speech denoiser.
Its current labels are based on reconstruction SNR, which penalizes both noise
and changes to the speech; it has no intelligibility or listening-test objective.
Its synthetic noise models do not establish performance on real traffic, wind,
people, or microphones. For a credible generalization result, add multiple
independent real noise recordings, hold out entire speech and noise sources, and
compare with listening tests and speech-quality/intelligibility measures. The
generated dataset may also be small for a reliable ML model.

These commands overwrite generated outputs. Scores should agree within floating-point tolerance. Timing depends on the machine and load. The original analysis code, protocol, and WAV bytes are preserved. `frozen_selection.json` records their hashes; `.gitattributes` preserves LF line endings on Windows so the hashes remain valid.

The time split is 0–5 s for development, 5–10 s for demonstration/sampling, and 10–13 s for final testing. Seeds are in `protocol.json`. Reproduction is not a new unseen test; do not retune on final-test results and describe the same clips as unseen.

## File guide

| Path | Contents |
| --- | --- |
| `final_analysis.py` | Noise generation, filtering, SNR, plots, sampling experiment |
| `denoise.py` | WAV processing utility |
| `protocol.json`, `frozen_selection.json` | Experiment settings, selections, hashes |
| `data/` | Source WAVs and original attribution notices |
| `outputs/` | CSV results, metadata, figures, 36 final audio files |

The full spectrogram SVG is stored as `outputs/figures/03_final_spectrograms.svgz`, a lossless gzip of the original SVG. The uncompressed file exceeded GitHub's 100 MiB file limit. All included files are below that limit; Git LFS is not required. Use the PNG for convenient viewing. `build_website.py` recompresses the SVG after regeneration; the large uncompressed path is ignored by Git. To recover it:

```sh
python -c "import gzip,pathlib; p=pathlib.Path('outputs/figures/03_final_spectrograms.svgz'); p.with_suffix('.svg').write_bytes(gzip.decompress(p.read_bytes()))"
```

## Sources and reuse

Garth Comira narrates *Ashiel Mystery – A Detective Story*, chapter 2. 
Heather Barnett narrates Jane Austen's *Sense and Sensibility*, chapter 18. 
The audio comes from LibriSpeech and the librosa example collection. Keep the CC BY 4.0
(THIRD_PARTY_NOTICES.md).

No blanket license is applied to this mixed-content repository. A license for original project code has not been selected.
