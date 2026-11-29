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
- [Speech_Noise_Final_Report.pdf](Speech_Noise_Final_Report.pdf): printable report.
- [outputs/test_primary.csv](outputs/test_primary.csv): all twelve final outcomes.
- [progress/](progress/): earlier code, reports, data, plots, and pilot audio.

## Setup and verification

Python 3.12 was used. All source WAVs and outputs are included; no dataset download is required. From this folder:

```sh
python -m venv .venv
```

Activate it with `.venv\Scripts\Activate.ps1` in Windows PowerShell, `source .venv/Scripts/activate` in Windows Git Bash, or `source .venv/bin/activate` on macOS/Linux. Then:

```sh
python -m pip install -r requirements.txt
python verify_package.py
```

Verification checks frozen source/data hashes, recomputes the twelve selected-filter scores, checks audio exports, and checks local website assets.

## Reproduce the study

```sh
python final_analysis.py develop
python final_analysis.py evaluate
python build_deliverables.py
python build_website.py
```

These commands overwrite generated outputs. Scores should agree within floating-point tolerance. Timing depends on the machine and load. The original analysis code, protocol, and WAV bytes are preserved. `frozen_selection.json` records their hashes; `.gitattributes` preserves LF line endings on Windows so the hashes remain valid.

The time split is 0–5 s for development, 5–10 s for demonstration/sampling, and 10–13 s for final testing. Seeds are in `protocol.json`. Reproduction is not a new unseen test; do not retune on final-test results and describe the same clips as unseen.

To regenerate the earlier progress work:

```sh
python progress/progress_analysis.py
```

## Filter a new WAV

Choose the command matching the known noise condition:

```sh
python denoise.py input.wav output.wav --mode rumble_hum
python denoise.py input.wav output.wav --mode white_noise
```

The utility averages stereo channels, resamples to 16 kHz if needed, removes the mean, and applies the selected offline filter. It writes filtered audio and a matching input copy with shared gain. It does not report SNR without a clean reference or separate other speakers.

## File guide

| Path | Contents |
| --- | --- |
| `final_analysis.py` | Noise generation, filtering, SNR, plots, sampling experiment |
| `denoise.py` | WAV processing utility |
| `build_deliverables.py` | Report and audio-demo builder |
| `build_website.py` | Website styling, inline embed, compressed SVG export |
| `verify_package.py` | Reproduction and packaging checks |
| `protocol.json`, `frozen_selection.json` | Experiment settings, selections, hashes |
| `data/` | Source WAVs and original attribution notices |
| `outputs/` | CSV results, metadata, figures, 36 final audio files |
| `progress/` | Earlier development sweep and progress materials |
| `site/` | Editable CSS, HTML template, and Google Sites content |
| `docs/` | GitHub instructions and detailed analysis notes |

The full spectrogram SVG is stored as `outputs/figures/03_final_spectrograms.svgz`, a lossless gzip of the original SVG. The uncompressed file exceeded GitHub's 100 MiB file limit. All included files are below that limit; Git LFS is not required. Use the PNG for convenient viewing. `build_website.py` recompresses the SVG after regeneration; the large uncompressed path is ignored by Git. To recover it:

```sh
python -c "import gzip,pathlib; p=pathlib.Path('outputs/figures/03_final_spectrograms.svgz'); p.with_suffix('.svg').write_bytes(gzip.decompress(p.read_bytes()))"
```

## Sources and reuse

Garth Comira narrates *Ashiel Mystery – A Detective Story*, chapter 2. Heather Barnett narrates Jane Austen's *Sense and Sensibility*, chapter 18. The audio comes from LibriSpeech and the librosa example collection. Keep the CC BY 4.0 notices with the audio and derivatives; see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

No blanket license is applied to this mixed-content repository. A license for original project code has not been selected.

## Push to GitHub

Follow [docs/GITHUB_PUSH.md](docs/GITHUB_PUSH.md). This folder has no remote, credentials, or pre-created commit history. Extract and push its contents rather than the delivery ZIP itself.
