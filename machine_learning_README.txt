MACHINE LEARNING NOISE-REDUCTION UPDATE
=======================================

This note describes the experimental ML filter-selector workflow in this
project. Run commands from the EECS351-Project directory. If the virtual
environment is active, use `python`; otherwise use the Python executable where
the dependencies are installed. Required packages are listed in requirements.txt.


QUICK START: RUN THESE COMMANDS IN ORDER
----------------------------------------

From a terminal, first enter the project directory (adjust the path if the
project is stored elsewhere):

    cd "/Users/sehyun/Documents/EECS 351/Final Project/EECS351-Project"

Install the listed dependencies into the Python environment used to run the
scripts, then generate noise, train the selector, and make the before/after
figure:

    python3 -m pip install -r requirements.txt
    python3 generate_noises.py
    python3 train_filter_selector.py train
    python3 plot_denoising_comparison.py --noise traffic --snr-db 5

The final command saves:

    outputs/figures/denoising_comparison_traffic_5dB.png

To first see clean speech, scaled noise, and their mixture separately, run:

    python3 plot_noise_mixing.py --noise traffic --snr-db 5

This saves `outputs/figures/noise_mixing_traffic_5dB.png`. The selector must be
trained before running the denoising-comparison command. If the terminal says a
package such as scipy is missing, install requirements using the same Python
command/environment you use to launch the scripts.


1. CREATING THE NOISE AND TRAINING DATA
---------------------------------------

The clean reference speech WAV files are in:

    data/

The noise generator is:

    generate_noises.py

Run it with:

    python generate_noises.py

By default, it writes 12 synthetic noise WAV files to ml_noise_samples/:

    traffic             fan_ac              crowd_babble
    competing_speech    wind                rain
    birds_insects       machinery           keyboard_office
    footsteps_handling  electronic_hiss_hum room_reverb

These are algorithmic approximations, not actual environmental recordings.
In particular, room_reverb currently creates a reverberant noise bed; it does
not add room reverberation to the clean speech itself. For stronger claims about
real-world performance, add independent recorded noise examples and test on
recordings not used for training.

The generator produces 12 base noise WAV files. It does not itself produce
SNR-scaled mixtures. The training script uses 5 SNR levels:

    -5, 0, 5, 10, and 15 dB

The current project has 2 clean speech WAV files, so the current number of
training mixtures is:

    2 clean files x 12 noise files x 5 SNR levels = 120 mixtures

Each mixture is a 3-second randomly selected excerpt. The noise is scaled to
the requested SNR and added to the clean speech:

    x[n] = s[n] + alpha*v[n]

where s[n] is clean speech, v[n] is the generated noise, and

    alpha = sqrt(sum(s[n]^2) / (sum(v[n]^2) * 10^(SNR_dB/10)))

SNR is the ratio of clean-speech power to noise power:

    SNR_dB = 10*log10(P_speech / P_noise)

Lower SNR means louder noise relative to speech. For example, -5 dB is noisier
than 10 dB.

To display clean speech, scaled noise, and their mixture in separate time-domain
and DFT panels, run:

    python plot_noise_mixing.py --noise traffic --snr-db 5

The figure is saved to:

    outputs/figures/noise_mixing_traffic_5dB.png

Change `traffic` to any of the 12 noise category names and change the SNR as
desired. One invocation displays one SNR. For example, use `--snr-db -5`,
`--snr-db 0`, `--snr-db 5`, `--snr-db 10`, or `--snr-db 15` in separate runs.
If the selected generated noise WAV is absent, this plot script creates that
noise realization itself using the same noise-generation code.


2. HOW THE MACHINE-LEARNING SELECTOR WORKS
------------------------------------------

The training/inference program is:

    train_filter_selector.py

The ML library is scikit-learn. The model is a RandomForestClassifier, saved and
loaded with joblib. Train it after generating the noise files:

    python train_filter_selector.py train

Training proceeds as follows:

  1. Read the clean WAV files from data/ and noise WAVs from ml_noise_samples/.
  2. Make 3-second clean/noise excerpts and mix them at each of the 5 SNRs.
  3. Run 8 candidate DSP pipelines on each noisy mixture. Candidates include
     no filtering, three voice-band filters, a 60 Hz notch, and combinations
     that apply the notch followed by a voice-band filter.
  4. Compare every candidate output y_j[n] with the matching original clean
     speech s[n]. The comparison score is reconstruction SNR:

         Score_j = 10*log10(sum(s[n]^2) / sum((s[n]-y_j[n])^2))

     The denominator is the squared reconstruction error. It counts both
     leftover noise and speech distortion, so a candidate is rewarded when its
     output is close to the clean target overall. The pipeline with the largest
     Score_j is the winner for that particular training mixture. Its name is
     the target label for that example. The clean target is available in this
     simulated training setup because the noisy mixture was made from a known
     clean file.
  5. Extract features from the noisy mixture alone: level, crest factor,
     zero-crossing rate, spectral centroid, level variation, and spectral-band
     energy ratios.
  6. Train the random forest to map those noisy-audio features to the winning
     pipeline label. In effect, it learns patterns such as which spectral-band
     energy profile, level, and time variation tended to accompany each winning
     pipeline in the generated examples.
  7. Reserve groups for an internal accuracy estimate. This measures how often
     the model predicts the pipeline label selected by the scoring rule. It is
     not a direct measure of denoising quality, and it is not a substitute for
     evaluation on new speakers and independent real noise recordings.

The clean reference is used only to score the candidates and create the training
label. At runtime, the clean speech and candidate scores are unavailable. The
model extracts the same features from a noisy block and predicts the label it
learned: the pipeline expected to score best for audio with those features. The
DSP code then applies that pipeline. The model selects among existing filter
pipelines; it does not directly reconstruct clean speech. It makes the DSP
processing adaptive by choosing a pipeline for each 3-second block.

For example, suppose the known training clean excerpt is s[n], the noisy input
is x[n], and three pipelines produce y_1[n], y_2[n], and y_3[n]. The training
code computes Score_1, Score_2, and Score_3 against the same s[n]. If
Score_2 > Score_1 and Score_2 > Score_3, pipeline 2 is the winning label. The
random forest sees features of x[n] paired with that label. At use time, it sees
features of a new noisy x[n] and predicts a pipeline without seeing s[n].

Training artifacts are written to ml_selector/:

    filter_selector.joblib   trained model and metadata
    training_summary.json    configuration and internal split accuracy
    training_examples.txt    mixture descriptions and best-pipeline labels


3. RUNNING DENOISING AND VISUALIZING BEFORE/AFTER
------------------------------------------------

To process an existing noisy WAV file and save the denoised WAV:

    python train_filter_selector.py denoise path/to/noisy.wav path/to/filtered.wav

To create a generated noisy mixture, run the trained selector, and save
pre-denoising and post-denoising time-domain and DFT plots, run:

    python plot_denoising_comparison.py --noise traffic --snr-db 5

This uses the default clean speech file data/5703-47212-0000.wav. The image is
saved to:

    outputs/figures/denoising_comparison_traffic_5dB.png

Select a different generated noise category or SNR with the same options, or
select another clean recording with `--clean path/to/clean.wav`. The plot shows
the noisy input before denoising and the selected-filter output after denoising,
each with its own time-domain and DFT panel. The title reports which pipeline
was selected for each block and the measured input SNR.

The current filter selector is an educational baseline. Its label optimizes
reconstruction SNR, which can penalize speech changes as well as residual noise.
Only two clean speech files and synthetic noise approximations are currently
available. Add more speakers and independent noise clips, preserve separate
held-out sources for evaluation, and include listening/intelligibility checks
before describing its performance as real-world denoising.
