<div align="center">
  <h1>noise-reduction-using-fir-iir-filter</h1>
  <p><strong>Comparative Analysis of FIR and IIR Digital Filters for Indonesian Speech Audio Denoising</strong></p>

  <p align="center">
    <img src="https://img.shields.io/badge/Course-Digital_Signal_Processing-blue?style=flat-square" alt="Course">
    <img src="https://img.shields.io/badge/Language-Python_3-3776AB?style=flat-square&logo=python&logoColor=white" alt="Language">
    <img src="https://img.shields.io/badge/Dataset-50_Indonesian_Clips-0D9488?style=flat-square" alt="Dataset">
    <img src="https://img.shields.io/badge/Dashboard-Streamlit-FE4B4B?style=flat-square&logo=streamlit&logoColor=white" alt="Dashboard">
  </p>

  <p align="center">
    A reproducible Digital Signal Processing (DSP) study comparing a 101-tap Hamming-windowed FIR low-pass filter and a 4th-order Butterworth IIR low-pass filter (SOS) for denoising Indonesian speech audio corrupted with Additive White Gaussian Noise (AWGN), complete with end-to-end Jupyter notebooks and an interactive Streamlit dashboard.
  </p>
</div>

## Overview

Real-world speech recordings are frequently degraded by broadband background noise that lowers intelligibility and downstream speech-processing accuracy. This project evaluates the practical trade-off between Finite Impulse Response (FIR) and Infinite Impulse Response (IIR) digital low-pass filters on real Indonesian speech recordings rather than purely synthetic sine waves.

The experiment combines 50 clean Indonesian speech recordings from two sources (20 clips from Mozilla Common Voice and 30 primary recordings collected by the team), injects controlled AWGN at 0 dB, 5 dB, and 10 dB (150 noisy clips total), applies both filters independently (300 total evaluations), and compares denoising accuracy, phase behavior, alignment sensitivity, and execution speed.

## Tech Stack

![Python](https://img.shields.io/badge/python-3670A0?style=for-the-badge&logo=python&logoColor=ffdd54)
![Streamlit](https://img.shields.io/badge/Streamlit-%23FE4B4B.svg?style=for-the-badge&logo=streamlit&logoColor=white)
![NumPy](https://img.shields.io/badge/numpy-%23013243.svg?style=for-the-badge&logo=numpy&logoColor=white)
![Pandas](https://img.shields.io/badge/pandas-%23150458.svg?style=for-the-badge&logo=pandas&logoColor=white)
![SciPy](https://img.shields.io/badge/SciPy-%230C55A5.svg?style=for-the-badge&logo=scipy&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Matplotlib-%23ffffff.svg?style=for-the-badge&logo=Matplotlib&logoColor=black)
![Plotly](https://img.shields.io/badge/Plotly-%233F4F75.svg?style=for-the-badge&logo=plotly&logoColor=white)
![Git](https://img.shields.io/badge/git-%23F05033.svg?style=for-the-badge&logo=git&logoColor=white)

Additional Python audio libraries used in the notebooks and dashboard: `librosa` and `soundfile`.

## Experimental Pipeline

The workflow is split into two self-contained Jupyter notebooks and one interactive web application:

1. **Dataset Selection and Quality Screening ([Notebook_01_Audio_Selection_and_Evaluation.ipynb](notebooks/Notebook_01_Audio_Selection_and_Evaluation.ipynb)):** Filters the Indonesian Mozilla Common Voice metadata (`validated.tsv`, 30,901 rows) by community votes (`up_votes >= 2` and `up_votes > down_votes`), non-empty transcript, duration (5 to 15 seconds), and file availability (7,652 candidates across 332 unique speakers). Deduplicates by `client_id` and samples 20 clips (`random_state=7`) into `data/selected/` (`cv_001.mp3` to `cv_020.mp3`). Performs technical audio screening (sample rate, channels, duration, clipping) and samples 10 shared Indonesian sentences (`random_state=17`) from `validated_sentences.tsv` (`clips_count >= 3`) for the 30 primary group recordings.
2. **Preprocessing and White Noise Injection ([Notebook_02_Audio_Preprocessing_Filtering_Evaluation.ipynb](notebooks/Notebook_02_Audio_Preprocessing_Filtering_Evaluation.ipynb)):** Loads all 50 clean recordings (20 `.mp3` Common Voice + 30 `.m4a` primary recordings), converts them to mono, resamples to 16,000 Hz (Nyquist frequency 8,000 Hz), and exports 16-bit PCM `.wav` files into `data/processed/clean_speech/`. Generates reproducible AWGN at 0 dB, 5 dB, and 10 dB to produce 150 noisy 32-bit float `.wav` files in `data/processed/noisy_speech/white_noise/`.
3. **FIR and IIR Filter Design and Benchmarking ([Notebook_02_Audio_Preprocessing_Filtering_Evaluation.ipynb](notebooks/Notebook_02_Audio_Preprocessing_Filtering_Evaluation.ipynb)):** Designs a 101-tap Hamming-windowed FIR low-pass filter (`scipy.signal.firwin`, applied with `lfilter`, constant linear-phase group delay of 50 samples / 3.125 ms) and a 4th-order Butterworth IIR low-pass filter in Second-Order Sections form (`scipy.signal.butter(..., output="sos")`, applied with `sosfilt`, nonlinear passband group delay of 1.657 to 3.813 samples), both with cutoff frequency 3,400 Hz at 16,000 Hz sampling rate. Benchmarks execution speed using the median of 5 runs (`time.perf_counter()`) per file.
4. **Signal Alignment, Evaluation, and Visualization ([Notebook_02_Audio_Preprocessing_Filtering_Evaluation.ipynb](notebooks/Notebook_02_Audio_Preprocessing_Filtering_Evaluation.ipynb)):** Computes a shared `Input SNR` baseline before filtering, aligns FIR outputs by exact 50-sample group delay and IIR outputs by causal bulk-delay cross-correlation (2 samples across all 150 files), and runs a 0-lag sensitivity check for causal IIR. Exports all metrics to `results/metrics/` and generates magnitude response, phase response, group delay, grouped bar charts, SNR/runtime trend lines, stacked 0 dB waveforms, FFT spectra, and STFT spectrograms.
5. **Interactive Exploration and Live Testing ([dashboard/app.py](dashboard/app.py)):** Serves a four-page Streamlit interface (*Overview*, *Performance Evaluation*, *Audio Comparison*, and *Audio Testing*) for inspecting metrics, listening side by side to Clean, Noisy, FIR, and IIR audio, and testing custom uploaded `.wav` files with adjustable cutoff frequencies (1,000 to 7,000 Hz).

## Evaluation Metrics

For a clean reference signal $x[n]$, noisy input $y[n]$, and delay-aligned filtered output $\hat{x}[n]$ over $N$ evaluated samples (with $\epsilon = 10^{-12}$):

$$
\text{SNR Input} = 10 \log_{10} \left( \frac{\sum_{n=0}^{L-1} x[n]^2 + \epsilon}{\sum_{n=0}^{L-1} (y[n] - x[n])^2 + \epsilon} \right), \qquad \text{SNR Output} = 10 \log_{10} \left( \frac{\sum_{n=0}^{N-1} x[n]^2 + \epsilon}{\sum_{n=0}^{N-1} (\hat{x}[n] - x[n])^2 + \epsilon} \right)
$$

$$
\Delta \text{SNR} = \text{SNR Output} - \text{SNR Input}, \qquad \text{MSE} = \frac{1}{N} \sum_{n=0}^{N-1} \left(\hat{x}[n] - x[n]\right)^2, \qquad \text{RMSE} = \sqrt{\text{MSE}}
$$

## Key Results

Mean performance across all **50 Indonesian speech clips** (150 noisy files, 300 total evaluations, sourced from [fir_iir_evaluation.csv](results/metrics/fir_iir_evaluation.csv) and [fir_iir_comparison_summary.csv](results/metrics/fir_iir_comparison_summary.csv)):

| Target SNR | Filter | Mean Input SNR (dB) | Mean Output SNR (dB) | SNR Improvement (dB) | Mean MSE | Mean RMSE | Median Time (s) |
|---:|---|---:|---:|---:|---:|---:|---:|
| 0 dB | FIR (Hamming, 101 taps) | 0.0000 | 3.7128 | +3.7128 | 0.002418 | 0.041214 | 0.001780 |
| 0 dB | IIR (Butterworth, Order 4) | 0.0000 | 3.5886 | +3.5886 | 0.002490 | 0.041825 | 0.000498 |
| 5 dB | FIR (Hamming, 101 taps) | 5.0000 | 8.5227 | +3.5227 | 0.000793 | 0.023627 | 0.001644 |
| 5 dB | IIR (Butterworth, Order 4) | 5.0000 | 8.3555 | +3.3555 | 0.000827 | 0.024128 | 0.000553 |
| 10 dB | FIR (Hamming, 101 taps) | 10.0000 | 12.9947 | +2.9947 | 0.000279 | 0.014042 | 0.001579 |
| 10 dB | IIR (Butterworth, Order 4) | 10.0000 | 12.7080 | +2.7080 | 0.000301 | 0.014586 | 0.000478 |
| **Overall** | **FIR (Hamming, 101 taps)** | **5.0000** | **8.4100** | **+3.4100** | **0.001164** | **0.026294** | **0.001668** |
| **Overall** | **IIR (Butterworth, Order 4)** | **5.0000** | **8.2174** | **+3.2174** | **0.001206** | **0.026846** | **0.000510** |

Summary of findings:

- **Signal fidelity:** FIR consistently achieves **+0.12 to +0.29 dB** higher Output SNR and lower MSE/RMSE across all noise levels and both datasets, supported by its exact linear phase and steeper stopband roll-off.
- **Computational efficiency:** IIR (SOS) runs **3.27 times faster** overall (`0.000510 s` vs `0.001668 s` per clip) with a much smaller causal bulk delay (2 samples vs 50 samples).
- **Alignment sensitivity:** Without compensating IIR's 2-sample causal delay, 10 dB SNR Improvement drops artificially to `-3.1538 dB` on Common Voice and `-2.1876 dB` on Group Recordings (documented in [iir_alignment_sensitivity.csv](results/metrics/iir_alignment_sensitivity.csv)).

## Repository Structure

- [notebooks/Notebook_01_Audio_Selection_and_Evaluation.ipynb](notebooks/Notebook_01_Audio_Selection_and_Evaluation.ipynb): Mozilla Common Voice selection, technical quality checks, and sentence sampling for primary recordings.
- [notebooks/Notebook_02_Audio_Preprocessing_Filtering_Evaluation.ipynb](notebooks/Notebook_02_Audio_Preprocessing_Filtering_Evaluation.ipynb): Audio standardization, AWGN injection, FIR/IIR filter design, filtering, alignment, evaluation, and visualizations.
- [dashboard/app.py](dashboard/app.py): Interactive Streamlit web application (*AudioLab*) for exploring results and testing live `.wav` uploads.
- `data/raw/`: Raw Mozilla Common Voice metadata and clips, `selected_sentences.csv`, and `group_recordings/` (30 primary `.m4a` recordings).
- `data/selected/`: 20 selected Common Voice clips (`cv_001.mp3` to `cv_020.mp3`) and `selected_metadata.csv`.
- `data/processed/`: Standardized 16 kHz mono clean `.wav` files (50), noisy AWGN `.wav` files (150), FIR outputs (150), and IIR outputs (150).
- `results/metrics/`: All exported CSV tables from Notebook 01 and Notebook 02 (`dataset_selection_summary.csv`, `audio_quality_report.csv`, `clean_speech_manifest.csv`, `noise_generation_report.csv`, `fir_filter_report.csv`, `iir_filter_report.csv`, `fir_iir_evaluation.csv`, `fir_iir_comparison_summary.csv`, `iir_alignment_sensitivity.csv`, and `experiment_pipeline_summary.csv`).

## Getting Started

### Prerequisites

- Python 3.10 or newer
- `ffmpeg` available on PATH (required by `librosa` fallback when decoding `.m4a` primary group recordings)

Install the required Python packages:

```bash
pip install numpy pandas scipy librosa soundfile matplotlib plotly streamlit jupyter
```

### Running the Notebooks

Run the notebooks in order from the `notebooks/` directory (both notebooks automatically detect the project root):

1. Open and run `notebooks/Notebook_01_Audio_Selection_and_Evaluation.ipynb` to reproduce the 20-clip Common Voice selection, technical quality reports, and 10 shared sentences.
2. Open and run `notebooks/Notebook_02_Audio_Preprocessing_Filtering_Evaluation.ipynb` to run preprocessing, noise generation, FIR/IIR filtering, evaluation, and all plots.

### Launching the Streamlit Dashboard

From the repository root, run:

```bash
streamlit run dashboard/app.py
```

## Team

Bachelor of Data Science, Faculty of Mathematics and Natural Sciences, Universitas Negeri Surabaya (2026):

- **Rava Dwi Andika** (25031554039)
- **Rizka Ulin Nuha** (25031554145)
- **Welfee Putri Sukardi** (25031554205)

**Lecturer:** Moh. Khoridatul Huda, S.Pd., M.Si., Ph.D.
