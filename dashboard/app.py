from pathlib import Path
import io
from math import gcd
import re
import shutil
import subprocess
import tempfile
import time

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy import signal
import soundfile as sf
import streamlit as st

# ==========================================
# 1. CONFIGURATION & STYLING
# ==========================================

st.set_page_config(
    page_title="AudioLab · FIR vs IIR Audio Denoising",
    page_icon="◉",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:ital,opsz,wght@0,9..40,400;0,9..40,500;0,9..40,600;0,9..40,700;0,9..40,800&display=swap');

:root {
    --bg: #070D19;
    --bg-glow: radial-gradient(circle at 15% 0%, rgba(72, 214, 207, 0.09), transparent 42%),
               radial-gradient(circle at 85% 10%, rgba(139, 156, 255, 0.09), transparent 38%);
    --sidebar: #0B1324;
    --panel: #101B2E;
    --panel-elevated: #142238;
    --panel-hover: #192A44;
    --border: rgba(148, 163, 184, 0.16);
    --border-strong: rgba(72, 214, 207, 0.35);
    --text: #F1F5F9;
    --muted: #94A3B8;
    --cyan: #48D6CF;
    --purple: #8B9CFF;
    --amber: #F59E0B;
    --pink: #F472B6;
}

.stApp {
    background-color: var(--bg);
    background-image: var(--bg-glow);
    color: var(--text);
    font-family: 'DM Sans', sans-serif;
}

/* Main layout */
.block-container {
    max-width: 1460px;
    padding: 2rem 2.8rem 3.2rem;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0C1527 0%, #09101E 100%);
    border-right: 1px solid var(--border);
}

[data-testid="stSidebar"] .block-container {
    padding: 1.8rem 1.2rem;
}

[data-testid="stSidebar"] [data-testid="stRadio"] > div {
    gap: 6px;
}

[data-testid="stSidebar"] [data-testid="stRadio"] label {
    background: rgba(20, 34, 56, 0.55);
    border: 1px solid var(--border);
    border-radius: 11px;
    padding: 10px 14px;
    margin-bottom: 2px;
    transition: all 0.2s ease;
}

[data-testid="stSidebar"] [data-testid="stRadio"] label:hover {
    background: var(--panel-hover);
    border-color: rgba(72, 214, 207, 0.4);
    transform: translateX(2px);
}

/* Typography */
h1, h2, h3, h4, p, div, span, label {
    font-family: 'DM Sans', sans-serif;
}

h1 {
    font-size: 1.95rem !important;
    font-weight: 800 !important;
    letter-spacing: -0.03em;
    color: var(--text);
}

h2 {
    font-size: 1.38rem !important;
    font-weight: 700 !important;
    letter-spacing: -0.02em;
    color: var(--text);
}

h3 {
    font-size: 1.06rem !important;
    font-weight: 700 !important;
    color: var(--text);
}

p {
    color: #B4C3D4;
}

/* Metric cards */
[data-testid="stMetric"] {
    background: linear-gradient(155deg, rgba(22, 37, 61, 0.92), rgba(14, 24, 41, 0.96));
    border: 1px solid var(--border);
    border-top: 2px solid rgba(72, 214, 207, 0.45);
    border-radius: 16px;
    padding: 18px 20px;
    box-shadow: 0 10px 26px rgba(2, 6, 23, 0.28);
    transition: transform 0.2s ease, border-color 0.2s ease, box-shadow 0.2s ease;
}

[data-testid="stMetric"]:hover {
    transform: translateY(-2px);
    border-color: rgba(72, 214, 207, 0.45);
    box-shadow: 0 14px 30px rgba(2, 6, 23, 0.4);
}

[data-testid="stMetricLabel"] {
    color: var(--muted) !important;
    font-size: 0.80rem;
    font-weight: 600;
    letter-spacing: 0.03em;
    text-transform: uppercase;
}

[data-testid="stMetricValue"] {
    color: var(--text) !important;
    font-size: 1.75rem;
    font-weight: 800;
    letter-spacing: -0.02em;
}

[data-testid="stMetricDelta"] {
    font-size: 0.78rem;
    font-weight: 600;
}

/* Charts */
[data-testid="stPlotlyChart"] {
    background: rgba(16, 27, 46, 0.85);
    border: 1px solid var(--border);
    border-radius: 16px;
    padding: 10px 12px;
    box-shadow: 0 10px 24px rgba(2, 6, 23, 0.22);
}

/* Tables */
[data-testid="stDataFrame"] {
    border: 1px solid var(--border);
    border-radius: 14px;
    overflow: hidden;
}

/* Tabs */
.stTabs [data-baseweb="tab-list"] {
    gap: 8px;
    background: rgba(16, 27, 46, 0.75);
    padding: 6px;
    border-radius: 12px;
    border: 1px solid var(--border);
}

.stTabs [data-baseweb="tab"] {
    border-radius: 9px;
    padding: 8px 18px;
    font-weight: 600;
    color: var(--muted);
}

.stTabs [aria-selected="true"] {
    background: linear-gradient(135deg, rgba(72, 214, 207, 0.2), rgba(139, 156, 255, 0.2)) !important;
    color: var(--text) !important;
    border: 1px solid rgba(72, 214, 207, 0.35);
}

/* Selectbox */
div[data-baseweb="select"] > div {
    background: var(--panel);
    border-color: var(--border);
    border-radius: 11px;
}

/* Buttons */
.stButton button,
.stDownloadButton button {
    background: linear-gradient(135deg, #48D6CF, #38BDF8);
    color: #06131E;
    border: none;
    border-radius: 11px;
    font-weight: 700;
    padding: 0.55rem 1.2rem;
    box-shadow: 0 6px 18px rgba(72, 214, 207, 0.22);
    transition: all 0.2s ease;
}

.stButton button:hover,
.stDownloadButton button:hover {
    background: linear-gradient(135deg, #6EE7E0, #60CEFB);
    color: #06131E;
    transform: translateY(-1px);
    box-shadow: 0 10px 24px rgba(72, 214, 207, 0.32);
}

/* Radio buttons (main area) */
div[role="radiogroup"] {
    gap: 8px;
}

div[role="radiogroup"] label {
    background: var(--panel);
    border: 1px solid var(--border);
    padding: 9px 13px;
    border-radius: 10px;
}

/* Expander */
[data-testid="stExpander"] {
    background: rgba(16, 27, 46, 0.72);
    border: 1px solid var(--border);
    border-radius: 14px;
}

/* Dividers */
hr {
    border-color: var(--border);
    margin: 1.6rem 0;
}

/* Captions */
[data-testid="stCaptionContainer"] {
    color: var(--muted);
}

/* Alerts */
[data-testid="stAlert"] {
    border-radius: 13px;
    border: 1px solid var(--border);
}

/* File uploader */
[data-testid="stFileUploader"] {
    background: rgba(16, 27, 46, 0.85);
    border: 1px dashed rgba(72, 214, 207, 0.42);
    border-radius: 15px;
    padding: 14px;
}

/* Custom UI components */
.hero-banner {
    background: linear-gradient(120deg, rgba(20, 42, 66, 0.92), rgba(15, 29, 52, 0.96) 55%, rgba(26, 36, 68, 0.92));
    border: 1px solid rgba(72, 214, 207, 0.24);
    border-radius: 20px;
    padding: 26px 30px;
    margin-bottom: 24px;
    box-shadow: 0 16px 38px rgba(2, 6, 23, 0.38);
}

.hero-eyebrow {
    color: #48D6CF;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 2.2px;
    text-transform: uppercase;
    margin-bottom: 8px;
}

.hero-title {
    color: #F8FAFC;
    font-size: 28px;
    font-weight: 800;
    letter-spacing: -0.03em;
    margin-bottom: 6px;
}

.hero-sub {
    color: #A8B9CC;
    font-size: 14.5px;
    margin-bottom: 16px;
}

.pill-row {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
}

.pill {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 5px 12px;
    border-radius: 999px;
    font-size: 12px;
    font-weight: 600;
    background: rgba(15, 23, 42, 0.65);
    border: 1px solid rgba(148, 163, 184, 0.22);
    color: #DCE6F2;
}

.pill-cyan {
    border-color: rgba(72, 214, 207, 0.42);
    color: #7CF0EA;
}

.pill-purple {
    border-color: rgba(139, 156, 255, 0.42);
    color: #B4BFFF;
}

.spec-card {
    background: linear-gradient(160deg, rgba(19, 32, 54, 0.92), rgba(13, 23, 39, 0.95));
    border: 1px solid var(--border);
    border-radius: 16px;
    padding: 20px 22px;
    height: 100%;
}

.spec-card-title {
    font-size: 15px;
    font-weight: 700;
    margin-bottom: 12px;
    display: flex;
    align-items: center;
    justify-content: space-between;
}

.spec-row {
    display: flex;
    justify-content: space-between;
    padding: 7px 0;
    border-bottom: 1px solid rgba(148, 163, 184, 0.09);
    font-size: 13.5px;
}

.spec-row:last-child {
    border-bottom: none;
}

.spec-key {
    color: #94A3B8;
}

.spec-val {
    color: #F1F5F9;
    font-weight: 600;
}

.insight-card {
    background: linear-gradient(155deg, rgba(19, 32, 54, 0.92), rgba(14, 24, 41, 0.95));
    border: 1px solid var(--border);
    border-left: 3px solid #48D6CF;
    border-radius: 13px;
    padding: 14px 18px;
    margin-bottom: 10px;
}

.insight-card-purple {
    border-left-color: #8B9CFF;
}

.sidebar-badge-box {
    background: rgba(16, 27, 46, 0.85);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 12px 14px;
    margin-top: 8px;
}

.sidebar-badge-row {
    display: flex;
    justify-content: space-between;
    align-items: center;
    font-size: 12.5px;
    padding: 4px 0;
    color: #CBD5E1;
}

/* Hide default Streamlit chrome */
#MainMenu, footer {
    visibility: hidden;
}
</style>
""", unsafe_allow_html=True)

# ==========================================
# 2. PATHS & CONSTANTS
# ==========================================

PROJECT_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_DIR / "data" / "processed"
CLEAN_DIR = DATA_DIR / "clean_speech"
NOISY_DIR = DATA_DIR / "noisy_speech" / "white_noise"
FIR_DIR = DATA_DIR / "filtered_speech" / "fir"
IIR_DIR = DATA_DIR / "filtered_speech" / "iir"

METRICS_DIR = PROJECT_DIR / "results" / "metrics"

EVALUATION_FILE = METRICS_DIR / "fir_iir_evaluation.csv"
FIR_REPORT_FILE = METRICS_DIR / "fir_filter_report.csv"
IIR_REPORT_FILE = METRICS_DIR / "iir_filter_report.csv"
SENSITIVITY_FILE = METRICS_DIR / "iir_alignment_sensitivity.csv"
MANIFEST_FILE = METRICS_DIR / "clean_speech_manifest.csv"

TARGET_SR = 16000
TIMING_REPEATS = 5
FILTER_COLORS = {"FIR": "#48D6CF", "IIR": "#8B9CFF"}
DATASET_COLORS = {
    "Mozilla Common Voice": "#48D6CF",
    "Group Recording": "#8B9CFF",
}
DATASET_LABELS = {
    "common_voice": "Mozilla Common Voice",
    "group_recording": "Group Recording",
}
DATASET_ORDER = ["common_voice", "group_recording"]


def format_dataset_label(code: str) -> str:
    return DATASET_LABELS.get(str(code), str(code).replace("_", " ").title())


def ensure_dataset_column(dataframe: pd.DataFrame, filename_col: str = "filename") -> pd.DataFrame:
    df_copy = dataframe.copy()
    if "dataset" not in df_copy.columns and filename_col in df_copy.columns:
        df_copy["dataset"] = df_copy[filename_col].astype(str).apply(
            lambda name: "group_recording" if name.startswith(("group_", "fir_group_", "iir_group_")) else "common_voice"
        )
    if "dataset" in df_copy.columns:
        df_copy["dataset_label"] = df_copy["dataset"].map(format_dataset_label)
    return df_copy


# ==========================================
# 3. LOAD DATA
# ==========================================

@st.cache_data
def load_data(_eval_mtime, _fir_mtime, _iir_mtime, _sens_mtime, _manifest_mtime):
    evaluation = ensure_dataset_column(pd.read_csv(EVALUATION_FILE), "filename")
    fir_report = ensure_dataset_column(pd.read_csv(FIR_REPORT_FILE), "input_filename")
    iir_report = ensure_dataset_column(pd.read_csv(IIR_REPORT_FILE), "input_filename")
    sensitivity = (
        ensure_dataset_column(pd.read_csv(SENSITIVITY_FILE), "filename")
        if SENSITIVITY_FILE.exists() and _sens_mtime > 0
        else pd.DataFrame()
    )
    manifest = (
        ensure_dataset_column(pd.read_csv(MANIFEST_FILE), "output_filename")
        if MANIFEST_FILE.exists() and _manifest_mtime > 0
        else pd.DataFrame()
    )
    return evaluation, fir_report, iir_report, sensitivity, manifest


# ==========================================
# 4. INSIGHT & VISUALIZATION HELPERS
# ==========================================

def generate_performance_insights(df: pd.DataFrame):
    metric_specs = [
        ("output_snr_db", "Output SNR", True, "{:.4f} dB", "lebih tinggi"),
        ("snr_improvement_db", "SNR Improvement", True, "{:.4f} dB", "lebih besar"),
        ("rmse", "RMSE", False, "{:.6f}", "lebih rendah"),
        ("processing_time_seconds", "Processing Time", False, "{:.6f} detik", "lebih singkat"),
    ]
    available_cols = [col for col, *_ in metric_specs if col in df.columns]
    performance = df.groupby("filter")[available_cols].mean()

    if not {"FIR", "IIR"}.issubset(performance.index):
        return performance, []

    fir = performance.loc["FIR"]
    iir = performance.loc["IIR"]
    insights = []

    for col, title, higher_is_better, fmt, verb in metric_specs:
        if col not in available_cols:
            continue
        fir_val = float(fir[col])
        iir_val = float(iir[col])
        fir_wins = fir_val > iir_val if higher_is_better else fir_val < iir_val
        winner = "FIR" if fir_wins else "IIR"
        difference = abs(fir_val - iir_val)
        insights.append({
            "title": title,
            "winner": winner,
            "description": (
                f"{winner} menghasilkan rata-rata {title} "
                f"{fmt.format(difference)} {verb}."
            ),
        })

    return performance, insights


def generate_snr_insights(df: pd.DataFrame):
    cols = [
        col for col in [
            "output_snr_db",
            "snr_improvement_db",
            "mse",
            "rmse",
            "processing_time_seconds",
        ]
        if col in df.columns
    ]
    snr_summary = (
        df.groupby(["target_snr_db", "filter"])[cols]
        .mean()
        .reset_index()
    )

    insights = []
    for snr in sorted(snr_summary["target_snr_db"].unique()):
        snr_data = snr_summary[snr_summary["target_snr_db"] == snr]
        if not {"FIR", "IIR"}.issubset(set(snr_data["filter"])):
            continue

        fir = snr_data[snr_data["filter"] == "FIR"].iloc[0]
        iir = snr_data[snr_data["filter"] == "IIR"].iloc[0]

        if fir["output_snr_db"] > iir["output_snr_db"]:
            snr_winner = "FIR"
            snr_difference = fir["output_snr_db"] - iir["output_snr_db"]
        elif iir["output_snr_db"] > fir["output_snr_db"]:
            snr_winner = "IIR"
            snr_difference = iir["output_snr_db"] - fir["output_snr_db"]
        else:
            snr_winner = "Equal"
            snr_difference = 0.0

        speed_winner = (
            "FIR"
            if fir["processing_time_seconds"] < iir["processing_time_seconds"]
            else ("IIR" if iir["processing_time_seconds"] < fir["processing_time_seconds"] else "Equal")
        )

        insights.append({
            "snr": snr,
            "output_winner": snr_winner,
            "output_difference": snr_difference,
            "speed_winner": speed_winner,
            "fir_output_snr": fir["output_snr_db"],
            "iir_output_snr": iir["output_snr_db"],
            "fir_rmse": fir["rmse"],
            "iir_rmse": iir["rmse"],
        })

    return snr_summary, insights


def style_plotly_fig(fig, title=None, height=380, **kwargs):
    """Menerapkan tema dark navy yang konsisten pada grafik Plotly."""
    layout_kwargs = dict(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="DM Sans, sans-serif", color="#E2E8F0", size=12.5),
        height=height,
        margin=dict(l=48, r=24, t=54 if title else 28, b=48),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
            bgcolor="rgba(0,0,0,0)",
        ),
    )
    if title is not None:
        layout_kwargs["title"] = dict(text=title, font=dict(size=15, color="#F8FAFC"))
    layout_kwargs.update(kwargs)
    fig.update_layout(**layout_kwargs)
    fig.update_xaxes(gridcolor="rgba(148, 163, 184, 0.10)", zerolinecolor="rgba(148, 163, 184, 0.18)")
    fig.update_yaxes(gridcolor="rgba(148, 163, 184, 0.10)", zerolinecolor="rgba(148, 163, 184, 0.18)")
    return fig


def preprocess_uploaded_audio(uploaded_file):
    """
    Membaca audio berbagai format (WAV, MP3, M4A, FLAC, OGG, AAC, dll.),
    otomatis mengonversi via ffmpeg jika diperlukan, mengubah ke mono,
    dan melakukan resampling ke 16 kHz.
    """
    raw_bytes = uploaded_file.getvalue()
    original_ext = Path(uploaded_file.name).suffix.lower() or ".audio"

    try:
        audio, original_sr = sf.read(io.BytesIO(raw_bytes), dtype="float64")
    except Exception:
        ffmpeg_bin = shutil.which("ffmpeg")
        if ffmpeg_bin is None:
            raise RuntimeError(
                f"Format {original_ext.upper()} membutuhkan ffmpeg untuk konversi otomatis, "
                "tetapi ffmpeg tidak ditemukan di PATH."
            )

        with tempfile.NamedTemporaryFile(suffix=original_ext, delete=False) as tmp_in:
            tmp_in.write(raw_bytes)
            tmp_in_path = Path(tmp_in.name)

        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp_out:
            tmp_out_path = Path(tmp_out.name)

        try:
            proc = subprocess.run(
                [ffmpeg_bin, "-y", "-i", str(tmp_in_path), "-vn", "-c:a", "pcm_f32le", str(tmp_out_path)],
                capture_output=True,
                text=True,
            )
            if proc.returncode != 0:
                raise RuntimeError(
                    f"Gagal mengonversi {uploaded_file.name} dengan ffmpeg: {proc.stderr.strip()}"
                )
            audio, original_sr = sf.read(tmp_out_path, dtype="float64")
        finally:
            if tmp_in_path.exists():
                tmp_in_path.unlink()
            if tmp_out_path.exists():
                tmp_out_path.unlink()

    if audio.ndim == 2:
        original_channels = int(audio.shape[1])
        audio = np.mean(audio, axis=1)
    else:
        original_channels = 1

    audio = np.asarray(audio, dtype=np.float64)

    if len(audio) == 0:
        raise ValueError("File audio kosong.")
    if not np.all(np.isfinite(audio)):
        raise ValueError("Audio mengandung nilai NaN atau infinite.")

    if original_sr != TARGET_SR:
        common_divisor = gcd(int(original_sr), TARGET_SR)
        audio = signal.resample_poly(
            audio,
            TARGET_SR // common_divisor,
            int(original_sr) // common_divisor,
        )

    info = {
        "original_format": original_ext.lstrip(".").upper() or "AUDIO",
        "original_sr": int(original_sr),
        "original_channels": original_channels,
        "converted_to_wav": original_ext != ".wav" or int(original_sr) != TARGET_SR or original_channels != 1,
    }
    return audio, info


def benchmark_filter(filter_fn, audio, repeats=TIMING_REPEATS):
    """Menjalankan filter beberapa kali dan mengambil median waktu proses."""
    durations = []
    filtered_audio = None
    for _ in range(repeats):
        start = time.perf_counter()
        filtered_audio = filter_fn(audio)
        durations.append(time.perf_counter() - start)
    return filtered_audio, float(np.median(durations))


def apply_fir_filter(audio, cutoff=3400):
    """FIR low-pass filter menggunakan Hamming window (101 taps)."""
    coefficients = signal.firwin(
        numtaps=101,
        cutoff=cutoff,
        fs=TARGET_SR,
        window="hamming",
    )
    return benchmark_filter(lambda x: signal.lfilter(coefficients, [1.0], x), audio)


def apply_iir_filter(audio, cutoff=3400):
    """IIR Butterworth low-pass filter (orde 4, SOS)."""
    sos = signal.butter(
        4,
        cutoff,
        btype="lowpass",
        fs=TARGET_SR,
        output="sos",
    )
    return benchmark_filter(lambda x: signal.sosfilt(sos, x), audio)


def audio_to_wav_bytes(audio):
    """Mengubah array audio menjadi file WAV PCM 16-bit dalam memory."""
    buffer = io.BytesIO()
    clipped = np.clip(np.asarray(audio, dtype=np.float64), -1.0, 1.0)
    sf.write(buffer, clipped, TARGET_SR, format="WAV", subtype="PCM_16")
    buffer.seek(0)
    return buffer.getvalue()


def calculate_frequency_spectrum(audio, sr=16000):
    """Menghitung single-sided amplitude spectrum menggunakan FFT."""
    audio = np.asarray(audio, dtype=np.float64)
    n = len(audio)
    if n == 0:
        return np.array([]), np.array([])

    window = np.hanning(n)
    windowed_audio = audio * window
    spectrum = np.abs(np.fft.rfft(windowed_audio))
    frequencies = np.fft.rfftfreq(n, d=1 / sr)
    norm = max(float(np.sum(window) / 2), 1e-12)
    spectrum_db = 20 * np.log10(spectrum / norm + 1e-10)
    return frequencies, spectrum_db


def calculate_spectrogram(audio, sr=16000):
    """Menghitung spectrogram menggunakan STFT."""
    audio = np.asarray(audio, dtype=np.float64)
    nperseg = min(512, len(audio))
    noverlap = min(384, max(0, nperseg - 1))
    frequencies, times, power = signal.spectrogram(
        audio,
        fs=sr,
        window="hann",
        nperseg=nperseg,
        noverlap=noverlap,
        scaling="density",
        mode="psd",
    )
    power_db = 10 * np.log10(power + 1e-12)
    return frequencies, times, power_db


def build_waveform_figure(series_list, title, sr=TARGET_SR, max_points=4500, height=350):
    """Membuat grafik waveform multi-sinyal yang di-downsample secara merata."""
    fig = go.Figure()
    for name, audio, color, dash in series_list:
        arr = np.asarray(audio, dtype=np.float64)
        step = max(1, len(arr) // max_points)
        time_axis = np.arange(0, len(arr), step) / sr
        fig.add_trace(
            go.Scatter(
                x=time_axis,
                y=arr[::step],
                name=name,
                line=dict(color=color, width=1.15, dash=dash),
            )
        )
    return style_plotly_fig(
        fig,
        title=title,
        height=height,
        xaxis_title="Time (seconds)",
        yaxis_title="Amplitude",
    )


def build_spectrum_figure(series_list, title, sr=TARGET_SR, max_bins=2500, height=400):
    """Membuat grafik spektrum frekuensi multi-sinyal (0 - Nyquist)."""
    fig = go.Figure()
    for name, audio, color in series_list:
        freqs, spec_db = calculate_frequency_spectrum(audio, sr)
        step = max(1, len(freqs) // max_bins)
        fig.add_trace(
            go.Scatter(
                x=freqs[::step],
                y=spec_db[::step],
                name=name,
                line=dict(color=color, width=1.2),
            )
        )
    return style_plotly_fig(
        fig,
        title=title,
        height=height,
        xaxis_title="Frequency (Hz)",
        yaxis_title="Magnitude (dB)",
        xaxis=dict(range=[0, sr / 2]),
        hovermode="x unified",
    )


def build_spectrogram_figure(audio, sr=TARGET_SR, height=350):
    """Membuat heatmap spectrogram STFT."""
    freqs, times, power_db = calculate_spectrogram(audio, sr)
    fig = go.Figure(
        go.Heatmap(
            x=times,
            y=freqs,
            z=power_db,
            colorscale="Viridis",
            colorbar=dict(title="dB"),
        )
    )
    return style_plotly_fig(
        fig,
        height=height,
        xaxis_title="Time (seconds)",
        yaxis_title="Frequency (Hz)",
        yaxis=dict(range=[0, sr / 2]),
    )


def render_dataset_insight_panel(dataset_df: pd.DataFrame, dataset_title: str):
    """Menampilkan ringkasan performa FIR vs IIR untuk satu dataset tertentu."""
    performance, insights = generate_performance_insights(dataset_df)
    if not insights:
        st.warning(f"Data FIR dan IIR belum lengkap untuk {dataset_title}.")
        return

    best_snr = (
        "FIR"
        if performance.loc["FIR", "output_snr_db"] > performance.loc["IIR", "output_snr_db"]
        else "IIR"
    )
    fastest = (
        "FIR"
        if performance.loc["FIR", "processing_time_seconds"] < performance.loc["IIR", "processing_time_seconds"]
        else "IIR"
    )
    snr_gap = abs(float(performance.loc["FIR", "output_snr_db"] - performance.loc["IIR", "output_snr_db"]))
    speed_ratio = (
        float(performance.loc["FIR", "processing_time_seconds"])
        / max(float(performance.loc["IIR", "processing_time_seconds"]), 1e-12)
    )

    c1, c2, c3 = st.columns(3)
    c1.metric("Best Output SNR", best_snr, delta=f"+{snr_gap:.4f} dB avg")
    c2.metric("Fastest Filter", fastest, delta=f"{speed_ratio:.2f}x faster")
    c3.metric("Audio Clips (Noisy)", f"{dataset_df['filename'].nunique()}", delta=f"{len(dataset_df)} eval rows")

    col_a, col_b = st.columns(2)
    for idx, insight in enumerate(insights):
        card_cls = "insight-card" if insight["winner"] == "FIR" else "insight-card insight-card-purple"
        badge_color = "#48D6CF" if insight["winner"] == "FIR" else "#8B9CFF"
        target_col = col_a if idx % 2 == 0 else col_b
        with target_col:
            st.markdown(
                f"""
                <div class="{card_cls}">
                    <div style="color:{badge_color};font-size:11.5px;font-weight:700;letter-spacing:0.06em;margin-bottom:5px;">
                        {insight['title'].upper()} · {insight['winner']} LEADS
                    </div>
                    <div style="color:#E2E8F0;font-size:13.5px;line-height:1.45;">
                        {insight['description']}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    snr_summary, _ = generate_snr_insights(dataset_df)
    if not snr_summary.empty:
        st.markdown("##### Ringkasan Metrik per Target SNR")
        display_df = snr_summary.rename(columns={
            "target_snr_db": "Target SNR (dB)",
            "filter": "Filter",
            "output_snr_db": "Output SNR (dB)",
            "snr_improvement_db": "SNR Improvement (dB)",
            "mse": "MSE",
            "rmse": "RMSE",
            "processing_time_seconds": "Processing Time (s)",
        })
        st.dataframe(
            display_df.style.format({
                "Output SNR (dB)": "{:.4f}",
                "SNR Improvement (dB)": "{:+.4f}",
                "MSE": "{:.6f}",
                "RMSE": "{:.6f}",
                "Processing Time (s)": "{:.6f}",
            }),
            width="stretch",
            hide_index=True,
        )


# ==========================================
# 5. VALIDATE & LOAD EXPERIMENT DATA
# ==========================================

if not EVALUATION_FILE.exists():
    st.error(f"File tidak ditemukan: {EVALUATION_FILE}")
    st.stop()

if not FIR_REPORT_FILE.exists() or not IIR_REPORT_FILE.exists():
    st.error("File laporan FIR atau IIR tidak ditemukan.")
    st.stop()

try:
    df, fir_report, iir_report, sensitivity_df, manifest_df = load_data(
        EVALUATION_FILE.stat().st_mtime,
        FIR_REPORT_FILE.stat().st_mtime,
        IIR_REPORT_FILE.stat().st_mtime,
        SENSITIVITY_FILE.stat().st_mtime if SENSITIVITY_FILE.exists() else 0.0,
        MANIFEST_FILE.stat().st_mtime if MANIFEST_FILE.exists() else 0.0,
    )
except pd.errors.EmptyDataError:
    st.error("File evaluasi masih kosong. Jalankan Notebook 02 terlebih dahulu.")
    st.stop()

if df.empty:
    st.error("Data evaluasi kosong. Jalankan Notebook 02 terlebih dahulu.")
    st.stop()

df["target_snr_db"] = pd.to_numeric(df["target_snr_db"])
df["filter"] = df["filter"].astype(str).str.upper()

available_datasets = [d for d in DATASET_ORDER if d in df["dataset"].unique()]
for d in sorted(df["dataset"].unique()):
    if d not in available_datasets:
        available_datasets.append(d)

clean_counts_by_dataset = {}
if not manifest_df.empty and "dataset" in manifest_df.columns:
    ok_manifest = manifest_df[manifest_df.get("status", "SUCCESS") == "SUCCESS"]
    clean_counts_by_dataset = ok_manifest.groupby("dataset").size().to_dict()
else:
    for d in available_datasets:
        n_snr = max(df["target_snr_db"].nunique(), 1)
        clean_counts_by_dataset[d] = df[df["dataset"] == d]["filename"].nunique() // n_snr

total_clean_clips = sum(clean_counts_by_dataset.values())

# ==========================================
# 6. SIDEBAR NAVIGATION
# ==========================================

st.sidebar.markdown("""
<div style="display:flex;align-items:center;gap:11px;margin-bottom:22px;">
    <div style="
        background:linear-gradient(135deg, rgba(72,214,207,0.22), rgba(139,156,255,0.22));
        border:1px solid rgba(72,214,207,0.35);
        width:40px;height:40px;border-radius:12px;
        display:flex;align-items:center;justify-content:center;
        font-size:20px;color:#48D6CF;
    ">◉</div>
    <div>
        <div style="font-size:19px;font-weight:800;color:#F8FAFC;letter-spacing:-0.02em;">AudioLab</div>
        <div style="font-size:10px;letter-spacing:2px;color:#94A3B8;">DSP ANALYTICS</div>
    </div>
</div>
""", unsafe_allow_html=True)

st.sidebar.markdown(
    "<p style='color:#64748B;font-size:11px;letter-spacing:1.6px;font-weight:700;margin-bottom:6px;'>MAIN MENU</p>",
    unsafe_allow_html=True,
)

page = st.sidebar.radio(
    "Navigation",
    [
        "Overview",
        "Performance Evaluation",
        "Audio Comparison",
        "Audio Testing",
    ],
    format_func=lambda x: {
        "Overview": "◈  Overview",
        "Performance Evaluation": "▥  Performance Evaluation",
        "Audio Comparison": "♫  Audio Comparison",
        "Audio Testing": "⚙  Audio Testing",
    }[x],
    label_visibility="collapsed",
)

st.sidebar.markdown("---")
st.sidebar.markdown(
    "<p style='color:#64748B;font-size:11px;letter-spacing:1.6px;font-weight:700;margin-bottom:6px;'>ACTIVE DATASETS</p>",
    unsafe_allow_html=True,
)

badge_rows_html = ""
for d in available_datasets:
    color = "#48D6CF" if d == "common_voice" else "#8B9CFF"
    count = clean_counts_by_dataset.get(d, 0)
    badge_rows_html += (
        f"<div class='sidebar-badge-row'>"
        f"<span><span style='color:{color};font-weight:800;'>●</span> {format_dataset_label(d)}</span>"
        f"<span style='font-weight:700;color:#F8FAFC;'>{count}</span>"
        f"</div>"
    )

st.sidebar.markdown(
    f"""
    <div class="sidebar-badge-box">
        {badge_rows_html}
        <div class="sidebar-badge-row" style="border-top:1px solid rgba(148,163,184,0.14);margin-top:6px;padding-top:7px;">
            <span style="color:#94A3B8;">Total Clean Audio</span>
            <span style="font-weight:800;color:#48D6CF;">{total_clean_clips}</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

st.sidebar.markdown("---")
st.sidebar.caption("DSP PROJECT · UNESA 2026")

# ==========================================
# 7. HERO BANNER
# ==========================================

st.markdown(
    f"""
    <div class="hero-banner">
        <div class="hero-eyebrow">Digital Signal Processing · Comparative Study</div>
        <div class="hero-title">FIR vs IIR Speech Audio Denoising</div>
        <div class="hero-sub">
            Evaluasi kuantitatif dan perbandingan audio antara filter Low-Pass FIR (Hamming, 101 taps)
            dan IIR (Butterworth, orde 4) pada dua sumber dataset secara terpisah.
        </div>
        <div class="pill-row">
            <span class="pill pill-cyan">16 kHz · Mono WAV</span>
            <span class="pill pill-purple">Cutoff 3.400 Hz</span>
            <span class="pill">White Noise · 0 / 5 / 10 dB</span>
            <span class="pill">{total_clean_clips} Clean Clips · {len(df)} Evaluations</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# ==========================================
# 8. PAGE: OVERVIEW
# ==========================================

if page == "Overview":
    st.header("Project Overview")
    st.write(
        "Ringkasan eksperimen denoising pada dua dataset independen — "
        "**Mozilla Common Voice** (dataset sekunder) dan **Group Recording** (dataset primer kelompok) — "
        "yang dievaluasi secara terpisah pada kondisi noise yang identik."
    )

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Clean Speech Clips", f"{total_clean_clips}", delta="20 CV + 30 Group")
    col2.metric("Noisy Conditions", f"{df['filename'].nunique()}", delta="3 SNR Levels")
    col3.metric("Total Evaluations", f"{len(df)}", delta="FIR + IIR")
    col4.metric("Filtered Outputs", f"{len(fir_report) + len(iir_report)}", delta=f"{len(fir_report)} FIR · {len(iir_report)} IIR")

    st.divider()

    st.subheader("Experimental Configuration")
    spec_col1, spec_col2 = st.columns(2)

    with spec_col1:
        st.markdown("""
        <div class="spec-card">
            <div class="spec-card-title">
                <span>FIR Digital Filter</span>
                <span class="pill pill-cyan">Linear Phase</span>
            </div>
            <div class="spec-row"><span class="spec-key">Filter Type</span><span class="spec-val">Low-Pass FIR (lfilter)</span></div>
            <div class="spec-row"><span class="spec-key">Window Function</span><span class="spec-val">Hamming Window</span></div>
            <div class="spec-row"><span class="spec-key">Filter Length</span><span class="spec-val">101 Taps</span></div>
            <div class="spec-row"><span class="spec-key">Cutoff Frequency</span><span class="spec-val">3.400 Hz</span></div>
            <div class="spec-row"><span class="spec-key">Delay Compensation</span><span class="spec-val">Exact Group Delay (50 samples / 3,125 ms)</span></div>
        </div>
        """, unsafe_allow_html=True)

    with spec_col2:
        st.markdown("""
        <div class="spec-card">
            <div class="spec-card-title">
                <span>IIR Digital Filter</span>
                <span class="pill pill-purple">Low Latency</span>
            </div>
            <div class="spec-row"><span class="spec-key">Filter Type</span><span class="spec-val">Low-Pass Butterworth (sosfilt)</span></div>
            <div class="spec-row"><span class="spec-key">Filter Order</span><span class="spec-val">Order 4 (2 Second-Order Sections)</span></div>
            <div class="spec-row"><span class="spec-key">Phase Response</span><span class="spec-val">Nonlinear Phase (Causal)</span></div>
            <div class="spec-row"><span class="spec-key">Cutoff Frequency</span><span class="spec-val">3.400 Hz</span></div>
            <div class="spec-row"><span class="spec-key">Delay Compensation</span><span class="spec-val">Bulk Causal Lag (2 samples) + Sensitivity Check</span></div>
        </div>
        """, unsafe_allow_html=True)

    st.divider()

    st.subheader("Dataset Distribution by Target SNR")
    snr_dataset_counts = (
        df.groupby(["dataset_label", "target_snr_db"])["filename"]
        .nunique()
        .reset_index(name="Number of Audio")
    )

    fig_dist = px.bar(
        snr_dataset_counts,
        x="target_snr_db",
        y="Number of Audio",
        color="dataset_label",
        color_discrete_map=DATASET_COLORS,
        barmode="group",
        text="Number of Audio",
        labels={
            "target_snr_db": "Target SNR (dB)",
            "Number of Audio": "Number of Noisy Clips",
            "dataset_label": "Dataset",
        },
        title="Noisy Audio Distribution per Dataset & SNR Level",
    )
    fig_dist.update_traces(textposition="outside")
    style_plotly_fig(fig_dist, title="Noisy Audio Distribution per Dataset & SNR Level", height=360)
    fig_dist.update_xaxes(type="category")
    st.plotly_chart(fig_dist, width="stretch", key="overview_snr_distribution")

    st.divider()

    st.subheader("Per-Dataset Performance Summary")
    st.caption(
        "Sesuai prinsip metodologi, hasil evaluasi disajikan terpisah untuk setiap sumber dataset "
        "agar perbedaan karakteristik rekaman Common Voice dan Group Recording tetap terlihat jelas."
    )

    tab_labels = [f"{format_dataset_label(d)} ({clean_counts_by_dataset.get(d, 0)} clips)" for d in available_datasets]
    tabs = st.tabs(tab_labels)
    for tab, d_code in zip(tabs, available_datasets):
        with tab:
            render_dataset_insight_panel(df[df["dataset"] == d_code], format_dataset_label(d_code))

# ==========================================
# 9. PAGE: PERFORMANCE EVALUATION
# ==========================================

elif page == "Performance Evaluation":
    st.header("Performance Evaluation")
    st.write(
        "Perbandingan kuantitatif filter **FIR** dan **IIR** pada kondisi SNR 0, 5, dan 10 dB "
        "dengan pemisahan eksplisit antara **Mozilla Common Voice** dan **Group Recording**."
    )

    metric_options = {
        "Output SNR (dB)": ("output_snr_db", ".3f"),
        "SNR Improvement (dB)": ("snr_improvement_db", ".3f"),
        "MSE": ("mse", ".5f"),
        "RMSE": ("rmse", ".5f"),
        "Processing Time (s)": ("processing_time_seconds", ".5f"),
    }
    available_metric_options = {
        label: info for label, info in metric_options.items() if info[0] in df.columns
    }

    ctrl_col1, ctrl_col2 = st.columns([1.2, 1.2])
    with ctrl_col1:
        selected_metric = st.selectbox(
            "Select Evaluation Metric",
            list(available_metric_options.keys()),
        )
    with ctrl_col2:
        dataset_scope_options = ["Compare Both Datasets (Side-by-Side)"] + [
            format_dataset_label(d) for d in available_datasets
        ]
        selected_scope = st.selectbox("Dataset View", dataset_scope_options)

    metric_column, text_fmt = available_metric_options[selected_metric]

    if selected_scope == "Compare Both Datasets (Side-by-Side)" and len(available_datasets) >= 2:
        summary_per_ds = (
            df.groupby(["dataset", "dataset_label", "target_snr_db", "filter"])[metric_column]
            .mean()
            .reset_index()
        )

        fig = make_subplots(
            rows=1,
            cols=len(available_datasets),
            subplot_titles=[format_dataset_label(d) for d in available_datasets],
            shared_yaxes=True,
            horizontal_spacing=0.08,
        )

        for col_idx, d_code in enumerate(available_datasets, start=1):
            sub = summary_per_ds[summary_per_ds["dataset"] == d_code]
            for filt in ["FIR", "IIR"]:
                f_sub = sub[sub["filter"] == filt].sort_values("target_snr_db")
                fig.add_trace(
                    go.Bar(
                        x=[f"{int(s)} dB" for s in f_sub["target_snr_db"]],
                        y=f_sub[metric_column],
                        name=filt,
                        marker_color=FILTER_COLORS[filt],
                        text=[f"{v:{text_fmt}}" for v in f_sub[metric_column]],
                        textposition="outside",
                        showlegend=(col_idx == 1),
                        legendgroup=filt,
                    ),
                    row=1,
                    col=col_idx,
                )
            fig.update_xaxes(title_text="Target SNR", row=1, col=col_idx)

        fig.update_yaxes(title_text=selected_metric, row=1, col=1)
        style_plotly_fig(
            fig,
            title=f"FIR vs IIR — {selected_metric} (Per Dataset)",
            height=440,
            barmode="group",
        )
        st.plotly_chart(fig, width="stretch", key="performance_side_by_side")

        st.divider()
        st.subheader("Detailed Comparison Table (Per Dataset)")
        pivot_table = (
            df.groupby(["dataset_label", "target_snr_db", "filter"])[
                ["output_snr_db", "snr_improvement_db", "mse", "rmse", "processing_time_seconds"]
            ]
            .mean()
            .reset_index()
            .rename(columns={
                "dataset_label": "Dataset",
                "target_snr_db": "Target SNR (dB)",
                "filter": "Filter",
                "output_snr_db": "Output SNR (dB)",
                "snr_improvement_db": "SNR Improvement (dB)",
                "mse": "MSE",
                "rmse": "RMSE",
                "processing_time_seconds": "Processing Time (s)",
            })
        )
        st.dataframe(
            pivot_table.style.format({
                "Output SNR (dB)": "{:.4f}",
                "SNR Improvement (dB)": "{:+.4f}",
                "MSE": "{:.6f}",
                "RMSE": "{:.6f}",
                "Processing Time (s)": "{:.6f}",
            }),
            width="stretch",
            hide_index=True,
        )
        filtered_sens = sensitivity_df
    else:
        chosen_code = next(
            (d for d in available_datasets if format_dataset_label(d) == selected_scope),
            available_datasets[0],
        )
        sub_df = df[df["dataset"] == chosen_code]
        summary = (
            sub_df.groupby(["target_snr_db", "filter"])[metric_column]
            .mean()
            .reset_index()
        )
        summary["snr_label"] = summary["target_snr_db"].apply(lambda x: f"{int(x)} dB")

        fig = px.bar(
            summary,
            x="snr_label",
            y=metric_column,
            color="filter",
            color_discrete_map=FILTER_COLORS,
            barmode="group",
            text_auto=text_fmt,
            labels={
                "snr_label": "Target SNR",
                metric_column: selected_metric,
                "filter": "Filter",
            },
            title=f"FIR vs IIR — {selected_metric} ({selected_scope})",
        )
        fig.update_traces(textposition="outside")
        style_plotly_fig(fig, title=f"FIR vs IIR — {selected_metric} ({selected_scope})", height=430)
        st.plotly_chart(fig, width="stretch", key="performance_single_dataset")

        st.divider()
        st.subheader(f"Detailed Evaluation Table — {selected_scope}")
        detail_tbl = (
            sub_df.groupby(["target_snr_db", "filter"])[
                ["output_snr_db", "snr_improvement_db", "mse", "rmse", "processing_time_seconds"]
            ]
            .mean()
            .reset_index()
            .rename(columns={
                "target_snr_db": "Target SNR (dB)",
                "filter": "Filter",
                "output_snr_db": "Output SNR (dB)",
                "snr_improvement_db": "SNR Improvement (dB)",
                "mse": "MSE",
                "rmse": "RMSE",
                "processing_time_seconds": "Processing Time (s)",
            })
        )
        st.dataframe(
            detail_tbl.style.format({
                "Output SNR (dB)": "{:.4f}",
                "SNR Improvement (dB)": "{:+.4f}",
                "MSE": "{:.6f}",
                "RMSE": "{:.6f}",
                "Processing Time (s)": "{:.6f}",
            }),
            width="stretch",
            hide_index=True,
        )
        filtered_sens = (
            sensitivity_df[sensitivity_df["dataset"] == chosen_code]
            if not sensitivity_df.empty and "dataset" in sensitivity_df.columns
            else sensitivity_df
        )

    if not filtered_sens.empty:
        st.divider()
        with st.expander("Alignment Methodology & IIR Sensitivity Analysis"):
            st.write(
                "Evaluasi utama mengompensasi *group delay* eksak FIR (50 sampel) dan "
                "*bulk delay* kausal dominan IIR (2 sampel via cross-correlation). "
                "Tabel berikut memperlihatkan dampak pergeseran fase IIR jika dievaluasi tanpa alignment (0 sampel)."
            )
            sens_display = filtered_sens.copy()
            if "dataset_label" in sens_display.columns:
                cols = ["dataset_label"] + [c for c in sens_display.columns if c not in ("dataset", "dataset_label")]
                sens_display = sens_display[cols].rename(columns={"dataset_label": "Dataset"})
            st.dataframe(sens_display, width="stretch", hide_index=True)

# ==========================================
# 10. PAGE: AUDIO COMPARISON
# ==========================================

elif page == "Audio Comparison":
    st.header("Audio Comparison")
    st.write(
        "Dengarkan dan bandingkan rekaman **Clean**, **Noisy**, **FIR Output**, dan **IIR Output** "
        "beserta grafik waveform dan spektrum frekuensinya."
    )

    f_col1, f_col2, f_col3 = st.columns([1.1, 0.8, 1.5])

    with f_col1:
        ds_filter = st.selectbox(
            "Dataset Source",
            available_datasets,
            format_func=format_dataset_label,
        )

    ds_df = df[df["dataset"] == ds_filter]
    snr_options = sorted(ds_df["target_snr_db"].unique())

    with f_col2:
        selected_snr = st.selectbox(
            "Target SNR",
            snr_options,
            format_func=lambda x: f"{int(x)} dB",
        )

    available_files = sorted(
        ds_df[ds_df["target_snr_db"] == selected_snr]["filename"].unique()
    )

    with f_col3:
        selected_file = st.selectbox("Select Audio Clip", available_files)

    clean_filename = re.sub(r"_SNR-?\d+dB(?=\.wav$)", "", selected_file)
    clean_path = CLEAN_DIR / clean_filename
    noisy_path = NOISY_DIR / selected_file
    fir_path = FIR_DIR / f"fir_{selected_file}"
    iir_path = IIR_DIR / f"iir_{selected_file}"

    audio_files = {
        "Clean Speech": clean_path,
        "Noisy Speech": noisy_path,
        "FIR Output": fir_path,
        "IIR Output": iir_path,
    }

    st.markdown(
        f"""
        <div class="pill-row" style="margin: 8px 0 18px;">
            <span class="pill pill-cyan">Dataset: {format_dataset_label(ds_filter)}</span>
            <span class="pill pill-purple">Target SNR: {int(selected_snr)} dB</span>
            <span class="pill">Clean Source: {clean_filename}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.subheader("Audio Playback")
    columns = st.columns(2)
    for index, (label, path) in enumerate(audio_files.items()):
        with columns[index % 2]:
            st.markdown(f"**{label}**")
            if path.exists():
                st.audio(str(path))
            else:
                st.warning(f"File tidak ditemukan: {path.name}")

    st.divider()
    st.subheader("Quantitative Evaluation — Selected Clip")

    selected_result = df[df["filename"] == selected_file]
    eval_cols = [
        col for col in [
            "filter",
            "input_snr_db",
            "output_snr_db",
            "snr_improvement_db",
            "mse",
            "rmse",
            "alignment_lag_samples",
            "processing_time_seconds",
        ]
        if col in selected_result.columns
    ]
    st.dataframe(
        selected_result[eval_cols].rename(columns={
            "filter": "Filter",
            "input_snr_db": "Input SNR (dB)",
            "output_snr_db": "Output SNR (dB)",
            "snr_improvement_db": "SNR Improvement (dB)",
            "mse": "MSE",
            "rmse": "RMSE",
            "alignment_lag_samples": "Alignment Lag (samples)",
            "processing_time_seconds": "Processing Time (s)",
        }),
        width="stretch",
        hide_index=True,
    )

    if all(path.exists() for path in audio_files.values()):
        st.divider()
        st.subheader("Visual Comparison (Waveform & Frequency Spectrum)")

        clean_sig, sr_c = sf.read(clean_path)
        noisy_sig, _ = sf.read(noisy_path)
        fir_sig, _ = sf.read(fir_path)
        iir_sig, _ = sf.read(iir_path)

        fir_lag = 50
        iir_lag = 2
        if (
            "alignment_lag_samples" in selected_result.columns
            and not selected_result[selected_result["filter"] == "IIR"].empty
        ):
            iir_lag = int(
                selected_result[selected_result["filter"] == "IIR"]["alignment_lag_samples"].iloc[0]
            )

        fir_vis = fir_sig[fir_lag:] if len(fir_sig) > fir_lag else fir_sig
        iir_vis = iir_sig[iir_lag:] if (iir_lag > 0 and len(iir_sig) > iir_lag) else iir_sig
        vis_len = min(len(clean_sig), len(noisy_sig), len(fir_vis), len(iir_vis))

        fig_wave = build_waveform_figure(
            [
                ("Clean Speech", clean_sig[:vis_len], "#94A3B8", "dot"),
                ("Noisy Speech", noisy_sig[:vis_len], "#F59E0B", "solid"),
                (f"FIR Output (aligned -{fir_lag})", fir_vis[:vis_len], "#48D6CF", "solid"),
                (f"IIR Output (aligned -{iir_lag})", iir_vis[:vis_len], "#8B9CFF", "solid"),
            ],
            title=f"Waveform Comparison — {selected_file}",
            sr=sr_c,
            height=380,
        )
        st.plotly_chart(fig_wave, width="stretch", key="comparison_waveform")

        fig_spec = build_spectrum_figure(
            [
                ("Clean Speech", clean_sig, "#94A3B8"),
                ("Noisy Speech", noisy_sig, "#F59E0B"),
                ("FIR Output", fir_sig, "#48D6CF"),
                ("IIR Output", iir_sig, "#8B9CFF"),
            ],
            title=f"Frequency Spectrum Comparison (Cutoff 3.400 Hz) — {selected_file}",
            sr=sr_c,
            height=410,
        )
        fig_spec.add_vline(
            x=3400,
            line_dash="dash",
            line_color="#F472B6",
            annotation_text="Cutoff 3.400 Hz",
        )
        st.plotly_chart(fig_spec, width="stretch", key="comparison_spectrum")

# ==========================================
# 11. PAGE: AUDIO TESTING
# ==========================================

elif page == "Audio Testing":
    st.header("Audio Testing")
    st.write(
        "Unggah file audio dalam berbagai format (**WAV, MP3, M4A, FLAC, OGG, AAC**, dll.). "
        "Audio akan otomatis dikonversi dan di-preprocess menjadi **WAV Mono 16 kHz (PCM 16-bit)** "
        "sebelum diuji dengan filter **FIR** dan **IIR**."
    )
    st.info(
        "Catatan metodologi: audio unggahan tidak memiliki sinyal bersih referensi (*clean reference*), "
        "sehingga metrik berbasis referensi (SNR improvement, MSE, RMSE) tidak dihitung di halaman ini. "
        "Pengujian berfokus pada waktu pemrosesan, pendengaran audio, waveform, spektrum frekuensi, dan spektrogram."
    )

    uploaded_file = st.file_uploader(
        "Upload Audio File",
        type=["wav", "mp3", "m4a", "flac", "ogg", "aac", "wma", "opus", "webm"],
        help="Mendukung WAV, MP3, M4A, FLAC, OGG, AAC, WMA, OPUS, dan WEBM (mono atau stereo).",
    )

    if uploaded_file is not None:
        st.divider()
        try:
            audio, audio_info = preprocess_uploaded_audio(uploaded_file)
            original_sr = audio_info["original_sr"]
            original_fmt = audio_info["original_format"]
            original_ch = "Mono" if audio_info["original_channels"] == 1 else f"{audio_info['original_channels']} ch (Stereo)"
            file_stem = re.sub(r"[^A-Za-z0-9_-]+", "_", Path(uploaded_file.name).stem).strip("_") or "audio"

            duration = len(audio) / TARGET_SR

            col1, col2, col3, col4 = st.columns(4)
            col1.metric("Original Input", f"{original_fmt}", delta=original_ch)
            col2.metric("Original Sample Rate", f"{original_sr:,} Hz")
            col3.metric("Preprocessed", "WAV 16 kHz", delta="Mono · PCM 16-bit")
            col4.metric("Audio Duration", f"{duration:.2f} sec")

            if audio_info["converted_to_wav"]:
                st.success(
                    f"Auto-preprocess selesai: `{uploaded_file.name}` ({original_fmt}, {original_sr:,} Hz, {original_ch}) "
                    "berhasil dikonversi ke **WAV Mono 16.000 Hz (PCM 16-bit)**."
                )

            st.subheader("Preprocessed Audio (WAV 16 kHz Mono)")
            original_bytes = audio_to_wav_bytes(audio)
            st.audio(original_bytes, format="audio/wav")
            st.download_button(
                label="Download Preprocessed WAV (16 kHz Mono)",
                data=original_bytes,
                file_name=f"{file_stem}_16khz_mono.wav",
                mime="audio/wav",
                key="download_preprocessed_wav",
            )

            st.divider()
            st.subheader("Filter Configuration")

            cfg_col1, cfg_col2 = st.columns([1, 1.4])
            with cfg_col1:
                selected_filter = st.selectbox(
                    "Choose Filter",
                    ["Both FIR and IIR", "FIR", "IIR"],
                )
            with cfg_col2:
                cutoff = st.slider(
                    "Cutoff Frequency (Hz)",
                    min_value=1000,
                    max_value=7000,
                    value=3400,
                    step=100,
                )

            st.caption(
                f"FIR: 101 taps, Hamming window | IIR: Butterworth order 4 | "
                f"Timing: median of {TIMING_REPEATS} runs"
            )

            current_metadata = {
                "filename": uploaded_file.name,
                "size": uploaded_file.size,
                "filter": selected_filter,
                "cutoff": cutoff,
            }

            if st.button("Process Audio", type="primary", width="stretch"):
                results = {}
                if selected_filter in ["Both FIR and IIR", "FIR"]:
                    fir_audio, fir_time = apply_fir_filter(audio, cutoff)
                    results["FIR"] = {"audio": fir_audio, "time": fir_time}

                if selected_filter in ["Both FIR and IIR", "IIR"]:
                    iir_audio, iir_time = apply_iir_filter(audio, cutoff)
                    results["IIR"] = {"audio": iir_audio, "time": iir_time}

                st.session_state["audio_test_results"] = results
                st.session_state["audio_test_metadata"] = current_metadata

            saved_meta = st.session_state.get("audio_test_metadata", {})
            same_file = (
                saved_meta.get("filename") == uploaded_file.name
                and saved_meta.get("size") == uploaded_file.size
            )

            if "audio_test_results" in st.session_state and same_file:
                if saved_meta != current_metadata:
                    st.warning(
                        "Konfigurasi filter berubah sejak pemrosesan terakhir. "
                        "Klik 'Process Audio' untuk memperbarui hasil."
                    )

                results = st.session_state["audio_test_results"]
                st.divider()
                st.subheader("Filtering Results")

                for filter_name, result in results.items():
                    filtered_audio = result["audio"]
                    processing_time = result["time"]

                    st.markdown(f"### {filter_name} Output")

                    c1, c2 = st.columns(2)
                    c1.metric("Processing Time (Median)", f"{processing_time:.6f} sec")
                    c2.metric("Output Duration", f"{len(filtered_audio) / TARGET_SR:.2f} sec")

                    output_bytes = audio_to_wav_bytes(filtered_audio)
                    st.audio(output_bytes, format="audio/wav")

                    st.download_button(
                        label=f"Download {filter_name} Output (WAV)",
                        data=output_bytes,
                        file_name=f"{file_stem}_{filter_name.lower()}_output.wav",
                        mime="audio/wav",
                        key=f"download_{filter_name}",
                    )

                    filter_color = FILTER_COLORS.get(filter_name, "#8B9CFF")

                    fig_wave = build_waveform_figure(
                        [
                            ("Original", audio, "#94A3B8", "solid"),
                            (f"{filter_name} Output", filtered_audio, filter_color, "solid"),
                        ],
                        title=f"Original vs {filter_name} Waveform",
                        sr=TARGET_SR,
                        height=350,
                    )
                    st.plotly_chart(fig_wave, width="stretch", key=f"waveform_{filter_name.lower()}")

                    st.markdown(f"#### Frequency Spectrum — {filter_name}")
                    fig_spectrum = build_spectrum_figure(
                        [
                            ("Original", audio, "#94A3B8"),
                            (f"{filter_name} Output", filtered_audio, filter_color),
                        ],
                        title="Original vs Filtered Frequency Spectrum",
                        sr=TARGET_SR,
                        height=400,
                    )
                    fig_spectrum.add_vline(
                        x=saved_meta.get("cutoff", cutoff),
                        line_dash="dash",
                        line_color="#F472B6",
                        annotation_text=f"Cutoff {saved_meta.get('cutoff', cutoff)} Hz",
                    )
                    st.plotly_chart(fig_spectrum, width="stretch", key=f"spectrum_{filter_name.lower()}")

                    st.markdown(f"#### Spectrogram — {filter_name}")
                    sp1, sp2 = st.columns(2)
                    with sp1:
                        st.markdown("**Original Audio**")
                        st.plotly_chart(
                            build_spectrogram_figure(audio, TARGET_SR, height=340),
                            width="stretch",
                            key=f"spectrogram_original_{filter_name.lower()}",
                        )
                    with sp2:
                        st.markdown(f"**{filter_name} Output**")
                        st.plotly_chart(
                            build_spectrogram_figure(filtered_audio, TARGET_SR, height=340),
                            width="stretch",
                            key=f"spectrogram_filtered_{filter_name.lower()}",
                        )

                    st.divider()

        except Exception as error:
            st.error(f"Unable to process audio: {error}")
    else:
        st.info("Upload file audio (WAV, MP3, M4A, FLAC, OGG, AAC, dll.) untuk mulai pengujian.")
        st.markdown("**Auto-preprocessing:** Semua format audio akan dikonversi otomatis ke **WAV Mono 16 kHz (PCM 16-bit)**.")

# ==========================================
# 12. FOOTER
# ==========================================

st.divider()
st.caption("AudioLab · Digital Signal Processing Project · FIR vs IIR Audio Denoising (2026)")
