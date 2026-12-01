
from pathlib import Path
import re

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import soundfile as sf
import streamlit as st
import io
import time
from math import gcd
from scipy import signal

# ==========================================
# 1. CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="FIR vs IIR Audio Denoising",
    page_icon="",
    layout="wide"
)




st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&display=swap');

:root {
    --bg: #0B1120;
    --sidebar: #0D1728;
    --panel: #131F30;
    --panel-hover: #192A40;
    --border: #26384D;
    --text: #EDF3FA;
    --muted: #91A4BA;
    --cyan: #48D6CF;
    --purple: #8B9CFF;
}

.stApp {
    background: var(--bg);
    color: var(--text);
    font-family: 'DM Sans', sans-serif;
}

/* Main layout */
.block-container {
    max-width: 1450px;
    padding: 2.2rem 3rem 3rem;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background: var(--sidebar);
    border-right: 1px solid var(--border);
}

[data-testid="stSidebar"] .block-container {
    padding: 2rem 1.2rem;
}

[data-testid="stSidebar"] [data-testid="stRadio"] label {
    border-radius: 10px;
    padding: 10px 12px;
    margin-bottom: 5px;
    transition: 0.2s ease;
}

[data-testid="stSidebar"] [data-testid="stRadio"] label:hover {
    background: var(--panel-hover);
}

/* Typography */
h1, h2, h3, p, div, span {
    font-family: 'DM Sans', sans-serif;
}

h1 {
    font-size: 2rem !important;
    font-weight: 800 !important;
    letter-spacing: -1px;
    color: var(--text);
}

h2 {
    font-size: 1.4rem !important;
    font-weight: 700 !important;
    letter-spacing: -0.4px;
}

h3 {
    font-size: 1.08rem !important;
    font-weight: 700 !important;
}

p {
    color: #B1C0D0;
}

/* Metric cards */
[data-testid="stMetric"] {
    background: linear-gradient(145deg, #17263A, #121E2F);
    border: 1px solid var(--border);
    border-radius: 15px;
    padding: 19px 21px;
    transition: 0.2s ease;
}

[data-testid="stMetric"]:hover {
    border-color: #3B6577;
    background: var(--panel-hover);
}

[data-testid="stMetricLabel"] {
    color: var(--muted) !important;
    font-size: 0.82rem;
    font-weight: 600;
}

[data-testid="stMetricValue"] {
    color: var(--text) !important;
    font-size: 1.8rem;
    font-weight: 800;
}

[data-testid="stMetricDelta"] {
    font-size: 0.78rem;
}

/* Charts */
[data-testid="stPlotlyChart"] {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 15px;
    padding: 10px;
}

/* Tables */
[data-testid="stDataFrame"] {
    border: 1px solid var(--border);
    border-radius: 12px;
    overflow: hidden;
}

/* Selectbox */
div[data-baseweb="select"] > div {
    background: var(--panel);
    border-color: var(--border);
    border-radius: 10px;
}

/* Buttons */
.stButton button,
.stDownloadButton button {
    background: var(--cyan);
    color: #07131D;
    border: none;
    border-radius: 10px;
    font-weight: 700;
    transition: 0.2s ease;
}

.stButton button:hover,
.stDownloadButton button:hover {
    background: #75E6DF;
    color: #07131D;
    border: none;
    transform: translateY(-1px);
}

/* Radio buttons */
div[role="radiogroup"] {
    gap: 8px;
}

div[role="radiogroup"] label {
    background: var(--panel);
    border: 1px solid var(--border);
    padding: 10px 12px;
    border-radius: 9px;
}

/* Dividers */
hr {
    border-color: var(--border);
    margin: 1.5rem 0;
}

/* Captions */
[data-testid="stCaptionContainer"] {
    color: var(--muted);
}

/* Alerts */
[data-testid="stAlert"] {
    border-radius: 12px;
}

/* File uploader */
[data-testid="stFileUploader"] {
    background: var(--panel);
    border: 1px dashed #3A526B;
    border-radius: 13px;
    padding: 12px;
}

/* Hide default Streamlit elements */
#MainMenu, footer {
    visibility: hidden;
}

</style>
""", unsafe_allow_html=True)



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


# ==========================================
# 2. LOAD DATA
# ==========================================

@st.cache_data
def load_data():
    evaluation = pd.read_csv(EVALUATION_FILE)
    fir_report = pd.read_csv(FIR_REPORT_FILE)
    iir_report = pd.read_csv(IIR_REPORT_FILE)

    return evaluation, fir_report, iir_report


# ==========================================
# PERFORMANCE INSIGHT FUNCTIONS
# ==========================================

def generate_performance_insights(df):

    # Menghitung rata-rata metrik berdasarkan filter
    performance = (
        df.groupby("filter")[
            [
                "output_snr_db",
                "snr_improvement_db",
                "mse",
                "rmse",
                "processing_time_seconds"
            ]
        ]
        .mean()
    )

    # Memastikan FIR dan IIR tersedia
    if not {"FIR", "IIR"}.issubset(performance.index):
        return performance, []

    fir = performance.loc["FIR"]
    iir = performance.loc["IIR"]

    insights = []

    # 1. Output SNR (semakin tinggi semakin baik)
    if fir["output_snr_db"] > iir["output_snr_db"]:
        winner = "FIR"
        difference = fir["output_snr_db"] - iir["output_snr_db"]
    else:
        winner = "IIR"
        difference = iir["output_snr_db"] - fir["output_snr_db"]

    insights.append({
        "title": "Output SNR",
        "winner": winner,
        "description": (
            f"{winner} menghasilkan output SNR rata-rata "
            f"{difference:.4f} dB lebih tinggi."
        )
    })

    # 2. SNR Improvement (semakin tinggi semakin baik)
    if fir["snr_improvement_db"] > iir["snr_improvement_db"]:
        winner = "FIR"
        difference = fir["snr_improvement_db"] - iir["snr_improvement_db"]
    else:
        winner = "IIR"
        difference = iir["snr_improvement_db"] - fir["snr_improvement_db"]

    insights.append({
        "title": "SNR Improvement",
        "winner": winner,
        "description": (
            f"{winner} memberikan peningkatan SNR rata-rata "
            f"{difference:.4f} dB lebih besar."
        )
    })

    # 3. RMSE (semakin rendah semakin baik)
    if fir["rmse"] < iir["rmse"]:
        winner = "FIR"
        difference = iir["rmse"] - fir["rmse"]
    else:
        winner = "IIR"
        difference = fir["rmse"] - iir["rmse"]

    insights.append({
        "title": "RMSE",
        "winner": winner,
        "description": (
            f"{winner} memiliki RMSE rata-rata "
            f"{difference:.6f} lebih rendah."
        )
    })

    # 4. Processing Time (semakin rendah semakin baik)
    if fir["processing_time_seconds"] < iir["processing_time_seconds"]:
        winner = "FIR"
        difference = iir["processing_time_seconds"] - fir["processing_time_seconds"]
    else:
        winner = "IIR"
        difference = fir["processing_time_seconds"] - iir["processing_time_seconds"]

    insights.append({
        "title": "Processing Time",
        "winner": winner,
        "description": (
            f"{winner} membutuhkan waktu pemrosesan rata-rata "
            f"{difference:.6f} detik lebih singkat."
        )
    })

    return performance, insights


def generate_snr_insights(df):

    snr_summary = (
        df.groupby(["target_snr_db", "filter"])[
            [
                "output_snr_db",
                "snr_improvement_db",
                "rmse",
                "processing_time_seconds"
            ]
        ]
        .mean()
        .reset_index()
    )

    insights = []

    for snr in sorted(snr_summary["target_snr_db"].unique()):

        snr_data = snr_summary[
            snr_summary["target_snr_db"] == snr
        ]

        # Pastikan kedua filter tersedia
        if not {"FIR", "IIR"}.issubset(set(snr_data["filter"])):
            continue

        fir = snr_data[snr_data["filter"] == "FIR"].iloc[0]
        iir = snr_data[snr_data["filter"] == "IIR"].iloc[0]

        # Output SNR: semakin tinggi semakin baik
        if fir["output_snr_db"] > iir["output_snr_db"]:
            snr_winner = "FIR"
            snr_difference = fir["output_snr_db"] - iir["output_snr_db"]
        elif iir["output_snr_db"] > fir["output_snr_db"]:
            snr_winner = "IIR"
            snr_difference = iir["output_snr_db"] - fir["output_snr_db"]
        else:
            snr_winner = "Equal"
            snr_difference = 0

        # Processing time: semakin rendah semakin baik
        if fir["processing_time_seconds"] < iir["processing_time_seconds"]:
            speed_winner = "FIR"
        elif iir["processing_time_seconds"] < fir["processing_time_seconds"]:
            speed_winner = "IIR"
        else:
            speed_winner = "Equal"

        insights.append({
            "snr": snr,
            "output_winner": snr_winner,
            "output_difference": snr_difference,
            "speed_winner": speed_winner,
            "fir_output_snr": fir["output_snr_db"],
            "iir_output_snr": iir["output_snr_db"],
            "fir_rmse": fir["rmse"],
            "iir_rmse": iir["rmse"]
        })

    return snr_summary, insights



st.markdown("""
<div style="
    display:flex;
    align-items:center;
    gap:14px;
    margin-bottom:24px;
">
    <div style="
        background:#123C4A;
        padding:13px;
        border-radius:13px;
        font-size:25px;
    ">◉</div>
    <div>
        <div style="
            color:#EDF3FA;
            font-size:25px;
            font-weight:800;
            letter-spacing:-0.8px;
        ">AudioLab</div>
        <div style="
            color:#91A4BA;
            font-size:11px;
            letter-spacing:2px;
        ">SIGNAL PROCESSING PLATFORM</div>
    </div>
</div>
<div style="
    background:linear-gradient(110deg,#14283B,#12243A,#17243B);
    border:1px solid #29465B;
    border-radius:16px;
    padding:26px 30px;
    margin-bottom:28px;
">
    <div style="
        color:#48D6CF;
        font-size:11px;
        font-weight:700;
        letter-spacing:2px;
        margin-bottom:10px;
    ">DIGITAL SIGNAL PROCESSING PROJECT</div>
    <div style="
        color:#F1F5F9;
        font-size:27px;
        font-weight:800;
        margin-bottom:8px;
    ">Audio Denoising Analytics</div>
    <div style="
        color:#A5B7CA;
        font-size:14px;
    ">Explore, analyze, and compare FIR and IIR filtering performance.</div>
</div>
""", unsafe_allow_html=True)

if not EVALUATION_FILE.exists():
    st.error(f"File tidak ditemukan: {EVALUATION_FILE}")
    st.stop()

if not FIR_REPORT_FILE.exists() or not IIR_REPORT_FILE.exists():
    st.error("File laporan FIR atau IIR tidak ditemukan.")
    st.stop()

df, fir_report, iir_report = load_data()

# Pastikan tipe data benar
df["target_snr_db"] = pd.to_numeric(df["target_snr_db"])
df["filter"] = df["filter"].astype(str).str.upper()


# ==========================================
# AUDIO TESTING FUNCTIONS
# ==========================================

TARGET_SR = 16000

def preprocess_uploaded_audio(uploaded_file):
    """
    Membaca audio, mengubah stereo menjadi mono,
    dan melakukan resampling ke 16 kHz.
    """

    audio, original_sr = sf.read(uploaded_file)

    if audio.ndim == 2:
        audio = np.mean(audio, axis=1)

    audio = audio.astype(np.float64)

    if original_sr != TARGET_SR:
        common_divisor = gcd(original_sr, TARGET_SR)

        audio = signal.resample_poly(
            audio,
            TARGET_SR // common_divisor,
            original_sr // common_divisor
        )

    return audio, original_sr


def apply_fir_filter(audio, cutoff=3400):
    """FIR low-pass filter menggunakan Hamming window."""

    coefficients = signal.firwin(
        numtaps=101,
        cutoff=cutoff,
        fs=TARGET_SR,
        window="hamming"
    )

    start = time.perf_counter()

    filtered_audio = signal.lfilter(
        coefficients,
        [1.0],
        audio
    )

    processing_time = time.perf_counter() - start

    return filtered_audio, processing_time


def apply_iir_filter(audio, cutoff=3400):
    """IIR Butterworth low-pass filter."""

    sos = signal.butter(
        4,
        cutoff,
        btype="lowpass",
        fs=TARGET_SR,
        output="sos"
    )

    start = time.perf_counter()

    filtered_audio = signal.sosfilt(
        sos,
        audio
    )

    processing_time = time.perf_counter() - start

    return filtered_audio, processing_time


def audio_to_wav_bytes(audio):
    """Mengubah array audio menjadi file WAV dalam memory."""

    buffer = io.BytesIO()

    sf.write(
        buffer,
        audio,
        TARGET_SR,
        format="WAV",
        subtype="PCM_16"
    )

    buffer.seek(0)

    return buffer.getvalue()

# ==========================================
# FREQUENCY ANALYSIS FUNCTIONS
# ==========================================

def calculate_frequency_spectrum(audio, sr=16000):
    """
    Menghitung single-sided amplitude spectrum
    menggunakan Fast Fourier Transform.
    """

    n = len(audio)

    window = np.hanning(n)
    windowed_audio = audio * window

    spectrum = np.abs(
        np.fft.rfft(windowed_audio)
    )

    frequencies = np.fft.rfftfreq(
        n,
        d=1 / sr
    )

    spectrum_db = 20 * np.log10(
        spectrum / (np.sum(window) / 2) + 1e-10
    )

    return frequencies, spectrum_db


def calculate_spectrogram(audio, sr=16000):
    """
    Menghitung spectrogram menggunakan STFT.
    """

    frequencies, times, power = signal.spectrogram(
        audio,
        fs=sr,
        window="hann",
        nperseg=512,
        noverlap=384,
        scaling="density",
        mode="psd"
    )

    power_db = 10 * np.log10(power + 1e-12)

    return frequencies, times, power_db


# ==========================================
# 3. SIDEBAR NAVIGATION
# ==========================================

st.sidebar.markdown("""
<div style="margin-bottom:30px;">
    <div style="font-size:20px;font-weight:800;color:#EDF3FA;">
        AudioLab
    </div>
    <div style="font-size:10px;letter-spacing:2px;color:#91A4BA;">
        WORKSPACE
    </div>
</div>
""", unsafe_allow_html=True)

st.sidebar.markdown(
    "<p style='color:#91A4BA;font-size:11px;"
    "letter-spacing:1.5px;font-weight:700;'>MAIN MENU</p>",
    unsafe_allow_html=True
)

page = st.sidebar.radio(
    "Navigation",
    [
        "Overview",
        "Performance Evaluation",
        "Audio Comparison",
        "Audio Testing"
    ],
    format_func=lambda x: {
        "Overview": "◈  Overview",
        "Performance Evaluation": "▥  Performance",
        "Audio Comparison": "♫  Audio Comparison",
        "Audio Testing": "⚙  Audio Testing"
    }[x],
    label_visibility="collapsed"
)

st.sidebar.markdown("---")
st.sidebar.caption("DATASET")
st.sidebar.markdown("Mozilla Common Voice")
st.sidebar.markdown("---")
st.sidebar.caption("DSP PROJECT · 2026")


# ==========================================
# 4. OVERVIEW
# ==========================================

if page == "Overview":

    st.header("Project Overview")

    st.write(
        "Dashboard ini digunakan untuk mengevaluasi dan "
        "membandingkan performa filter FIR dan IIR dalam "
        "mengurangi noise pada sinyal audio."
    )

    total_audio = df["filename"].nunique()
    total_tests = len(df)
    total_fir = len(fir_report)
    total_iir = len(iir_report)

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Audio Tested", total_audio)
    col2.metric("Total Evaluations", total_tests)
    col3.metric("FIR Processed", total_fir)
    col4.metric("IIR Processed", total_iir)

    st.divider()

    st.subheader("Experimental Configuration")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("**FIR Filter**")
        st.write("- Filter type: FIR")
        st.write("- Window: Hamming")
        st.write("- Number of taps: 101")
        st.write("- Cutoff frequency: 3400 Hz")

    with col2:
        st.markdown("**IIR Filter**")
        st.write("- Filter type: Butterworth")
        st.write("- Filter order: 4")
        st.write("- Cutoff frequency: 3400 Hz")

    st.divider()

    st.subheader("Tested SNR Levels")

    snr_counts = (
        df.groupby("target_snr_db")["filename"]
        .nunique()
        .reset_index(name="Number of Audio")
    )

    fig = px.bar(
        snr_counts,
        x="target_snr_db",
        y="Number of Audio",
        text="Number of Audio",
        labels={
            "target_snr_db": "Target SNR (dB)",
            "Number of Audio": "Number of Audio"
        },
        title="Audio Distribution by SNR Level"
    )

    st.plotly_chart(
    fig,
    use_container_width=True,
    key="overview_snr_distribution"
    )

    st.info(
        "Higher input SNR indicates that the speech signal "
        "has greater power relative to the noise."
    )


    st.divider()

    # ==========================================
    # SMART PERFORMANCE SUMMARY
    # ==========================================

    st.subheader("Smart Performance Summary")

    performance, insights = generate_performance_insights(df)

    if insights:

        col1, col2 = st.columns(2)

        with col1:
            best_snr = (
                "FIR"
                if performance.loc["FIR", "output_snr_db"]
                > performance.loc["IIR", "output_snr_db"]
                else "IIR"
            )

            st.metric(
                "Best Output SNR",
                best_snr,
                help="Filter dengan rata-rata output SNR tertinggi."
            )

        with col2:
            fastest = (
                "FIR"
                if performance.loc["FIR", "processing_time_seconds"]
                < performance.loc["IIR", "processing_time_seconds"]
                else "IIR"
            )

            st.metric(
                "Fastest Filter",
                fastest,
                help="Filter dengan rata-rata processing time terendah."
            )

        st.markdown("### Automatic Analysis")

        for insight in insights:

            st.markdown(
                f"""
                <div style="
                    background:#131F30;
                    border:1px solid #25364A;
                    border-radius:12px;
                    padding:15px 18px;
                    margin-bottom:10px;
                ">
                    <div style="
                        color:#48D6CF;
                        font-size:12px;
                        font-weight:700;
                        margin-bottom:6px;
                    ">
                        {insight['title']} · {insight['winner']} LEADS
                    </div>
                    <div style="
                        color:#EDF3FA;
                        font-size:14px;
                    ">
                        {insight['description']}
                    </div>
                </div>
                """,
                unsafe_allow_html=True
            )

    else:
        st.warning(
            "Data FIR dan IIR belum lengkap untuk menghasilkan insight."
        )

    
    st.divider()

    # ==========================================
    # SNR-BASED PERFORMANCE ANALYSIS
    # ==========================================

    st.subheader("Performance Analysis by SNR")

    snr_summary, snr_insights = generate_snr_insights(df)

    if not snr_summary.empty:

        for insight in snr_insights:

            st.markdown(f"**Input SNR: {insight['snr']:.0f} dB**")

            col1, col2 = st.columns(2)

            with col1:
                st.metric(
                    "Higher Output SNR",
                    insight["output_winner"],
                    delta=f"{insight['output_difference']:.4f} dB"
                    if insight["output_winner"] != "Equal"
                    else "Same result"
                )

            with col2:
                st.metric(
                    "Faster Processing",
                    insight["speed_winner"]
                )

            st.caption(
                f"FIR output SNR: {insight['fir_output_snr']:.4f} dB | "
                f"IIR output SNR: {insight['iir_output_snr']:.4f} dB"
            )

            st.caption(
                f"FIR RMSE: {insight['fir_rmse']:.6f} | "
                f"IIR RMSE: {insight['iir_rmse']:.6f}"
            )

            st.divider()

        st.markdown("### Detailed SNR Comparison")

        st.dataframe(
            snr_summary,
            use_container_width=True,
            hide_index=True
        )

    else:
        st.warning(
            "Belum cukup data untuk membandingkan FIR dan IIR."
        )

# ==========================================
# 5. PERFORMANCE EVALUATION
# ==========================================

elif page == "Performance Evaluation":

    st.header("Performance Evaluation")

    st.write(
        "Perbandingan performa FIR dan IIR berdasarkan "
        "hasil pengujian pada tiga tingkat SNR."
    )

    metric_options = {
        "Output SNR": "output_snr_db",
        "SNR Improvement": "snr_improvement_db",
        "MSE": "mse",
        "RMSE": "rmse",
        "Processing Time": "processing_time_seconds"
    }

    selected_metric = st.selectbox(
        "Select Evaluation Metric",
        list(metric_options.keys())
    )

    metric_column = metric_options[selected_metric]

    summary = (
        df.groupby(["target_snr_db", "filter"])[metric_column]
        .mean()
        .reset_index()
    )

    fig = px.bar(
        summary,
        x="target_snr_db",
        y=metric_column,
        color="filter",
        barmode="group",
        text_auto=".4f",
        labels={
            "target_snr_db": "Target SNR (dB)",
            metric_column: selected_metric,
            "filter": "Filter"
        },
        title=f"FIR vs IIR - {selected_metric}"
    )

    st.plotly_chart(
    fig,
    use_container_width=True,
    key="performance_metric_comparison"
    )

    st.divider()

    st.subheader("Detailed Evaluation Table")

    st.dataframe(
        summary.rename(columns={
            "target_snr_db": "Target SNR (dB)",
            "filter": "Filter",
            metric_column: selected_metric
        }),
        use_container_width=True,
        hide_index=True
    )

    st.divider()

    st.subheader("Average Performance")

    overall = (
        df.groupby("filter")[
            [
                "output_snr_db",
                "snr_improvement_db",
                "mse",
                "rmse",
                "processing_time_seconds"
            ]
        ]
        .mean()
        .reset_index()
    )

    st.dataframe(
        overall,
        use_container_width=True,
        hide_index=True
    )


# ==========================================
# 6. AUDIO COMPARISON
# ==========================================

elif page == "Audio Comparison":

    st.header("Audio Comparison")

    st.write(
        "Dengarkan perbedaan audio sebelum dan sesudah "
        "proses filtering."
    )

    snr_options = sorted(df["target_snr_db"].unique())

    selected_snr = st.selectbox(
        "Select SNR Level",
        snr_options,
        format_func=lambda x: f"{x} dB"
    )

    available_files = sorted(
        df[df["target_snr_db"] == selected_snr]["filename"].unique()
    )

    selected_file = st.selectbox(
        "Select Audio",
        available_files
    )

    # Mencari file audio berdasarkan nama
    clean_filename = re.sub(
        r"_SNR\d+dB(?=\.wav$)",
        "",
        selected_file
    )

    clean_path = CLEAN_DIR / clean_filename
    noisy_path = NOISY_DIR / selected_file

    fir_path = FIR_DIR / f"fir_{selected_file}"
    iir_path = IIR_DIR / f"iir_{selected_file}"

    audio_files = {
        "Clean Speech": clean_path,
        "Noisy Speech": noisy_path,
        "FIR Output": fir_path,
        "IIR Output": iir_path
    }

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

    st.subheader("Selected Audio Evaluation")

    selected_result = df[
        (df["filename"] == selected_file)
    ]

    st.dataframe(
        selected_result[
            [
                "filter",
                "input_snr_db",
                "output_snr_db",
                "snr_improvement_db",
                "mse",
                "rmse",
                "processing_time_seconds"
            ]
        ],
        use_container_width=True,
        hide_index=True
    )


# ==========================================
# 7. AUDIO TESTING
# ==========================================

elif page == "Audio Testing":

    st.header("Audio Testing")

    st.write(
        "Upload your own audio and test the performance "
        "of FIR and IIR filters."
    )

    uploaded_file = st.file_uploader(
        "Upload Audio File",
        type=["wav"],
        help="Upload an audio file in WAV format."
    )

    if uploaded_file is not None:

        st.divider()

        try:
            audio, original_sr = preprocess_uploaded_audio(
                uploaded_file
            )

            if len(audio) == 0:
                st.error("Audio file is empty.")
                st.stop()

            duration = len(audio) / TARGET_SR

            col1, col2, col3 = st.columns(3)

            col1.metric(
                "Original Sample Rate",
                f"{original_sr:,} Hz"
            )

            col2.metric(
                "Processing Sample Rate",
                f"{TARGET_SR:,} Hz"
            )

            col3.metric(
                "Audio Duration",
                f"{duration:.2f} sec"
            )

            st.subheader("Original Audio")

            original_bytes = audio_to_wav_bytes(audio)

            st.audio(original_bytes, format="audio/wav")

            st.divider()

            st.subheader("Filter Configuration")

            selected_filter = st.selectbox(
                "Choose Filter",
                ["Both FIR and IIR", "FIR", "IIR"]
            )

            cutoff = st.slider(
                "Cutoff Frequency (Hz)",
                min_value=1000,
                max_value=7000,
                value=3400,
                step=100
            )

            st.caption(
                "FIR: 101 taps, Hamming window | "
                "IIR: Butterworth order 4"
            )

            if st.button(
                "Process Audio",
                type="primary",
                use_container_width=True
            ):

                results = {}

                if selected_filter in ["Both FIR and IIR", "FIR"]:
                    fir_audio, fir_time = apply_fir_filter(
                        audio,
                        cutoff
                    )

                    results["FIR"] = {
                        "audio": fir_audio,
                        "time": fir_time
                    }

                if selected_filter in ["Both FIR and IIR", "IIR"]:
                    iir_audio, iir_time = apply_iir_filter(
                        audio,
                        cutoff
                    )

                    results["IIR"] = {
                        "audio": iir_audio,
                        "time": iir_time
                    }

                st.session_state["audio_test_results"] = results
                st.session_state["audio_test_filename"] = uploaded_file.name

            # Display results after processing
            if "audio_test_results" in st.session_state:

                results = st.session_state["audio_test_results"]

                st.divider()
                st.subheader("Filtering Results")

                for filter_name, result in results.items():

                    filtered_audio = result["audio"]
                    processing_time = result["time"]

                    st.markdown(f"### {filter_name} Output")

                    col1, col2 = st.columns(2)

                    col1.metric(
                        "Processing Time",
                        f"{processing_time:.6f} sec"
                    )

                    col2.metric(
                        "Output Duration",
                        f"{len(filtered_audio) / TARGET_SR:.2f} sec"
                    )

                    output_bytes = audio_to_wav_bytes(
                        filtered_audio
                    )

                    st.audio(
                        output_bytes,
                        format="audio/wav"
                    )

                    st.download_button(
                        label=f"Download {filter_name} Output",
                        data=output_bytes,
                        file_name=f"{filter_name.lower()}_output.wav",
                        mime="audio/wav",
                        key=f"download_{filter_name}"
                    )

                    # Waveform comparison
                    max_points = 5000
                    step = max(1, len(audio) // max_points)

                    time_axis = (
                        np.arange(0, len(audio), step) / TARGET_SR
                    )

                    fig = go.Figure()

                    fig.add_trace(
                        go.Scatter(
                            x=time_axis,
                            y=audio[::step],
                            name="Original",
                            line=dict(color="#48D6CF", width=1)
                        )
                    )

                    fig.add_trace(
                        go.Scatter(
                            x=time_axis,
                            y=filtered_audio[::step],
                            name=f"{filter_name} Output",
                            line=dict(color="#8B9CFF", width=1)
                        )
                    )

                    fig.update_layout(
                        title=f"Original vs {filter_name} Waveform",
                        xaxis_title="Time (seconds)",
                        yaxis_title="Amplitude",
                        template="plotly_dark",
                        height=350
                    )

                    st.plotly_chart(
                        fig,
                        use_container_width=True,
                        key=f"waveform_{filter_name.lower()}"
                    )

                    # ==========================================
                    # FREQUENCY SPECTRUM COMPARISON
                    # ==========================================

                    st.markdown(f"#### Frequency Spectrum - {filter_name}")

                    freq_original, spec_original = calculate_frequency_spectrum(
                        audio,
                        TARGET_SR
                    )

                    freq_filtered, spec_filtered = calculate_frequency_spectrum(
                        filtered_audio,
                        TARGET_SR
                    )

                    fig_spectrum = go.Figure()

                    fig_spectrum.add_trace(
                        go.Scatter(
                            x=freq_original,
                            y=spec_original,
                            name="Original",
                            line=dict(color="#48D6CF", width=1)
                        )
                    )

                    fig_spectrum.add_trace(
                        go.Scatter(
                            x=freq_filtered,
                            y=spec_filtered,
                            name=f"{filter_name} Output",
                            line=dict(color="#8B9CFF", width=1)
                        )
                    )

                    fig_spectrum.update_layout(
                        title="Original vs Filtered Frequency Spectrum",
                        xaxis_title="Frequency (Hz)",
                        yaxis_title="Magnitude (dB)",
                        xaxis=dict(range=[0, TARGET_SR / 2]),
                        template="plotly_dark",
                        height=400,
                        hovermode="x unified"
                    )

                    st.plotly_chart(
                        fig_spectrum,
                        use_container_width=True,
                        key=f"spectrum_{filter_name.lower()}"
                    )

                    # ==========================================
                    # SPECTROGRAM COMPARISON
                    # ==========================================

                    st.markdown(f"#### Spectrogram - {filter_name}")

                    spec_freq_original, spec_time_original, spec_power_original = (
                        calculate_spectrogram(audio, TARGET_SR)
                    )

                    spec_freq_filtered, spec_time_filtered, spec_power_filtered = (
                        calculate_spectrogram(filtered_audio, TARGET_SR)
                    )

                    col1, col2 = st.columns(2)

                    with col1:

                        st.markdown("**Original Audio**")

                        fig_original = go.Figure(
                            go.Heatmap(
                                x=spec_time_original,
                                y=spec_freq_original,
                                z=spec_power_original,
                                colorscale="Viridis",
                                colorbar=dict(title="dB")
                            )
                        )

                        fig_original.update_layout(
                            xaxis_title="Time (seconds)",
                            yaxis_title="Frequency (Hz)",
                            yaxis=dict(range=[0, TARGET_SR / 2]),
                            template="plotly_dark",
                            height=350
                        )

                        st.plotly_chart(
                            fig_original,
                            use_container_width=True,
                            key=f"spectrogram_original_{filter_name.lower()}"
                        )


                    with col2:

                        st.markdown(f"**{filter_name} Output**")

                        fig_filtered = go.Figure(
                            go.Heatmap(
                                x=spec_time_filtered,
                                y=spec_freq_filtered,
                                z=spec_power_filtered,
                                colorscale="Viridis",
                                colorbar=dict(title="dB")
                            )
                        )

                        fig_filtered.update_layout(
                            xaxis_title="Time (seconds)",
                            yaxis_title="Frequency (Hz)",
                            yaxis=dict(range=[0, TARGET_SR / 2]),
                            template="plotly_dark",
                            height=350
                        )

                        st.plotly_chart(
                            fig_filtered,
                            use_container_width=True,
                            key=f"spectrogram_filtered_{filter_name.lower()}"
                        )


                    st.divider()

        except Exception as error:
            st.error(f"Unable to process audio: {error}")

    else:
        st.info(
            "Upload a WAV audio file to start testing."
        )

        st.markdown(
            "**Supported input:** WAV audio, mono or stereo."
        )


# ==========================================
# 7. FOOTER
# ==========================================

st.divider()

st.caption(
    "Digital Signal Processing Project | "
    "FIR and IIR Audio Denoising"
)
