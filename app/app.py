
import streamlit as st
import pandas as pd
import plotly.express as px
from pathlib import Path

# =====================================
# KONFIGURASI
# =====================================

st.set_page_config(
    page_title="EEG Eye-State Monitoring",
    page_icon="🧠",
    layout="wide"
)

BASE_DIR = Path(__file__).parent
DATA_PATH = BASE_DIR / "data" / "eeg-eye-state.csv"
ARTIFACTS_DIR = BASE_DIR / "artifacts"

# =====================================
# JUDUL DASHBOARD
# =====================================

st.title("🧠 EEG Eye-State Intelligent Monitoring")
st.subheader(
    "Kerangka Awal Dashboard (Progres Minggu 12 — Kelompok 14)"
)

st.info(
    "Status: Tahap EDA, Preprocessing Anti-Leakage, "
    "dan Baseline LSTM (Model A)."
)

# =====================================
# MEMBACA DATASET
# =====================================

@st.cache_data
def load_data(file):
    return pd.read_csv(file)

df = None

if DATA_PATH.exists():
    df = load_data(DATA_PATH)
else:
    st.warning(
        "Dataset belum ditemukan. Silakan unggah file EEG CSV."
    )

    uploaded_file = st.file_uploader(
        "Upload Dataset EEG",
        type=["csv"]
    )

    if uploaded_file is not None:
        df = load_data(uploaded_file)

# =====================================
# TAB DASHBOARD
# =====================================

tab1, tab2, tab3 = st.tabs([
    "📊 Dataset Explorer (EDA)",
    "🤖 Baseline Model (Model A)",
    "🔮 Simulasi & Fuzzy (Tahap Lanjut)"
])

# =====================================
# TAB 1: DATASET EXPLORER
# =====================================

with tab1:

    st.header("Ringkasan Dataset & EDA")

    if df is not None:

        # Menentukan kolom target
        target = (
            "eyeDetection"
            if "eyeDetection" in df.columns
            else df.columns[-1]
        )

        features = df.select_dtypes(
            include="number"
        ).columns.drop(target, errors="ignore")

        # Ringkasan dataset
        col1, col2, col3 = st.columns(3)

        col1.metric("Total Data", f"{len(df):,}")
        col2.metric("Jumlah Channel", len(features))
        col3.metric("Jumlah Fitur", len(features))

        st.divider()

        # Preview dataset
        st.subheader("Preview Dataset")

        st.dataframe(
            df.head(10),
            use_container_width=True
        )

        # Distribusi target
        st.subheader("Distribusi Eye-State")

        distribution = (
            df[target]
            .value_counts()
            .reset_index()
        )

        distribution.columns = ["Eye State", "Jumlah"]

        fig_target = px.bar(
            distribution,
            x="Eye State",
            y="Jumlah",
            color="Eye State",
            title="Distribusi Kondisi Mata"
        )

        st.plotly_chart(
            fig_target,
            use_container_width=True
        )

        # Statistik deskriptif
        st.subheader("Statistik Deskriptif")

        st.dataframe(
            df.describe().T,
            use_container_width=True
        )

        # Korelasi
        st.subheader("Korelasi Antar Channel EEG")

        correlation = df[features].corr()

        fig_corr = px.imshow(
            correlation,
            text_auto=".2f",
            aspect="auto",
            color_continuous_scale="RdBu_r",
            title="Heatmap Korelasi EEG"
        )

        st.plotly_chart(
            fig_corr,
            use_container_width=True
        )

        # Boxplot
        st.subheader("Distribusi Sinyal EEG")

        selected_channel = st.selectbox(
            "Pilih Channel EEG",
            list(features)
        )

        fig_box = px.box(
            df,
            x=target,
            y=selected_channel,
            color=target,
            title=f"Boxplot {selected_channel}"
        )

        st.plotly_chart(
            fig_box,
            use_container_width=True
        )

    else:
        st.info("Belum ada dataset yang dimuat.")

# =====================================
# TAB 2: BASELINE MODEL
# =====================================

with tab2:

    st.header("Evaluasi Baseline LSTM (Model A)")

    st.write(
        "Arsitektur: LSTM(32) → Dropout(0.2) "
        "→ Dense(16, ReLU) → Dense(1, Sigmoid)"
    )

    metrics_path = ARTIFACTS_DIR / "model_metrics.csv"

    if metrics_path.exists():

        metrics = pd.read_csv(metrics_path)

        st.subheader("Hasil Evaluasi Model")

        st.dataframe(
            metrics,
            use_container_width=True
        )

    else:
        st.warning(
            "File model_metrics.csv belum tersedia. "
            "Hasil evaluasi LSTM belum dapat ditampilkan."
        )

    # Confusion matrix
    cm_path = ARTIFACTS_DIR / "confusion_matrix.png"

    if cm_path.exists():

        st.subheader("Confusion Matrix")

        st.image(
            str(cm_path),
            use_container_width=True
        )

# =====================================
# TAB 3: SIMULASI & FUZZY
# =====================================

with tab3:

    st.header("Simulasi & Fuzzy Inference System")

    st.warning(
        "Modul optimasi GA, PSO, dan Fuzzy Inference "
        "System akan diintegrasikan pada Minggu 13–15."
    )

    st.info(
        "Bagian ini akan menampilkan hasil prediksi "
        "Eye-State dan sistem pengambilan keputusan."
    )
