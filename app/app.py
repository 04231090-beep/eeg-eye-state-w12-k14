
import streamlit as st
import pandas as pd
import plotly.express as px
from pathlib import Path

# =============================================
# 1. KONFIGURASI DASHBOARD
# =============================================

st.set_page_config(
    page_title="EEG Eye-State Monitoring",
    page_icon="🧠",
    layout="wide"
)

# Lokasi root repository GitHub
BASE_DIR = Path(__file__).resolve().parent.parent

# Lokasi dataset dan artifacts
DATA_PATH = BASE_DIR / "data" / "eeg-eye-state.csv"
ARTIFACTS_DIR = BASE_DIR / "artifacts"

# =============================================
# 2. JUDUL DASHBOARD
# =============================================

st.title("🧠 EEG Eye-State Intelligent Monitoring")

st.subheader(
    "Kerangka Awal Dashboard (Progres Minggu 12 — Kelompok 14)"
)

st.info(
    "Status: Tahap EDA, Preprocessing Anti-Leakage, "
    "dan Baseline LSTM (Model A)."
)

# =============================================
# 3. MEMBACA DATASET EEG
# =============================================

@st.cache_data
def load_data(file_path):
    data = pd.read_csv(file_path)
    data.columns = data.columns.str.strip()
    return data

df = None

if DATA_PATH.exists():

    try:
        df = load_data(str(DATA_PATH))
        st.success("Dataset EEG berhasil dimuat dari GitHub!")

    except Exception as e:
        st.error(f"Gagal membaca dataset: {e}")

else:

    st.error("Dataset EEG tidak ditemukan!")

    st.write("Lokasi yang dicari:")
    st.code(str(DATA_PATH))

    st.write("Isi folder repository:")

    if BASE_DIR.exists():
        st.write([p.name for p in BASE_DIR.iterdir()])

    uploaded_file = st.file_uploader(
        "Upload Dataset EEG secara manual",
        type=["csv"]
    )

    if uploaded_file is not None:
        try:
            df = pd.read_csv(uploaded_file)
            df.columns = df.columns.str.strip()
            st.success("Dataset berhasil diunggah!")
        except Exception as e:
            st.error(f"Gagal membaca file: {e}")

# =============================================
# 4. TAB DASHBOARD
# =============================================

tab1, tab2, tab3 = st.tabs([
    "📊 Dataset Explorer (EDA)",
    "🤖 Baseline Model (Model A)",
    "🔮 Simulasi & Fuzzy (Tahap Lanjut)"
])

# =============================================
# TAB 1: DATASET EXPLORER
# =============================================

with tab1:

    st.header("Ringkasan Dataset & EDA")

    if df is not None:

        # Menentukan kolom target
        target_candidates = [
            "class",
            "eyeDetection",
            "eye_state",
            "target"
        ]

        target = next(
            (
                col for col in df.columns
                if col.lower() in [
                    name.lower()
                    for name in target_candidates
                ]
            ),
            df.columns[-1]
        )

        # Memilih fitur numerik selain target
        features = [
            col for col in df.select_dtypes(
                include="number"
            ).columns
            if col != target
        ]

        # Memastikan fitur dan target tersedia
        if len(features) == 0:
            st.error("Tidak ditemukan kolom numerik EEG.")

        else:

            # ---------------------------------
            # RINGKASAN DATASET
            # ---------------------------------

            col1, col2, col3 = st.columns(3)

            col1.metric(
                "Total Data",
                f"{len(df):,}"
            )

            col2.metric(
                "Jumlah Channel EEG",
                len(features)
            )

            col3.metric(
                "Jumlah Target",
                df[target].nunique()
            )

            st.divider()

            # ---------------------------------
            # PREVIEW DATASET
            # ---------------------------------

            st.subheader("Preview Dataset")

            st.dataframe(
                df.head(10),
                use_container_width=True
            )

            st.caption(
                f"Kolom target yang digunakan: {target}"
            )

            # ---------------------------------
            # DISTRIBUSI EYE STATE
            # ---------------------------------

            st.subheader("Distribusi Eye-State")

            distribution = (
                df[target]
                .value_counts()
                .sort_index()
                .reset_index()
            )

            distribution.columns = [
                "Eye State",
                "Jumlah"
            ]

            fig_target = px.bar(
                distribution,
                x="Eye State",
                y="Jumlah",
                color="Eye State",
                text="Jumlah",
                title="Distribusi Kondisi Mata",
                labels={
                    "Eye State": "Kondisi Mata",
                    "Jumlah": "Jumlah Data"
                }
            )

            st.plotly_chart(
                fig_target,
                use_container_width=True
            )

            # ---------------------------------
            # STATISTIK DESKRIPTIF
            # ---------------------------------

            st.subheader("Statistik Deskriptif")

            st.dataframe(
                df[features].describe().T,
                use_container_width=True
            )

            # ---------------------------------
            # KORELASI CHANNEL EEG
            # ---------------------------------

            st.subheader("Korelasi Antar Channel EEG")

            correlation = df[features].corr()

            fig_corr = px.imshow(
                correlation,
                text_auto=".2f",
                aspect="auto",
                color_continuous_scale="RdBu_r",
                title="Heatmap Korelasi 14 Channel EEG"
            )

            st.plotly_chart(
                fig_corr,
                use_container_width=True
            )

            # ---------------------------------
            # BOXPLOT CHANNEL EEG
            # ---------------------------------

            st.subheader("Distribusi Sinyal EEG")

            selected_channel = st.selectbox(
                "Pilih Channel EEG",
                features
            )

            fig_box = px.box(
                df,
                x=target,
                y=selected_channel,
                color=target,
                title=f"Distribusi {selected_channel}"
            )

            st.plotly_chart(
                fig_box,
                use_container_width=True
            )

            # ---------------------------------
            # INFORMASI DATASET
            # ---------------------------------

            with st.expander("Informasi Lengkap Dataset"):

                st.write("Jumlah baris:", len(df))
                st.write("Jumlah kolom:", len(df.columns))
                st.write("Kolom target:", target)
                st.write("Daftar channel:", features)

                st.write(
                    "Jumlah missing values:",
                    int(df.isnull().sum().sum())
                )

    else:

        st.warning(
            "Belum ada dataset yang dimuat. "
            "Periksa lokasi file CSV di repository GitHub."
        )

# =============================================
# TAB 2: BASELINE MODEL
# =============================================

with tab2:

    st.header("Evaluasi Baseline LSTM (Model A)")

    st.write(
        "Arsitektur: LSTM(32) → Dropout(0.2) "
        "→ Dense(16, ReLU) → Dense(1, Sigmoid)"
    )

    st.divider()

    metrics_path = ARTIFACTS_DIR / "model_metrics.csv"

    if metrics_path.exists():

        try:

            metrics = pd.read_csv(metrics_path)

            st.subheader("Hasil Evaluasi Model")

            st.dataframe(
                metrics,
                use_container_width=True
            )

        except Exception as e:

            st.error(f"Gagal membaca metrik model: {e}")

    else:

        st.warning(
            "File model_metrics.csv belum tersedia "
            "di folder artifacts."
        )

    # Confusion Matrix

    cm_path = ARTIFACTS_DIR / "confusion_matrix.png"

    if cm_path.exists():

        st.subheader("Confusion Matrix")

        st.image(
            str(cm_path),
            use_container_width=True
        )

    else:

        st.info(
            "Confusion matrix belum tersedia."
        )

# =============================================
# TAB 3: SIMULASI & FUZZY
# =============================================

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

    st.write(
        "Pengembangan modul simulasi dilakukan "
        "setelah baseline LSTM selesai dievaluasi."
    )

# =============================================
# 5. FOOTER
# =============================================

st.divider()

st.caption(
    "EEG Eye-State Intelligent Monitoring | "
    "Kelompok 14 | Progres Minggu 12"
)
