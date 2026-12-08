import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# ============================================================
# CONFIGURATION
# ============================================================
st.set_page_config(
    page_title="EEG Eye-State Intelligent Monitoring",
    page_icon="🧠",
    layout="wide"
)

ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT_DIR / "data" / "eeg-eye-state.csv"
ARTIFACTS_DIR = ROOT_DIR / "artifacts"



st.title("🧠 EEG Eye-State Intelligent Monitoring")
st.caption("Kelompok 14 | GA – PSO – LSTM – Fuzzy Mamdani")
st.info(
    "Dashboard ini menampilkan hasil eksperimen notebook. "
    "Hasil QUICK hanya untuk pemeriksaan pipeline; gunakan hasil FULL untuk laporan."
)


# =====================================
# ARTIFACT LOADER - FINAL
# =====================================

import json

def find_artifact(*filenames):
    """Mencari file berdasarkan nama aktual."""

    search_dirs = [
        ARTIFACTS_DIR,
        BASE_DIR,
        BASE_DIR / "data"
    ]

    for folder in search_dirs:
        for filename in filenames:
            path = folder / filename
            if path.is_file():
                return path

    return None


def show_json_artifact(title, *filenames):
    path = find_artifact(*filenames)

    st.subheader(title)

    if path:
        try:
            with open(path, "r", encoding="utf-8") as f:
                content = json.load(f)

            st.success(f"Artefak ditemukan: {path.name}")
            st.json(content)

        except Exception as e:
            st.error(f"Gagal membaca {path.name}: {e}")
    else:
        st.warning(
            f"File {', '.join(filenames)} tidak ditemukan."
        )


def show_csv_artifact(title, *filenames):
    path = find_artifact(*filenames)

    st.subheader(title)

    if path:
        try:
            data = pd.read_csv(path)
            st.success(f"Data ditemukan: {path.name}")
            st.dataframe(data, use_container_width=True)

        except Exception as e:
            st.error(f"Gagal membaca CSV: {e}")
    else:
        st.warning("File CSV belum ditemukan.")


def show_image_artifact(title, *filenames):
    path = find_artifact(*filenames)

    if path:
        st.subheader(title)
        st.image(str(path), use_container_width=True)
    else:
        st.info(f"Gambar {title} belum tersedia.")


# ============================================================
# HELPER FUNCTIONS
# ============================================================
@st.cache_data
def read_csv(path):
    return pd.read_csv(path)

def read_json(filename):
    path = ARTIFACTS_DIR / filename
    if path.exists():
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return None

def show_image(filename, caption=None):
    path = ARTIFACTS_DIR / filename
    if path.exists():
        st.image(str(path), caption=caption, use_container_width=True)
        return True
    return False

def show_missing(filename):
    st.warning(f"Artefak `{filename}` belum ditemukan. Jalankan cell ekspor pada notebook dan unggah file tersebut ke folder `artifacts/` di GitHub.")

def metric_cards(row, prefix=""):
    cols = st.columns(4)
    keys = [("accuracy_m", "Accuracy"), ("precision_m", "Precision"),
            ("recall_m", "Recall"), ("f1_m", "F1-Score")]
    for col, (key, label) in zip(cols, keys):
        value = row.get(key, np.nan)
        col.metric(prefix + label, f"{value:.4f}" if pd.notna(value) else "—")

def load_metrics():
    path = ARTIFACTS_DIR / "model_metrics_all.csv"
    if path.exists():
        return pd.read_csv(path)
    path = ARTIFACTS_DIR / "model_comparison.csv"
    if path.exists():
        return pd.read_csv(path)
    return None

# ============================================================
# DATASET
# ============================================================
df = None
if DATA_PATH.exists():
    try:
        df = read_csv(str(DATA_PATH))
        st.success(f"Dataset berhasil dimuat dari repository: {len(df):,} baris.")
    except Exception as exc:
        st.error(f"Dataset ditemukan tetapi gagal dibaca: {exc}")
else:
    st.warning("Dataset lokal tidak ditemukan pada `data/eeg-eye-state.csv`.")
    uploaded = st.file_uploader("Unggah dataset EEG CSV sebagai alternatif", type=["csv"])
    if uploaded is not None:
        try:
            df = pd.read_csv(uploaded)
            st.success(f"Dataset unggahan berhasil dibaca: {len(df):,} baris.")
        except Exception as exc:
            st.error(f"CSV tidak dapat dibaca: {exc}")

metrics_df = load_metrics()

# ============================================================
# NAVIGATION
# ============================================================
tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "📊 Dataset Explorer",
    "🤖 Baseline LSTM",
    "🧬 GA & PSO",
    "📈 Model Comparison",
    "🌫️ Fuzzy Mamdani",
    "🧪 Simulation"
])

# ============================================================
# TAB 1: EDA
# ============================================================
with tab1:
    st.header("Dataset Explorer (EDA)")
    if df is None:
        st.info("Dataset belum tersedia. Periksa lokasi `data/eeg-eye-state.csv`.")
    else:
        target_candidates = ["eyeDetection", "eye_state", "target", "label"]
        target = next((c for c in target_candidates if c in df.columns), df.columns[-1])
        numeric = df.select_dtypes(include="number").columns.tolist()
        features = [c for c in numeric if c != target]

        c1, c2, c3 = st.columns(3)
        c1.metric("Total sampel", f"{len(df):,}")
        c2.metric("Jumlah fitur numerik", len(features))
        c3.metric("Missing values", f"{int(df.isna().sum().sum()):,}")

        st.subheader("Preview Dataset")
        st.dataframe(df.head(10), use_container_width=True)

        if target in df.columns:
            st.subheader("Distribusi Eye-State")
            counts = df[target].value_counts(dropna=False).sort_index().rename_axis("Eye State").reset_index(name="Jumlah")
            fig = px.bar(counts, x="Eye State", y="Jumlah", color="Eye State",
                         title="Distribusi label target (0 = Open, 1 = Closed)")
            st.plotly_chart(fig, use_container_width=True)

        st.subheader("Statistik Deskriptif")
        st.dataframe(df[ numeric ].describe().T, use_container_width=True)

        if len(features) > 1:
            st.subheader("Korelasi Antar-Channel")
            corr = df[features].corr()
            fig_corr = px.imshow(corr, text_auto=".2f", aspect="auto",
                                 color_continuous_scale="RdBu_r", zmin=-1, zmax=1)
            st.plotly_chart(fig_corr, use_container_width=True)

            selected = st.selectbox("Pilih channel untuk melihat distribusi", features)
            if target in df.columns:
                fig_box = px.box(df, x=target, y=selected, color=target,
                                 title=f"Distribusi {selected} berdasarkan eye-state")
            else:
                fig_box = px.box(df, y=selected, title=f"Distribusi {selected}")
            st.plotly_chart(fig_box, use_container_width=True)

        for filename, caption in [
            ("eda_boxplot.png", "Boxplot sebelum dan sesudah preprocessing"),
            ("eda_corr.png", "Korelasi channel EEG setelah preprocessing"),
            ("eda_target.png", "Distribusi dan urutan label target")
        ]:
            if (ARTIFACTS_DIR / filename).exists():
                show_image(filename, caption)

# ============================================================
# TAB 2: BASELINE LSTM
# ============================================================
with tab2:
    st.header("Baseline LSTM — Model A")
    st.write("Arsitektur: LSTM(32) → Dropout(0.2) → Dense(16, ReLU) → Dense(1, Sigmoid)")
    if metrics_df is not None and "Model" in metrics_df.columns:
        row = metrics_df[metrics_df["Model"].astype(str).str.startswith("A ")]
        if not row.empty:
            metric_cards(row.iloc[0])
        else:
            st.info("Metrik Model A belum tersedia dalam file model_metrics_all.csv.")
    else:
        show_missing("model_metrics_all.csv")

    cm_file = "confusion_matrix_A.png"
    if not show_image(cm_file, "Confusion Matrix Baseline LSTM (Model A)"):
        show_missing(cm_file)

    if (ARTIFACTS_DIR / "model_A_runs.csv").exists():
        st.subheader("Hasil setiap run Model A")
        st.dataframe(read_csv(str(ARTIFACTS_DIR / "model_A_runs.csv")), use_container_width=True)
    else:
        show_missing("model_A_runs.csv")

# ============================================================
# TAB 3: GA & PSO
# ============================================================
with tab3:
    st.header("Optimasi Genetic Algorithm dan Particle Swarm Optimization")
    ga = read_json("ga_summary.json")
    pso_c = read_json("pso_C_summary.json")
    pso_d = read_json("pso_D_summary.json")

    left, right = st.columns(2)
    with left:
        st.subheader("Model B — GA + LSTM")
        if ga:
            st.metric("Fitness GA terbaik", f"{ga.get('best_fitness', float('nan')):.4f}")
            st.write("Channel terpilih:", ", ".join(ga.get("selected_channels", [])) or "Tidak tersedia")
            st.write("Frekuensi pemilihan channel:")
            freq = ga.get("selection_frequency", {})
            if freq:
                freq_df = pd.DataFrame({"Channel": list(freq.keys()), "Frekuensi": list(freq.values())})
                st.plotly_chart(px.bar(freq_df, x="Channel", y="Frekuensi"), use_container_width=True)
        else:
            show_missing("ga_summary.json")
        if not show_image("ga_convergence.png", "Konvergensi Genetic Algorithm"):
            show_missing("ga_convergence.png")

    with right:
        st.subheader("Model C — PSO + LSTM")
        if pso_c:
            st.metric("Fitness PSO-C terbaik", f"{pso_c.get('best_fitness', float('nan')):.4f}")
            st.json(pso_c.get("best_params", {}))
        else:
            show_missing("pso_C_summary.json")
        if not show_image("pso_convergence_C.png", "Konvergensi PSO Model C"):
            show_missing("pso_convergence_C.png")

    st.divider()
    st.subheader("Model D — GA + PSO + LSTM")
    if pso_d:
        st.metric("Fitness PSO-D terbaik", f"{pso_d.get('best_fitness', float('nan')):.4f}")
        st.json(pso_d.get("best_params", {}))
        st.write("Channel hasil seleksi GA:", ", ".join(pso_d.get("selected_channels", [])))
    else:
        show_missing("pso_D_summary.json")
    if not show_image("pso_convergence_D.png", "Konvergensi PSO Model D"):
        show_missing("pso_convergence_D.png")
    if (ARTIFACTS_DIR / "ga_runs_table.csv").exists():
        st.subheader("Ringkasan run GA")
        st.dataframe(read_csv(str(ARTIFACTS_DIR / "ga_runs_table.csv")), use_container_width=True)
    if (ARTIFACTS_DIR / "pso_runs_table_D.csv").exists():
        st.subheader("Ringkasan run PSO Model D")
        st.dataframe(read_csv(str(ARTIFACTS_DIR / "pso_runs_table_D.csv")), use_container_width=True)

# ============================================================
# TAB 4: COMPARISON
# ============================================================
with tab4:
    st.header("Perbandingan Performa Model")
    if metrics_df is None:
        show_missing("model_metrics_all.csv")
    else:
        display_cols = [c for c in ["Model", "accuracy", "precision", "recall", "f1"] if c in metrics_df.columns]
        if display_cols:
            st.dataframe(metrics_df[display_cols], use_container_width=True)
        plot_df = metrics_df.copy()
        for col in ["accuracy_m", "precision_m", "recall_m", "f1_m"]:
            if col not in plot_df.columns:
                plot_df[col] = np.nan
        plot_df = plot_df[plot_df["Model"].astype(str).str.startswith(("A ", "B ", "C ", "D "))]
        if not plot_df.empty:
            long_df = plot_df.melt(id_vars="Model",
                                   value_vars=["accuracy_m", "precision_m", "recall_m", "f1_m"],
                                   var_name="Metric", value_name="Score")
            long_df["Metric"] = long_df["Metric"].str.replace("_m", "", regex=False).str.upper()
            fig = px.bar(long_df, x="Model", y="Score", color="Metric", barmode="group",
                         title="Perbandingan metrik test Model A–D", range_y=[0, 1])
            st.plotly_chart(fig, use_container_width=True)
        st.caption(
            "Catatan metodologis: pada notebook sumber, baris Model E pada model_comparison.csv "
            "disalin dari metrik Model D. Karena Fuzzy Mamdani mengubah keluaran menjadi status "
            "linguistik, baris tersebut bukan evaluasi klasifikasi independen Model E. "
            "Dashboard membatasi grafik metrik kuantitatif pada Model A–D."
        )
    if not show_image("model_comparison.png", "Grafik F1-score Model A–D"):
        st.info("Grafik perbandingan statis belum tersedia.")

# ============================================================
# TAB 5: FUZZY
# ============================================================
with tab5:
    st.header("Fuzzy Inference System — Mamdani")
    st.warning("Indikasi berbasis sinyal eksperimen, bukan diagnosis medis.")
    fuzzy = read_json("model_E_fuzzy.json")
    if fuzzy:
        a, b = st.columns(2)
        a.metric("Rata-rata fuzzy score", f"{fuzzy.get('mean_score', float('nan')):.2f} / 100")
        b.metric("Rolling window", f"{fuzzy.get('rolling_window', '—')} sampel")
        st.subheader("Distribusi status fuzzy pada data test")
        dist = fuzzy.get("state_distribution", {})
        if dist:
            dist_df = pd.DataFrame({"Status": list(dist.keys()), "Jumlah": list(dist.values())})
            st.plotly_chart(px.bar(dist_df, x="Status", y="Jumlah", color="Status"), use_container_width=True)
        st.write("Rasio label closed aktual per status:")
        st.json(fuzzy.get("true_closed_ratio_per_state", {}))
    else:
        show_missing("model_E_fuzzy.json")

    if not show_image("fuzzy_membership.png", "Fungsi keanggotaan input dan output Fuzzy"):
        show_missing("fuzzy_membership.png")
    if not show_image("fuzzy_timeline.png", "Timeline sinyal dan fuzzy score pada data test"):
        show_missing("fuzzy_timeline.png")

    rules = read_json("fuzzy_rules.json")
    if rules:
        st.subheader("Aturan Fuzzy Mamdani")
        st.dataframe(pd.DataFrame(rules), use_container_width=True)
    else:
        show_missing("fuzzy_rules.json")

# ============================================================
# TAB 6: SIMULATION
# ============================================================
with tab6:
    st.header("Simulasi Fuzzy Eye-State")
    st.write("Masukkan dua input pada rentang 0–1 untuk menjalankan aturan Fuzzy Mamdani yang sama dengan notebook.")
    p_closed = st.slider("Probabilitas eye-closed (p_closed)", 0.0, 1.0, 0.50, 0.01)
    closed_ratio = st.slider("Rasio prediksi closed pada rolling window", 0.0, 1.0, 0.50, 0.01)

    def trap_mf(x, a, b, c, d):
        left = (x-a)/(b-a) if b > a else (1.0 if x >= a else 0.0)
        right = (d-x)/(d-c) if d > c else (1.0 if x <= d else 0.0)
        return float(np.clip(min(left, right), 0.0, 1.0))

    def tri_mf(x, a, b, c):
        return trap_mf(x, a, b, b, c)

    def fuzzy_sim(p, r):
        in_mf = {
            "Low": lambda x: trap_mf(x, 0, 0, .3, .5),
            "Medium": lambda x: tri_mf(x, .3, .5, .7),
            "High": lambda x: trap_mf(x, .5, .7, 1, 1)
        }
        U = np.linspace(0, 100, 501)
        out_mf = {
            "Awake": np.array([trap_mf(x, 0, 0, 20, 40) for x in U]),
            "Transition": np.array([tri_mf(x, 30, 50, 70) for x in U]),
            "Drowsiness Indication": np.array([trap_mf(x, 60, 80, 100, 100) for x in U])
        }
        rules = [
            ("Low","Low","Awake"), ("Low","Medium","Awake"), ("Low","High","Transition"),
            ("Medium","Low","Awake"), ("Medium","Medium","Transition"), ("Medium","High","Drowsiness Indication"),
            ("High","Low","Transition"), ("High","Medium","Drowsiness Indication"), ("High","High","Drowsiness Indication")
        ]
        strengths = {name: 0.0 for name in out_mf}
        for a, b, output in rules:
            strengths[output] = max(strengths[output], min(in_mf[a](p), in_mf[b](r)))
        agg = np.zeros_like(U)
        for name in out_mf:
            agg = np.maximum(agg, np.minimum(strengths[name], out_mf[name]))
        area = agg.sum()
        score = float((agg * U).sum() / area) if area > 1e-9 else 50.0
        membership = {name: float(np.interp(score, U, mf)) for name, mf in out_mf.items()}
        state = max(membership, key=membership.get)
        return score, state, membership

    score, state, memberships = fuzzy_sim(p_closed, closed_ratio)
    c1, c2 = st.columns(2)
    c1.metric("Fuzzy score", f"{score:.2f} / 100")
    c2.metric("Hasil inferensi", state)
    st.write("Derajat keanggotaan output:")
    st.json(memberships)
    st.caption("Simulasi ini menjalankan aturan Fuzzy Mamdani dari notebook; bukan prediksi klinis atau diagnosis kantuk.")

# ============================================================
# FOOTER
# ============================================================
st.divider()
st.caption("EEG Eye-State Intelligent Monitoring | Kelompok 14")
