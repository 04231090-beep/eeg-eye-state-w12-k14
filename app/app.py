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

# Folder pencarian artefak. Aplikasi akan mencari di folder tempat app.py berada
# dan satu tingkat di atasnya, pada sub-folder artifacts/, data/, atau folder itu sendiri.
HERE = Path(__file__).resolve().parent
SEARCH_DIRS = []
for _root in (HERE, HERE.parent):
    for _d in (_root / "artifacts", _root / "data", _root):
        if _d.is_dir() and _d not in SEARCH_DIRS:
            SEARCH_DIRS.append(_d)

DATASET_NAMES = ("eeg-eye-state.csv", "eeg_eye_state.csv")

DEFAULT_CHANNELS = ["AF3", "F7", "F3", "FC5", "T7", "P7", "O1",
                    "O2", "P8", "T8", "FC6", "F4", "F8", "AF4"]

# Aturan Fuzzy Mamdani (dipakai oleh tabel aturan dan simulasi)
RULES = [
    ("Low", "Low", "Awake"), ("Low", "Medium", "Awake"), ("Low", "High", "Transition"),
    ("Medium", "Low", "Awake"), ("Medium", "Medium", "Transition"),
    ("Medium", "High", "Drowsiness Indication"),
    ("High", "Low", "Transition"), ("High", "Medium", "Drowsiness Indication"),
    ("High", "High", "Drowsiness Indication"),
]

METRIC_RENAME = {
    "Accuracy": "accuracy_m", "Precision": "precision_m",
    "Recall": "recall_m", "F1-Score": "f1_m",
    "Accuracy Std": "accuracy_s", "Precision Std": "precision_s",
    "Recall Std": "recall_s", "F1-Score Std": "f1_s",
}

st.title("🧠 EEG Eye-State Intelligent Monitoring")
st.caption("Kelompok 14 | GA – PSO – LSTM – Fuzzy Mamdani")
st.info(
    "Dashboard ini menampilkan hasil eksperimen notebook. "
    "Hasil QUICK hanya untuk pemeriksaan pipeline; gunakan hasil FULL untuk laporan."
)


# ============================================================
# HELPER FUNCTIONS
# ============================================================
def find_artifact(*filenames):
    """Cari file (urut sesuai prioritas nama) di semua folder pencarian."""
    for filename in filenames:
        for folder in SEARCH_DIRS:
            path = folder / filename
            if path.is_file():
                return path
    return None


def glob_artifacts(pattern):
    """Ambil semua file yang cocok dengan pola dari folder pertama yang punya hasil."""
    for folder in SEARCH_DIRS:
        found = sorted(folder.glob(pattern))
        if found:
            return found
    return []


@st.cache_data
def read_csv(path):
    return pd.read_csv(path)


@st.cache_data
def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def read_json(*filenames):
    path = find_artifact(*filenames)
    if path is None:
        return None
    try:
        return load_json(str(path))
    except Exception as exc:
        st.error(f"Gagal membaca {path.name}: {exc}")
        return None


def read_csv_artifact(*filenames):
    path = find_artifact(*filenames)
    if path is None:
        return None
    try:
        return read_csv(str(path))
    except Exception as exc:
        st.error(f"Gagal membaca {path.name}: {exc}")
        return None


def show_image(filename, caption=None):
    path = find_artifact(filename)
    if path:
        st.image(str(path), caption=caption, use_container_width=True)
        return True
    return False


def show_missing(filename):
    st.warning(
        f"Artefak `{filename}` belum ditemukan. Jalankan cell ekspor pada notebook "
        "dan unggah file tersebut ke folder `artifacts/` di GitHub."
    )


def metric_cards(row, prefix=""):
    cols = st.columns(4)
    keys = [("accuracy_m", "Accuracy"), ("precision_m", "Precision"),
            ("recall_m", "Recall"), ("f1_m", "F1-Score")]
    for col, (key, label) in zip(cols, keys):
        value = row.get(key, np.nan)
        col.metric(prefix + label, f"{value:.4f}" if pd.notna(value) else "—")


def load_metrics():
    """Baca tabel metrik dan samakan nama kolomnya menjadi *_m dan *_s."""
    for name in ("model_metrics_all.csv", "model_comparison.csv"):
        data = read_csv_artifact(name)
        if data is not None:
            data = data.rename(columns=METRIC_RENAME)
            if "accuracy_m" in data.columns:
                return data
    return None


def confusion_fig(cm, title):
    fig = px.imshow(
        np.array(cm), text_auto=True, aspect="auto",
        x=["Pred Open (0)", "Pred Closed (1)"],
        y=["Aktual Open (0)", "Aktual Closed (1)"],
        color_continuous_scale="Blues", title=title,
    )
    fig.update_layout(coloraxis_showscale=False)
    return fig


def history_figs(history, title):
    """Kurva accuracy dan loss dari history training."""
    epochs = list(range(1, len(history.get("loss", [])) + 1))
    figs = []
    for key, label in (("accuracy", "Accuracy"), ("loss", "Loss")):
        fig = go.Figure()
        fig.add_scatter(x=epochs, y=history.get(key, []), mode="lines+markers", name="Train")
        fig.add_scatter(x=epochs, y=history.get(f"val_{key}", []), mode="lines+markers", name="Validasi")
        fig.update_layout(title=f"{label} — {title}", xaxis_title="Epoch", yaxis_title=label)
        figs.append(fig)
    return figs


def build_ga_summary():
    """Susun ringkasan GA dari ga_run_*.json (jika ga_summary.json tidak ada)."""
    run_files = glob_artifacts("ga_run_*.json")
    runs = [load_json(str(p)) for p in run_files]
    if not runs:
        return None
    prep = read_json("preprocessor.json") or {}
    feats = prep.get("features_all", DEFAULT_CHANNELS)
    best = max(runs, key=lambda r: r.get("best_fitness", -1))
    freq = {f: 0 for f in feats}
    for run in runs:
        for f, bit in zip(feats, run.get("best_chromosome", [])):
            freq[f] += int(bit)
    selected = [f for f, bit in zip(feats, best.get("best_chromosome", [])) if bit]
    return {
        "best_fitness": best.get("best_fitness", float("nan")),
        "selected_channels": selected,
        "selection_frequency": freq,
        "n_runs": len(runs),
        "params": best.get("params", {}),
        "history": best.get("history", []),
    }


def build_pso_summary(tag):
    """Susun ringkasan PSO dari pso_<tag>_run_*.json (jika *_summary.json tidak ada)."""
    run_files = glob_artifacts(f"pso_{tag}_run_*.json")
    runs = [load_json(str(p)) for p in run_files]
    if not runs:
        return None
    best = max(runs, key=lambda r: r.get("best_fitness", -1))
    return {
        "best_fitness": best.get("best_fitness", float("nan")),
        "best_params": best.get("best_params", {}),
        "swarm_params": best.get("swarm_params", {}),
        "search_space": best.get("search_space", {}),
        "history": best.get("history", []),
        "n_runs": len(runs),
        "runs_table": pd.DataFrame([
            {"run": i + 1, "seed": r.get("seed"), "fitness": r.get("best_fitness"),
             **r.get("best_params", {})}
            for i, r in enumerate(runs)
        ]),
    }


# ============================================================
# DATASET
# ============================================================
DATA_PATH = find_artifact(*DATASET_NAMES)
df = None
if DATA_PATH is not None:
    try:
        df = read_csv(str(DATA_PATH))
        st.success(f"Dataset berhasil dimuat dari `{DATA_PATH.name}`: {len(df):,} baris.")
    except Exception as exc:
        st.error(f"Dataset ditemukan tetapi gagal dibaca: {exc}")
else:
    st.warning("Dataset lokal tidak ditemukan (`eeg-eye-state.csv` / `eeg_eye_state.csv`).")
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
        st.info("Dataset belum tersedia. Periksa lokasi file dataset.")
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

        with st.expander("Lihat seluruh dataset"):
            st.dataframe(df, use_container_width=True, height=500)

        if target in df.columns:
            st.subheader("Distribusi Eye-State")
            counts = (df[target].value_counts(dropna=False).sort_index()
                      .rename_axis("Eye State").reset_index(name="Jumlah"))
            counts["Eye State"] = counts["Eye State"].astype(str)
            fig = px.bar(counts, x="Eye State", y="Jumlah", color="Eye State",
                         title="Distribusi label target (0 = Open, 1 = Closed)")
            st.plotly_chart(fig, use_container_width=True)

        st.subheader("Statistik Deskriptif")
        st.dataframe(df[numeric].describe().T, use_container_width=True)

        if len(features) > 1:
            st.subheader("Korelasi Antar-Channel")
            corr = df[features].corr()
            fig_corr = px.imshow(corr, text_auto=".2f", aspect="auto",
                                 color_continuous_scale="RdBu_r", zmin=-1, zmax=1)
            st.plotly_chart(fig_corr, use_container_width=True)

            selected = st.selectbox("Pilih channel untuk melihat distribusi", features)
            if target in df.columns:
                box_df = df[[target, selected]].copy()
                box_df[target] = box_df[target].astype(str)
                fig_box = px.box(box_df, x=target, y=selected, color=target,
                                 title=f"Distribusi {selected} berdasarkan eye-state")
            else:
                fig_box = px.box(df, y=selected, title=f"Distribusi {selected}")
            st.plotly_chart(fig_box, use_container_width=True)

    # Artefak EDA dari notebook (tampil walaupun dataset tidak ada)
    st.subheader("Hasil EDA dari Notebook")
    any_img = False
    for filename, caption in [
        ("eda_boxplot.png", "Boxplot sebelum dan sesudah preprocessing"),
        ("eda_corr.png", "Korelasi channel EEG setelah preprocessing"),
        ("eda_target.png", "Distribusi dan urutan label target")
    ]:
        any_img |= show_image(filename, caption)
    if not any_img:
        st.info("Gambar EDA belum tersedia.")

    eda_stats = read_csv_artifact("eda_stats.csv")
    if eda_stats is not None:
        with st.expander("Statistik deskriptif dari notebook (eda_stats.csv)"):
            st.dataframe(eda_stats.rename(columns={eda_stats.columns[0]: "channel"}),
                         use_container_width=True)

    prep = read_json("preprocessor.json")
    if prep:
        with st.expander("Parameter preprocessing (batas outlier, mean, std per channel)"):
            prep_df = pd.DataFrame({k: v for k, v in prep.items() if k != "features_all"},
                                   index=prep.get("features_all"))
            st.dataframe(prep_df, use_container_width=True)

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
            st.info("Metrik Model A belum tersedia pada tabel metrik.")
    else:
        show_missing("model_metrics_all.csv")

    left, right = st.columns(2)
    with left:
        if not show_image("confusion_matrix_A.png", "Confusion Matrix Baseline LSTM (Model A)"):
            show_missing("confusion_matrix_A.png")
    with right:
        runs_a = read_json("model_A_baseline.json", "a_baseline_lstm.json")
        if runs_a:
            st.plotly_chart(confusion_fig(runs_a[0]["confusion_matrix"], "Confusion Matrix (interaktif)"),
                            use_container_width=True)

    if runs_a and runs_a[0].get("history"):
        st.subheader("Kurva Training Model A")
        c1, c2 = st.columns(2)
        f_acc, f_loss = history_figs(runs_a[0]["history"], "Model A")
        c1.plotly_chart(f_acc, use_container_width=True)
        c2.plotly_chart(f_loss, use_container_width=True)
    elif not runs_a:
        show_missing("model_A_baseline.json")

    runs_a_csv = read_csv_artifact("model_A_runs.csv")
    if runs_a_csv is not None:
        st.subheader("Hasil setiap run Model A")
        st.dataframe(runs_a_csv, use_container_width=True)
    else:
        show_missing("model_A_runs.csv")

# ============================================================
# TAB 3: GA & PSO
# ============================================================
with tab3:
    st.header("Optimasi Genetic Algorithm dan Particle Swarm Optimization")
    ga = read_json("ga_summary.json") or build_ga_summary()
    pso_c = read_json("pso_C_summary.json") or build_pso_summary("C")
    pso_d = read_json("pso_D_summary.json") or build_pso_summary("D")
    final_cfg = read_json("final_config.json") or {}

    left, right = st.columns(2)
    with left:
        st.subheader("Model B — GA + LSTM")
        if ga:
            st.metric("Fitness GA terbaik", f"{ga.get('best_fitness', float('nan')):.4f}")
            st.write("Channel terpilih:", ", ".join(ga.get("selected_channels", [])) or "Tidak tersedia")
            freq = ga.get("selection_frequency", {})
            if freq:
                st.write("Frekuensi pemilihan channel:")
                freq_df = pd.DataFrame({"Channel": list(freq.keys()), "Frekuensi": list(freq.values())})
                st.plotly_chart(px.bar(freq_df, x="Channel", y="Frekuensi"), use_container_width=True)
            if ga.get("params"):
                with st.expander("Parameter GA"):
                    st.json(ga["params"])
        else:
            show_missing("ga_run_0.json")
        if not show_image("ga_convergence.png", "Konvergensi Genetic Algorithm"):
            show_missing("ga_convergence.png")

    with right:
        st.subheader("Model C — PSO + LSTM")
        if pso_c:
            st.metric("Fitness PSO-C terbaik", f"{pso_c.get('best_fitness', float('nan')):.4f}")
            st.write("Hyperparameter terbaik:")
            st.json(pso_c.get("best_params", {}))
            if pso_c.get("swarm_params"):
                with st.expander("Parameter PSO dan ruang pencarian"):
                    st.json({"swarm_params": pso_c["swarm_params"],
                             "search_space": pso_c.get("search_space", {})})
        else:
            show_missing("pso_C_run_0.json")
        if not show_image("pso_convergence_C.png", "Konvergensi PSO Model C"):
            show_missing("pso_convergence_C.png")

    st.divider()
    st.subheader("Model D — GA + PSO + LSTM")
    if pso_d:
        st.metric("Fitness PSO-D terbaik", f"{pso_d.get('best_fitness', float('nan')):.4f}")
        st.write("Hyperparameter terbaik:")
        st.json(pso_d.get("best_params", {}))
        channels_d = pso_d.get("selected_channels") or final_cfg.get("features", [])
        if channels_d:
            st.write("Channel hasil seleksi GA:", ", ".join(channels_d))
    else:
        show_missing("pso_D_run_0.json")

    d1, d2 = st.columns(2)
    with d1:
        if not show_image("pso_convergence_D.png", "Konvergensi PSO Model D"):
            show_missing("pso_convergence_D.png")
    with d2:
        show_image("model_D_curves.png", "Kurva training Model D")

    if final_cfg:
        with st.expander("Konfigurasi final (final_config.json)"):
            st.json(final_cfg)

    ga_table = read_csv_artifact("ga_runs_table.csv")
    if ga_table is not None:
        st.subheader("Ringkasan run GA")
        st.dataframe(ga_table, use_container_width=True)
    if pso_c and "runs_table" in pso_c:
        st.subheader("Ringkasan run PSO Model C")
        st.dataframe(pso_c["runs_table"], use_container_width=True)
    pso_d_table = read_csv_artifact("pso_runs_table_D.csv")
    if pso_d_table is not None:
        st.subheader("Ringkasan run PSO Model D")
        st.dataframe(pso_d_table, use_container_width=True)

# ============================================================
# TAB 4: COMPARISON
# ============================================================
with tab4:
    st.header("Perbandingan Performa Model")
    if metrics_df is None:
        show_missing("model_metrics_all.csv")
    else:
        table_cols = [c for c in ["Model", "accuracy_m", "accuracy_s", "precision_m", "precision_s",
                                  "recall_m", "recall_s", "f1_m", "f1_s"] if c in metrics_df.columns]
        nice = {"accuracy_m": "Accuracy", "accuracy_s": "Accuracy Std",
                "precision_m": "Precision", "precision_s": "Precision Std",
                "recall_m": "Recall", "recall_s": "Recall Std",
                "f1_m": "F1-Score", "f1_s": "F1-Score Std"}
        st.dataframe(metrics_df[table_cols].rename(columns=nice).round(4), use_container_width=True)

        plot_df = metrics_df[metrics_df["Model"].astype(str).str.startswith(("A ", "B ", "C ", "D "))]
        plot_df = plot_df.dropna(subset=["accuracy_m"])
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

    st.subheader("Confusion Matrix Model A–D")
    model_files = [
        ("A Baseline LSTM", ("model_A_baseline.json", "a_baseline_lstm.json")),
        ("B GA + LSTM", ("model_B_ga.json", "b_ga_plus_lstm.json")),
        ("C PSO + LSTM", ("model_C_pso.json", "c_pso_plus_lstm.json")),
        ("D GA + PSO + LSTM", ("model_D_ga_pso.json", "d_ga_plus_pso_plus_lstm.json")),
    ]
    model_runs = {name: read_json(*files) for name, files in model_files}
    cols = st.columns(2)
    for i, (name, _) in enumerate(model_files):
        runs = model_runs[name]
        with cols[i % 2]:
            if runs:
                st.plotly_chart(confusion_fig(runs[0]["confusion_matrix"], name),
                                use_container_width=True)
            else:
                st.info(f"Data confusion matrix {name} belum tersedia.")

    st.subheader("Kurva Training Model A–D")
    choice = st.selectbox("Pilih model", [n for n, _ in model_files])
    if model_runs.get(choice) and model_runs[choice][0].get("history"):
        c1, c2 = st.columns(2)
        f_acc, f_loss = history_figs(model_runs[choice][0]["history"], choice)
        c1.plotly_chart(f_acc, use_container_width=True)
        c2.plotly_chart(f_loss, use_container_width=True)

    detail = read_csv_artifact("model_runs_detail.csv")
    if detail is not None:
        with st.expander("Detail metrik setiap run (model_runs_detail.csv)"):
            st.dataframe(detail, use_container_width=True)

# ============================================================
# TAB 5: FUZZY
# ============================================================
with tab5:
    st.header("Fuzzy Inference System — Mamdani")
    st.warning("Indikasi berbasis sinyal eksperimen, bukan diagnosis medis.")
    fuzzy = read_json("model_E_fuzzy.json", "e_fuzzy.json")
    if fuzzy:
        a, b = st.columns(2)
        a.metric("Rata-rata fuzzy score", f"{fuzzy.get('mean_score', float('nan')):.2f} / 100")
        b.metric("Rolling window", f"{fuzzy.get('rolling_window', '—')} sampel")
        st.subheader("Distribusi status fuzzy pada data test")
        dist = fuzzy.get("state_distribution", {})
        if dist:
            dist_df = pd.DataFrame({"Status": list(dist.keys()), "Jumlah": list(dist.values())})
            st.plotly_chart(px.bar(dist_df, x="Status", y="Jumlah", color="Status"),
                            use_container_width=True)
        ratio = fuzzy.get("true_closed_ratio_per_state", {})
        if ratio:
            st.write("Rasio label closed aktual per status:")
            ratio_df = pd.DataFrame({"Status": list(ratio.keys()), "Rasio closed aktual": list(ratio.values())})
            st.plotly_chart(px.bar(ratio_df, x="Status", y="Rasio closed aktual", color="Status"),
                            use_container_width=True)
    else:
        show_missing("model_E_fuzzy.json")

    if not show_image("fuzzy_membership.png", "Fungsi keanggotaan input dan output Fuzzy"):
        show_missing("fuzzy_membership.png")
    if not show_image("fuzzy_timeline.png", "Timeline sinyal dan fuzzy score pada data test"):
        show_missing("fuzzy_timeline.png")

    st.subheader("Aturan Fuzzy Mamdani")
    rules_json = read_json("fuzzy_rules.json")
    if rules_json:
        st.dataframe(pd.DataFrame(rules_json), use_container_width=True)
    else:
        st.dataframe(
            pd.DataFrame(RULES, columns=["p_closed", "Rasio closed (rolling)", "Output"]),
            use_container_width=True,
        )

# ============================================================
# TAB 6: SIMULATION
# ============================================================
with tab6:
    st.header("Simulasi Fuzzy Eye-State")
    st.write("Masukkan dua input pada rentang 0–1 untuk menjalankan aturan Fuzzy Mamdani yang sama dengan notebook.")
    p_closed = st.slider("Probabilitas eye-closed (p_closed)", 0.0, 1.0, 0.50, 0.01)
    closed_ratio = st.slider("Rasio prediksi closed pada rolling window", 0.0, 1.0, 0.50, 0.01)

    def trap_mf(x, a, b, c, d):
        left = (x - a) / (b - a) if b > a else (1.0 if x >= a else 0.0)
        right = (d - x) / (d - c) if d > c else (1.0 if x <= d else 0.0)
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
        strengths = {name: 0.0 for name in out_mf}
        for a, b, output in RULES:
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
# FOOTER + DIAGNOSTIK
# ============================================================
st.divider()
with st.expander("🔧 Diagnostik artefak"):
    st.write("Folder yang dipindai:")
    st.code("\n".join(str(d) for d in SEARCH_DIRS) or "(tidak ada folder ditemukan)")
    expected = [
        "eeg_eye_state.csv", "model_metrics_all.csv", "model_comparison.csv",
        "model_A_baseline.json", "model_B_ga.json", "model_C_pso.json", "model_D_ga_pso.json",
        "model_E_fuzzy.json", "ga_run_0.json", "pso_C_run_0.json", "pso_D_run_0.json",
        "final_config.json", "preprocessor.json", "ga_runs_table.csv", "pso_runs_table_D.csv",
        "model_A_runs.csv", "model_runs_detail.csv", "eda_stats.csv",
        "eda_boxplot.png", "eda_corr.png", "eda_target.png", "confusion_matrix_A.png",
        "ga_convergence.png", "pso_convergence_C.png", "pso_convergence_D.png",
        "model_D_curves.png", "model_comparison.png", "fuzzy_membership.png", "fuzzy_timeline.png",
    ]
    status = pd.DataFrame({
        "File": expected,
        "Status": ["✅ ditemukan" if find_artifact(f) else "❌ tidak ada" for f in expected],
    })
    st.dataframe(status, use_container_width=True, hide_index=True)

st.caption("EEG Eye-State Intelligent Monitoring | Kelompok 14")
