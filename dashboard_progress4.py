"""
Dashboard Streamlit untuk Progres 4 Analisis Sentimen Shopee.

Jalankan:
    streamlit run dashboard_progress4.py
"""

from __future__ import annotations

from pathlib import Path
import json

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import streamlit as st


BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "shopee_preprocessed.csv"
OUTPUT_DIR = BASE_DIR / "progress4_outputs"

IMAGE_FILES = {
    "sentiment": OUTPUT_DIR / "sentiment_distribution.png",
    "rating": OUTPUT_DIR / "rating_distribution.png",
    "metrics": OUTPUT_DIR / "metrics_comparison.png",
    "metrics_heatmap": OUTPUT_DIR / "metrics_heatmap.png",
    "confusion": OUTPUT_DIR / "confusion_matrices.png",
    "roc": OUTPUT_DIR / "roc_curves.png",
    "svm_features": OUTPUT_DIR / "top_svm_features.png",
    "frequency": OUTPUT_DIR / "top_word_frequency.png",
    "wordcloud_positif": OUTPUT_DIR / "wordcloud_positif.png",
    "wordcloud_negatif": OUTPUT_DIR / "wordcloud_negatif.png",
}


st.set_page_config(
    page_title="Dashboard Sentimen Shopee",
    page_icon="",
    layout="wide",
)

sns.set_theme(style="whitegrid")


@st.cache_data
def load_dataset() -> pd.DataFrame:
    df = pd.read_csv(DATA_PATH)
    df["sentiment"] = df["sentiment"].astype(str).str.lower().str.strip()
    return df


@st.cache_data
def load_outputs() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    metrics = pd.read_csv(OUTPUT_DIR / "metrics_summary.csv")
    confusion = pd.read_csv(OUTPUT_DIR / "confusion_matrix_values.csv")
    features = pd.read_csv(OUTPUT_DIR / "top_svm_features.csv")
    frequency = pd.read_csv(OUTPUT_DIR / "top_word_frequency.csv")
    summary = json.loads((OUTPUT_DIR / "progress4_summary.json").read_text(encoding="utf-8"))
    return metrics, confusion, features, frequency, summary


def require_outputs() -> None:
    required = [
        DATA_PATH,
        OUTPUT_DIR / "metrics_summary.csv",
        OUTPUT_DIR / "confusion_matrix_values.csv",
        OUTPUT_DIR / "top_svm_features.csv",
        OUTPUT_DIR / "top_word_frequency.csv",
        OUTPUT_DIR / "progress4_summary.json",
    ]
    missing = [path.name for path in required if not path.exists()]
    if missing:
        st.error(
            "Output belum lengkap. Jalankan `python tahap3_modeling.py` terlebih dahulu. "
            f"File belum ada: {', '.join(missing)}"
        )
        st.stop()


def show_image(path: Path, caption: str) -> None:
    if path.exists():
        st.image(str(path), caption=caption, use_container_width=True)
    else:
        st.warning(f"File visualisasi belum ditemukan: {path.name}")


def plot_filtered_sentiment(df: pd.DataFrame) -> None:
    counts = df["sentiment"].value_counts().reindex(["positif", "negatif"]).fillna(0)
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    ax.pie(
        counts,
        labels=["Positif", "Negatif"],
        autopct=lambda pct: f"{pct:.1f}%" if pct > 0 else "",
        startangle=90,
        colors=["#22c55e", "#ef4444"],
    )
    ax.set_title("Distribusi Sentimen")
    st.pyplot(fig, use_container_width=True)


def plot_filtered_rating(df: pd.DataFrame) -> None:
    rating_counts = df["rating"].value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(7, 4.5))
    sns.barplot(x=rating_counts.index.astype(str), y=rating_counts.values, color="#2563eb", ax=ax)
    ax.set_xlabel("Rating")
    ax.set_ylabel("Jumlah Ulasan")
    ax.set_title("Distribusi Rating")
    st.pyplot(fig, use_container_width=True)


require_outputs()
df = load_dataset()
metrics, confusion, features, frequency, summary = load_outputs()

st.title("Dashboard Analisis Sentimen Shopee")

filter_choice = st.sidebar.radio(
    "Filter Sentimen",
    ["Semua", "Positif", "Negatif"],
    horizontal=False,
)

filtered_df = df.copy()
if filter_choice != "Semua":
    filtered_df = filtered_df[filtered_df["sentiment"] == filter_choice.lower()]

total_ulasan = len(filtered_df)
positif = int((filtered_df["sentiment"] == "positif").sum())
negatif = int((filtered_df["sentiment"] == "negatif").sum())
best_model = summary["best_model"]

col1, col2, col3, col4 = st.columns(4)
col1.metric("Total Ulasan", f"{total_ulasan:,}".replace(",", "."))
col2.metric("Positif", f"{positif:,}".replace(",", "."))
col3.metric("Negatif", f"{negatif:,}".replace(",", "."))
col4.metric("Model Terbaik", f"{best_model['name']} ({best_model['accuracy']:.3f})")

tab_eda, tab_eval, tab_words, tab_insight = st.tabs(
    ["EDA", "Evaluasi Model", "Frekuensi Kata", "Insight"]
)

with tab_eda:
    left, right = st.columns(2)
    with left:
        plot_filtered_sentiment(filtered_df)
    with right:
        plot_filtered_rating(filtered_df)

    st.dataframe(
        filtered_df[["user", "rating", "sentiment", "tanggal", "ulasan"]].head(100),
        use_container_width=True,
        hide_index=True,
    )

with tab_eval:
    st.dataframe(metrics.round(4), use_container_width=True, hide_index=True)

    c1, c2 = st.columns(2)
    with c1:
        show_image(IMAGE_FILES["confusion"], "Confusion Matrix Semua Model")
    with c2:
        show_image(IMAGE_FILES["roc"], "ROC Curve Perbandingan Model")

    c3, c4 = st.columns(2)
    with c3:
        show_image(IMAGE_FILES["metrics"], "Perbandingan Metrik Evaluasi")
    with c4:
        show_image(IMAGE_FILES["metrics_heatmap"], "Heatmap Ringkasan Metrik")

    st.dataframe(confusion, use_container_width=True, hide_index=True)

with tab_words:
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Koefisien SVM")
        st.dataframe(features.head(40), use_container_width=True, hide_index=True)
    with c2:
        st.subheader("Frekuensi Kata")
        st.dataframe(frequency.head(40), use_container_width=True, hide_index=True)

    show_image(IMAGE_FILES["svm_features"], "Top Fitur Berpengaruh Berdasarkan Koefisien SVM")
    show_image(IMAGE_FILES["frequency"], "Top Frekuensi Kata Positif dan Negatif")

    left, right = st.columns(2)
    with left:
        show_image(IMAGE_FILES["wordcloud_positif"], "Word Cloud Sentimen Positif")
    with right:
        show_image(IMAGE_FILES["wordcloud_negatif"], "Word Cloud Sentimen Negatif")

with tab_insight:
    st.subheader("Interpretasi Hasil Model")
    st.write(
        "SVM (Linear) direkomendasikan sebagai model utama karena menghasilkan "
        f"Accuracy {best_model['accuracy']:.3f} dan F1-Score {best_model['f1']:.3f}. "
        "Logistic Regression tetap unggul pada AUC-ROC, sehingga sangat baik untuk "
        "membedakan kelas positif dan negatif secara probabilistik."
    )

    st.subheader("Temuan Utama")
    st.markdown(
        """
- Keluhan negatif banyak berkaitan dengan ongkir, error aplikasi, proses lambat, dan pengalaman layanan yang mengecewakan.
- Ulasan positif didorong oleh kemudahan belanja, promo, pengalaman transaksi, dan kepuasan umum.
- Seluruh model mencapai performa yang baik untuk klasifikasi teks berbasis TF-IDF.
- Dataset berisi 2.937 ulasan dengan 1.895 sentimen positif dan 1.042 sentimen negatif.
"""
    )

    st.subheader("Rekomendasi")
    st.write(
        "Gunakan SVM (Linear) sebagai model prediksi utama, lalu prioritaskan perbaikan "
        "pada isu ongkos kirim, stabilitas aplikasi, dan waktu proses layanan."
    )
