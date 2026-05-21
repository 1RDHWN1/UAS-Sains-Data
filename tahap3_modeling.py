"""
=============================================================
  TAHAP 3 + PROGRES 4 - Modeling, Interpretasi, Visualisasi
=============================================================
Dataset   : shopee_preprocessed.csv (2937 baris)
Target    : sentiment (positif / negatif)
Fitur     : kolom 'clean' (teks yang sudah dipreprocess)
Model     : Logistic Regression | Random Forest | SVM Linear
Output    : grafik evaluasi, tabel metrik, fitur berpengaruh,
            frekuensi kata, word cloud, dan artefak dashboard
=============================================================
"""

from __future__ import annotations

from collections import Counter, OrderedDict
from pathlib import Path
import json
import warnings

import joblib
import matplotlib
import numpy as np
import pandas as pd
import seaborn as sns

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    auc,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.svm import LinearSVC

try:
    from wordcloud import WordCloud
except ImportError:  # pragma: no cover - only used if dependency is missing
    WordCloud = None


warnings.filterwarnings("ignore", category=FutureWarning)
sns.set_theme(style="whitegrid")

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "shopee_preprocessed.csv"
OUTPUT_DIR = BASE_DIR / "progress4_outputs"

LABEL_MAP = {"negatif": 0, "positif": 1}
LABEL_NAMES = ["Negatif", "Positif"]
MODEL_COLORS = {
    "Logistic Regression": "#2563eb",
    "Random Forest": "#dc2626",
    "SVM (Linear)": "#16a34a",
}

REPORT_WORD_INTERPRETATIONS = {
    "positif": {
        "bagus": "Kepuasan umum",
        "belanja": "Pengalaman transaksi",
        "suka": "Preferensi positif",
        "mudah": "Kemudahan aplikasi",
        "promo": "Kepuasan promosi",
    },
    "negatif": {
        "ongkir": "Keluhan biaya kirim",
        "padahal": "Harapan tidak terpenuhi",
        "kenapa": "Ekspresi frustrasi",
        "error": "Masalah teknis aplikasi",
        "kecewa": "Ekspresi kekecewaan",
    },
}


def ensure_output_dir() -> None:
    OUTPUT_DIR.mkdir(exist_ok=True)


def load_data() -> pd.DataFrame:
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"File dataset tidak ditemukan: {DATA_PATH}\n"
            "Pastikan shopee_preprocessed.csv ada di folder yang sama dengan script ini."
        )

    df = pd.read_csv(DATA_PATH)
    required_columns = {"clean", "sentiment", "rating"}
    missing_columns = required_columns - set(df.columns)
    if missing_columns:
        raise ValueError(f"Kolom wajib tidak ditemukan di CSV: {sorted(missing_columns)}")

    df = df.dropna(subset=["clean", "sentiment"]).copy()
    df["sentiment"] = df["sentiment"].astype(str).str.lower().str.strip()
    df["label"] = df["sentiment"].map(LABEL_MAP)

    invalid_rows = int(df["label"].isna().sum())
    if invalid_rows:
        print(f"Peringatan: {invalid_rows} baris dihapus karena label bukan positif/negatif.")
        df = df.dropna(subset=["label"]).copy()

    if df.empty:
        raise ValueError("Dataset kosong setelah validasi kolom clean dan sentiment.")

    if df["label"].nunique() < 2:
        raise ValueError("Dataset harus memiliki dua kelas: positif dan negatif.")

    df["label"] = df["label"].astype(int)
    df["clean"] = df["clean"].astype(str)
    return df


def build_models() -> OrderedDict[str, object]:
    return OrderedDict(
        {
            "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
            "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
            "SVM (Linear)": CalibratedClassifierCV(LinearSVC(random_state=42)),
        }
    )


def train_and_evaluate(df: pd.DataFrame) -> tuple:
    x_text = df["clean"]
    y = df["label"]

    tfidf = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))
    x_tfidf = tfidf.fit_transform(x_text)
    x_train, x_test, y_train, y_test = train_test_split(
        x_tfidf,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    print(f"Total data: {len(df)}")
    print(f"Distribusi label:\n{df['sentiment'].value_counts()}\n")
    print(f"Data train : {x_train.shape[0]}")
    print(f"Data test  : {x_test.shape[0]}\n")

    results = OrderedDict()
    for name, model in build_models().items():
        model.fit(x_train, y_train)
        y_pred = model.predict(x_test)
        y_prob = model.predict_proba(x_test)[:, 1]

        cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
        results[name] = {
            "model": model,
            "y_pred": y_pred,
            "y_prob": y_prob,
            "confusion_matrix": cm,
            "accuracy": accuracy_score(y_test, y_pred),
            "precision": precision_score(y_test, y_pred, zero_division=0),
            "recall": recall_score(y_test, y_pred, zero_division=0),
            "f1": f1_score(y_test, y_pred, zero_division=0),
            "auc_roc": roc_auc_score(y_test, y_prob),
        }

        print(f"=== {name} ===")
        print(
            classification_report(
                y_test,
                y_pred,
                labels=[0, 1],
                target_names=LABEL_NAMES,
                zero_division=0,
            )
        )

    svm_coeff_model = LinearSVC(random_state=42)
    svm_coeff_model.fit(x_train, y_train)

    return tfidf, x_train, x_test, y_train, y_test, results, svm_coeff_model


def build_summary_tables(results: OrderedDict[str, dict]) -> tuple[pd.DataFrame, pd.DataFrame]:
    summary = {
        name: {
            metric: value
            for metric, value in values.items()
            if metric
            not in {
                "model",
                "y_pred",
                "y_prob",
                "confusion_matrix",
            }
        }
        for name, values in results.items()
    }
    df_summary = pd.DataFrame(summary).T.round(4)

    cm_rows = []
    for name, values in results.items():
        tn, fp, fn, tp = values["confusion_matrix"].ravel()
        cm_rows.append(
            {
                "model": name,
                "tn": int(tn),
                "fp": int(fp),
                "fn": int(fn),
                "tp": int(tp),
            }
        )
    df_cm = pd.DataFrame(cm_rows)
    return df_summary, df_cm


def extract_svm_features(tfidf: TfidfVectorizer, svm_model: LinearSVC, top_n: int = 20) -> pd.DataFrame:
    feature_names = np.asarray(tfidf.get_feature_names_out())
    coefficients = svm_model.coef_[0]
    positive_indexes = np.argsort(coefficients)[-top_n:][::-1]
    negative_indexes = np.argsort(coefficients)[:top_n]

    rows = []
    for rank, idx in enumerate(positive_indexes, start=1):
        feature = feature_names[idx]
        rows.append(
            {
                "sentiment": "positif",
                "rank": rank,
                "feature": feature,
                "coefficient": round(float(coefficients[idx]), 6),
                "interpretation": REPORT_WORD_INTERPRETATIONS["positif"].get(feature, ""),
            }
        )
    for rank, idx in enumerate(negative_indexes, start=1):
        feature = feature_names[idx]
        rows.append(
            {
                "sentiment": "negatif",
                "rank": rank,
                "feature": feature,
                "coefficient": round(float(coefficients[idx]), 6),
                "interpretation": REPORT_WORD_INTERPRETATIONS["negatif"].get(feature, ""),
            }
        )
    return pd.DataFrame(rows)


def get_top_word_frequency(df: pd.DataFrame, top_n: int = 20) -> pd.DataFrame:
    rows = []
    for sentiment in ["positif", "negatif"]:
        texts = " ".join(df.loc[df["sentiment"] == sentiment, "clean"].astype(str))
        tokens = [token for token in texts.split() if len(token) > 2]
        counter = Counter(tokens)
        for rank, (word, count) in enumerate(counter.most_common(top_n), start=1):
            rows.append(
                {
                    "sentiment": sentiment,
                    "rank": rank,
                    "word": word,
                    "count": int(count),
                    "interpretation": REPORT_WORD_INTERPRETATIONS[sentiment].get(word, ""),
                }
            )
    return pd.DataFrame(rows)


def save_evaluation_plots(results: OrderedDict[str, dict], y_test: pd.Series, df_summary: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    fig.suptitle("Confusion Matrix - Semua Model", fontsize=14, fontweight="bold")
    for ax, (name, values) in zip(axes, results.items()):
        display = ConfusionMatrixDisplay(
            confusion_matrix=values["confusion_matrix"],
            display_labels=LABEL_NAMES,
        )
        display.plot(ax=ax, cmap="Blues", colorbar=False, values_format="d")
        ax.set_title(name, fontsize=11, fontweight="bold")
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "confusion_matrices.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 5))
    for name, values in results.items():
        fpr, tpr, _ = roc_curve(y_test, values["y_prob"])
        auc_value = auc(fpr, tpr)
        ax.plot(
            fpr,
            tpr,
            color=MODEL_COLORS[name],
            lw=2,
            label=f"{name} (AUC={auc_value:.4f})",
        )
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curve Perbandingan Model", fontsize=13, fontweight="bold")
    ax.legend(loc="lower right", fontsize=9)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "roc_curves.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    metric_columns = ["accuracy", "precision", "recall", "f1", "auc_roc"]
    metric_labels = ["Accuracy", "Precision", "Recall", "F1-Score", "AUC-ROC"]
    x = np.arange(len(metric_labels))
    width = 0.25
    fig, ax = plt.subplots(figsize=(12, 5))
    for i, (name, values) in enumerate(results.items()):
        vals = [values[metric] for metric in metric_columns]
        bars = ax.bar(
            x + i * width,
            vals,
            width,
            label=name,
            color=MODEL_COLORS[name],
            edgecolor="white",
        )
        for bar in bars:
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.005,
                f"{bar.get_height():.3f}",
                ha="center",
                va="bottom",
                fontsize=7.5,
            )
    ax.set_xticks(x + width)
    ax.set_xticklabels(metric_labels, fontsize=11)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Score")
    ax.set_title("Perbandingan Metrik Evaluasi Model", fontsize=13, fontweight="bold")
    ax.legend(fontsize=9)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "metrics_comparison.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4.6))
    df_plot = df_summary.reset_index(names="model")
    sns.heatmap(
        df_plot.set_index("model"),
        annot=True,
        fmt=".4f",
        cmap="YlGnBu",
        vmin=0,
        vmax=1,
        ax=ax,
    )
    ax.set_title("Ringkasan Metrik Evaluasi", fontsize=13, fontweight="bold")
    ax.set_xlabel("")
    ax.set_ylabel("")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "metrics_heatmap.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def save_eda_plots(df: pd.DataFrame) -> None:
    sentiment_counts = df["sentiment"].value_counts().reindex(["positif", "negatif"])
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.pie(
        sentiment_counts,
        labels=["Positif", "Negatif"],
        autopct="%1.1f%%",
        startangle=90,
        colors=["#22c55e", "#ef4444"],
    )
    ax.set_title("Distribusi Sentimen", fontsize=13, fontweight="bold")
    fig.savefig(OUTPUT_DIR / "sentiment_distribution.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    rating_counts = df["rating"].value_counts().sort_index()
    sns.barplot(x=rating_counts.index.astype(str), y=rating_counts.values, color="#2563eb", ax=ax)
    ax.set_title("Distribusi Rating", fontsize=13, fontweight="bold")
    ax.set_xlabel("Rating")
    ax.set_ylabel("Jumlah Ulasan")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "rating_distribution.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def save_word_plots(feature_df: pd.DataFrame, frequency_df: pd.DataFrame, df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    for ax, sentiment, color in zip(axes, ["positif", "negatif"], ["#16a34a", "#dc2626"]):
        plot_df = feature_df[feature_df["sentiment"] == sentiment].head(10).copy()
        plot_df["abs_coefficient"] = plot_df["coefficient"].abs()
        sns.barplot(
            data=plot_df,
            x="abs_coefficient",
            y="feature",
            color=color,
            ax=ax,
        )
        ax.set_title(f"Top Fitur SVM - {sentiment.title()}", fontsize=12, fontweight="bold")
        ax.set_xlabel("|Koefisien|")
        ax.set_ylabel("")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "top_svm_features.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    for ax, sentiment, color in zip(axes, ["positif", "negatif"], ["#16a34a", "#dc2626"]):
        plot_df = frequency_df[frequency_df["sentiment"] == sentiment].head(12)
        sns.barplot(data=plot_df, x="count", y="word", color=color, ax=ax)
        ax.set_title(f"Frekuensi Kata - {sentiment.title()}", fontsize=12, fontweight="bold")
        ax.set_xlabel("Jumlah")
        ax.set_ylabel("")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "top_word_frequency.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    if WordCloud is None:
        print("WordCloud belum terpasang, file word cloud dilewati.")
        return

    for sentiment, colormap in [("positif", "Greens"), ("negatif", "Reds")]:
        text = " ".join(df.loc[df["sentiment"] == sentiment, "clean"].astype(str))
        wordcloud = WordCloud(
            width=1000,
            height=500,
            background_color="white",
            colormap=colormap,
            collocations=False,
            max_words=120,
        ).generate(text)
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.imshow(wordcloud, interpolation="bilinear")
        ax.axis("off")
        ax.set_title(f"Word Cloud Sentimen {sentiment.title()}", fontsize=13, fontweight="bold")
        fig.tight_layout()
        fig.savefig(OUTPUT_DIR / f"wordcloud_{sentiment}.png", dpi=150, bbox_inches="tight")
        plt.close(fig)


def save_dashboard_payload(
    df: pd.DataFrame,
    df_summary: pd.DataFrame,
    df_cm: pd.DataFrame,
    tfidf: TfidfVectorizer,
    results: OrderedDict[str, dict],
) -> None:
    sentiment_counts = df["sentiment"].value_counts()
    best_model = df_summary.sort_values(["f1", "accuracy"], ascending=False).index[0]

    payload = {
        "dataset": {
            "total_ulasan": int(len(df)),
            "positif": int(sentiment_counts.get("positif", 0)),
            "negatif": int(sentiment_counts.get("negatif", 0)),
            "positif_pct": round(float(sentiment_counts.get("positif", 0) / len(df) * 100), 1),
            "negatif_pct": round(float(sentiment_counts.get("negatif", 0) / len(df) * 100), 1),
            "missing_values": int(df[["clean", "sentiment", "rating"]].isna().sum().sum()),
            "duplicate_rows": int(df.duplicated().sum()),
        },
        "best_model": {
            "name": best_model,
            "accuracy": round(float(df_summary.loc[best_model, "accuracy"]), 4),
            "f1": round(float(df_summary.loc[best_model, "f1"]), 4),
        },
        "files": {
            "metrics": "metrics_summary.csv",
            "confusion_matrix": "confusion_matrix_values.csv",
            "svm_features": "top_svm_features.csv",
            "word_frequency": "top_word_frequency.csv",
        },
    }

    (OUTPUT_DIR / "progress4_summary.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    joblib.dump(
        {
            "tfidf": tfidf,
            "models": {name: values["model"] for name, values in results.items()},
            "metrics": df_summary,
            "confusion_matrix": df_cm,
        },
        OUTPUT_DIR / "model_artifacts.joblib",
    )


def save_insight_markdown(df_summary: pd.DataFrame, df_cm: pd.DataFrame) -> None:
    best_model = df_summary.sort_values(["f1", "accuracy"], ascending=False).index[0]
    svm_metrics = df_summary.loc["SVM (Linear)"]
    svm_cm = df_cm[df_cm["model"] == "SVM (Linear)"].iloc[0]
    logistic_auc = df_summary.loc["Logistic Regression", "auc_roc"]

    content = f"""# Interpretasi & Visualisasi Akhir

## Interpretasi Hasil Model

Model terbaik berdasarkan keseimbangan Accuracy dan F1-Score adalah **{best_model}**.
SVM (Linear) memperoleh Accuracy **{svm_metrics['accuracy']:.4f}** dan F1-Score **{svm_metrics['f1']:.4f}**.
Confusion Matrix SVM mencatat TN **{svm_cm['tn']}**, FP **{svm_cm['fp']}**, FN **{svm_cm['fn']}**, dan TP **{svm_cm['tp']}**.

Logistic Regression tetap unggul pada AUC-ROC dengan nilai **{logistic_auc:.4f}**, sehingga model ini sangat baik dalam membedakan kelas positif dan negatif. Namun, SVM direkomendasikan sebagai model utama karena performa klasifikasi akhirnya paling seimbang.

## Insight Utama

- Keluhan negatif paling kuat berkaitan dengan ongkir, kendala error aplikasi, proses lambat, dan pengalaman layanan yang mengecewakan.
- Ulasan positif banyak didorong oleh kemudahan belanja, promo, pengalaman transaksi, dan kepuasan umum terhadap aplikasi.
- Pendekatan TF-IDF + machine learning klasik efektif untuk klasifikasi sentimen ulasan Shopee berbahasa Indonesia.
- Dashboard Streamlit tersedia pada `dashboard_progress4.py` dengan tab EDA, Evaluasi Model, Frekuensi Kata, dan Insight.
"""
    (OUTPUT_DIR / "progress4_insights.md").write_text(content, encoding="utf-8")


def main() -> None:
    ensure_output_dir()
    df = load_data()
    tfidf, _, _, _, y_test, results, svm_coeff_model = train_and_evaluate(df)

    df_summary, df_cm = build_summary_tables(results)
    feature_df = extract_svm_features(tfidf, svm_coeff_model)
    frequency_df = get_top_word_frequency(df)

    df_summary.to_csv(OUTPUT_DIR / "metrics_summary.csv", index_label="model")
    df_cm.to_csv(OUTPUT_DIR / "confusion_matrix_values.csv", index=False)
    feature_df.to_csv(OUTPUT_DIR / "top_svm_features.csv", index=False)
    frequency_df.to_csv(OUTPUT_DIR / "top_word_frequency.csv", index=False)

    print("\nRINGKASAN METRIK EVALUASI")
    print(df_summary.to_string())
    print("\nCONFUSION MATRIX VALUES")
    print(df_cm.to_string(index=False))
    print("\nTOP FITUR SVM - POSITIF")
    print(feature_df[feature_df["sentiment"] == "positif"].head(10).to_string(index=False))
    print("\nTOP FITUR SVM - NEGATIF")
    print(feature_df[feature_df["sentiment"] == "negatif"].head(10).to_string(index=False))

    save_evaluation_plots(results, y_test, df_summary)
    save_eda_plots(df)
    save_word_plots(feature_df, frequency_df, df)
    save_dashboard_payload(df, df_summary, df_cm, tfidf, results)
    save_insight_markdown(df_summary, df_cm)

    print(f"\nSelesai! Semua output Progres 4 tersimpan di: {OUTPUT_DIR}")
    print("Jalankan dashboard dengan: streamlit run dashboard_progress4.py")


if __name__ == "__main__":
    main()
