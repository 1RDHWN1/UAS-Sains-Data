"""
=============================================================
  TAHAP 3 — Pemodelan & Evaluasi  (Shopee Sentiment Analysis)
=============================================================
Dataset   : shopee_preprocessed.csv (2937 baris)
Target    : sentiment (positif / negatif)
Fitur     : kolom 'clean' (teks yang sudah dipreprocess)
Algoritma : Logistic Regression | Random Forest | SVM (Linear)
=============================================================
"""

from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                              f1_score, roc_auc_score, classification_report,
                              confusion_matrix, roc_curve, auc,
                              ConfusionMatrixDisplay)

warnings.filterwarnings('ignore', category=FutureWarning)

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / 'shopee_preprocessed.csv'
LABEL_MAP = {'positif': 1, 'negatif': 0}

# ─────────────────────────────────────────────
# 1. LOAD & VALIDASI DATA
# ─────────────────────────────────────────────
if not DATA_PATH.exists():
    raise FileNotFoundError(
        f"File dataset tidak ditemukan: {DATA_PATH}\n"
        "Pastikan shopee_preprocessed.csv ada di folder yang sama dengan script ini."
    )

df = pd.read_csv(DATA_PATH)
required_columns = {'clean', 'sentiment'}
missing_columns = required_columns - set(df.columns)
if missing_columns:
    raise ValueError(f"Kolom wajib tidak ditemukan di CSV: {sorted(missing_columns)}")

df = df.dropna(subset=['clean', 'sentiment'])
df['sentiment'] = df['sentiment'].astype(str).str.lower().str.strip()
df['label'] = df['sentiment'].map(LABEL_MAP)

invalid_rows = df['label'].isna().sum()
if invalid_rows:
    print(f"Peringatan: {invalid_rows} baris dihapus karena label bukan positif/negatif.")
    df = df.dropna(subset=['label'])

if df.empty:
    raise ValueError("Dataset kosong setelah validasi kolom clean dan sentiment.")

X = df['clean'].astype(str)
y = df['label'].astype(int)

print(f"Total data: {len(df)}")
print(f"Distribusi label:\n{df['sentiment'].value_counts()}\n")

# ─────────────────────────────────────────────
# 2. FEATURE EXTRACTION — TF-IDF
# ─────────────────────────────────────────────
tfidf = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))
X_tfidf = tfidf.fit_transform(X)

# ─────────────────────────────────────────────
# 3. TRAIN / TEST SPLIT  (80:20, stratified)
# ─────────────────────────────────────────────
if y.nunique() < 2:
    raise ValueError("Dataset harus memiliki dua kelas: positif dan negatif.")

X_train, X_test, y_train, y_test = train_test_split(
    X_tfidf, y, test_size=0.2, random_state=42, stratify=y)

print(f"Data train : {X_train.shape[0]}")
print(f"Data test  : {X_test.shape[0]}\n")

# ─────────────────────────────────────────────
# 4. TRAINING MODEL
# ─────────────────────────────────────────────
models = {
    'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
    'Random Forest':       RandomForestClassifier(n_estimators=100, random_state=42),
    'SVM (Linear)':        CalibratedClassifierCV(LinearSVC(random_state=42))
}

results = {}
for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    results[name] = {
        'model':     model,
        'y_pred':    y_pred,
        'y_prob':    y_prob,
        'accuracy':  accuracy_score(y_test, y_pred),
        'precision': precision_score(y_test, y_pred),
        'recall':    recall_score(y_test, y_pred),
        'f1':        f1_score(y_test, y_pred),
        'auc_roc':   roc_auc_score(y_test, y_prob),
    }
    print(f"=== {name} ===")
    print(classification_report(
        y_test,
        y_pred,
        labels=[0, 1],
        target_names=['Negatif', 'Positif'],
        zero_division=0,
    ))

# ─────────────────────────────────────────────
# 5. RINGKASAN METRIK
# ─────────────────────────────────────────────
summary = {n: {k: v for k, v in d.items()
               if k not in ['model', 'y_pred', 'y_prob']}
           for n, d in results.items()}
df_summary = pd.DataFrame(summary).T.round(4)
print("\nRINGKASAN METRIK EVALUASI")
print(df_summary.to_string())

# ─────────────────────────────────────────────
# 6. VISUALISASI
# ─────────────────────────────────────────────
colors = ['#4F81BD', '#C0504D', '#9BBB59']

# -- Confusion Matrices --
fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
fig.suptitle('Confusion Matrix – Semua Model', fontsize=14, fontweight='bold')
for ax, (name, res) in zip(axes, results.items()):
    cm = confusion_matrix(y_test, res['y_pred'])
    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=['Negatif', 'Positif'],
    )
    display.plot(ax=ax, cmap='Blues', colorbar=False, values_format='d')
    ax.set_title(name, fontsize=11, fontweight='bold')
    ax.set_xlabel('Predicted'); ax.set_ylabel('Actual')
plt.tight_layout()
plt.savefig(BASE_DIR / 'confusion_matrices.png', dpi=150, bbox_inches='tight')
plt.close(fig)

# -- ROC Curves --
fig, ax = plt.subplots(figsize=(7, 5))
for (name, res), col in zip(results.items(), colors):
    fpr, tpr, _ = roc_curve(y_test, res['y_prob'])
    auc_val = auc(fpr, tpr)
    ax.plot(fpr, tpr, color=col, lw=2, label=f'{name} (AUC={auc_val:.4f})')
ax.plot([0, 1], [0, 1], 'k--', lw=1)
ax.set_xlabel('False Positive Rate'); ax.set_ylabel('True Positive Rate')
ax.set_title('ROC Curve Perbandingan Model', fontsize=13, fontweight='bold')
ax.legend(loc='lower right', fontsize=9); ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(BASE_DIR / 'roc_curves.png', dpi=150, bbox_inches='tight')
plt.close(fig)

# -- Metrics Bar Chart --
metrics = ['accuracy', 'precision', 'recall', 'f1', 'auc_roc']
labels  = ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'AUC-ROC']
x = np.arange(len(labels)); width = 0.25
fig, ax = plt.subplots(figsize=(12, 5))
for i, (name, res), col in zip(range(3), results.items(), colors):
    vals = [res[m] for m in metrics]
    bars = ax.bar(x + i*width, vals, width, label=name, color=col, edgecolor='white')
    for bar in bars:
        ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.005,
                f'{bar.get_height():.3f}', ha='center', va='bottom', fontsize=7.5)
ax.set_xticks(x + width); ax.set_xticklabels(labels, fontsize=11)
ax.set_ylim(0, 1.08); ax.set_ylabel('Score')
ax.set_title('Perbandingan Metrik Evaluasi Model', fontsize=13, fontweight='bold')
ax.legend(fontsize=9); ax.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.savefig(BASE_DIR / 'metrics_comparison.png', dpi=150, bbox_inches='tight')
plt.close(fig)

print("\nSelesai! File tersimpan: confusion_matrices.png, roc_curves.png, metrics_comparison.png")
