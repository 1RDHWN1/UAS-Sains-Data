# Interpretasi & Visualisasi Akhir

## Interpretasi Hasil Model

Model terbaik berdasarkan keseimbangan Accuracy dan F1-Score adalah **SVM (Linear)**.
SVM (Linear) memperoleh Accuracy **0.8367** dan F1-Score **0.8772**.
Confusion Matrix SVM mencatat TN **149**, FP **60**, FN **36**, dan TP **343**.

Logistic Regression tetap unggul pada AUC-ROC dengan nilai **0.9190**, sehingga model ini sangat baik dalam membedakan kelas positif dan negatif. Namun, SVM direkomendasikan sebagai model utama karena performa klasifikasi akhirnya paling seimbang.

## Insight Utama

- Keluhan negatif paling kuat berkaitan dengan ongkir, kendala error aplikasi, proses lambat, dan pengalaman layanan yang mengecewakan.
- Ulasan positif banyak didorong oleh kemudahan belanja, promo, pengalaman transaksi, dan kepuasan umum terhadap aplikasi.
- Pendekatan TF-IDF + machine learning klasik efektif untuk klasifikasi sentimen ulasan Shopee berbahasa Indonesia.
- Dashboard Streamlit tersedia pada `dashboard_progress4.py` dengan tab EDA, Evaluasi Model, Frekuensi Kata, dan Insight.
