# Pencarian Semantik – Kesehatan Kulit (Tugas 3 Temu Kembali Informasi)

Prototipe Streamlit: query → embedding (Sentence Transformers) → cosine similarity → Top-K, dibandingkan dengan BM25, TF-IDF, dan Hybrid (RRF).
Koleksi: 195 artikel Wikipedia Bahasa Indonesia (CC BY-SA 4.0). Isi koleksi bukan saran medis.

| Berkas | Fungsi |
|---|---|
| `Tugas3_Semantic_Search.ipynb` | Notebook: embedding, pencarian, pembandingan, evaluasi |
| `app.py` | Prototipe Streamlit |
| `ir_core.py` | BM25, TF-IDF, RRF, chunking, metrik |
| `data/` | dataset, query, ground truth |
| `outputs/` | hasil notebook (embedding, tabel evaluasi, grafik) |

Jalankan lokal:
```bash
pip install -r requirements.txt
streamlit run app.py
```
