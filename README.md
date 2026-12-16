<img width="942" height="491" alt="ss_hasil" src="https://github.com/user-attachments/assets/8777d3b3-fb7d-4f24-aed5-7692af1f6c6b" />
<img width="945" height="492" alt="ss_carakerja" src="https://github.com/user-attachments/assets/53553970-6866-430d-a5c6-8e49d39b35f7" />
<img width="947" height="495" alt="ss_bandingkan" src="https://github.com/user-attachments/assets/9752570b-ef2b-488f-b3fc-e5cd85d8609a" />
# Pencarian Semantik Kesehatan Kulit (Semantic Search IR)

![Python](https://img.shields.io/badge/Python-3.12-1F6F6A?style=for-the-badge&logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-App-D9776B?style=for-the-badge&logo=streamlit&logoColor=white)
![Sentence Transformers](https://img.shields.io/badge/Sentence_Transformers-Embeddings-2F8F87?style=for-the-badge)

Prototipe sistem **Temu Kembali Informasi (Information Retrieval)** berbasis **Semantic Search** menggunakan *Sentence Transformers* dan *Cosine Similarity* pada **195 artikel Wikipedia Bahasa Indonesia** bertema kesehatan kulit. Sistem ini membandingkan kinerja pencarian semantik melawan metode leksikal klasik (**BM25**, **TF-IDF + Cosine**) serta pendekatan gabungan **Hybrid Search (Reciprocal Rank Fusion / RRF)**.

**Live Demo Prototipe:** [Buka Aplikasi Streamlit](https://GANTI-DENGAN-LINK-STREAMLIT-ANDA.streamlit.app)

---

## Fitur Utama Prototipe

- **Pencarian Bahasa Sehari-hari:** Mengubah query pengguna menjadi vektor *embedding* dan mencocokkannya dengan potongan (*chunk*) dokumen menggunakan *Cosine Similarity*.
- **Multi-Model Embedding:** Mendukung perbandingan 3 model pra-latih (`e5-small`, `e5-base`, dan `minilm-multi`).
- **Komparasi 3 Metode Berdampingan:** Menampilkan hasil **BM25**, **Semantic Search**, dan **Hybrid (RRF)** secara paralel untuk melihat irisan maupun perbedaan dokumen yang ditemukan.
- **Transparansi Skor & Alasan Ditemukan:** Dilengkapi penanda kecocokan kata kunci (*highlight*), indikator kedekatan vektor, nilai skor kemiripan, serta visualisasi langkah kerja sistem dari *query* hingga *ranking*.
- **Evaluasi Kuantitatif Lengkap:** Grafik interaktif dan tabel metrik evaluasi (`P@5`, `R@5`, `MRR`, `MAP@10`, `nDCG@10`) pada 20 query uji.

---

## Tampilan Aplikasi

### 1. Tab Hasil Pencarian & Penjelasan Relevansi
Menampilkan ringkasan metrik query, peringkat dokumen, skor kemiripan, serta potongan teks yang relevan.
![Tampilan Tab Hasil](ss_hasil.png)

### 2. Perbandingan 3 Metode (BM25 vs Semantic vs Hybrid RRF)
Membandingkan Top-K hasil pencarian antara metode berbasis kata kunci dan berbasis makna vektor secara berdampingan.
![Perbandingan 3 Metode](ss_bandingkan.png)

### 3. Alur Cara Kerja Sistem
Menjelaskan proses konversi query ke vektor embedding, perhitungan dot-product/cosine similarity, hingga penggabungan peringkat RRF.
![Cara Kerja Sistem](ss_carakerja.png)

---

## Hasil Evaluasi & Visualisasi

| Grafik Perbandingan Metrik (20 Query) | Ruang Embedding Dokumen (PCA 2D) |
| :---: | :---: |
| ![Grafik Metrik](grafik_metrik.png) | ![PCA Embedding](pca_embedding.png) |

---

## Struktur Repositori

- `app.py` — Antarmuka utama aplikasi web interaktif berbasis Streamlit.
- `ir_core.py` — Implementasi algoritma pemrosesan teks (Sastrawi), BM25, TF-IDF, dan Reciprocal Rank Fusion (RRF).
- `Tugas3_Semantic_Search.ipynb` — Notebook eksperimen lengkap (ekstraksi embedding, ablasi chunking, dan evaluasi metrik).
- `dataset_crawling_ir.csv` & `queries.csv` — Korpus 195 artikel kesehatan kulit Wikipedia ID dan 20 query uji beserta *ground truth*.
- `requirements.txt` — Daftar pustaka Python untuk menjalankan aplikasi.

---

## Cara Menjalankan Secara Lokal

```bash
# 1. Clone repositori ini
git clone [https://github.com/Ika-byte/tugas3-semantic-search-kulit.git](https://github.com/Ika-byte/tugas3-semantic-search-kulit.git)
cd tugas3-semantic-search-kulit

# 2. Instal dependensi
pip install -r requirements.txt

# 3. Jalankan aplikasi Streamlit
streamlit run app.py
