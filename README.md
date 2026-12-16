# Pencarian Semantik Kesehatan Kulit - Prototipe Information Retrieval

![Python](https://img.shields.io/badge/Python-3.12-blue)
![Streamlit](https://img.shields.io/badge/Framework-Streamlit-red)
![Library](https://img.shields.io/badge/Model-Sentence_Transformers-teal)
![Dataset](https://img.shields.io/badge/Data-Wikipedia_ID-lightgrey)

Prototipe sistem Temu Kembali Informasi (Information Retrieval) berbasis Semantic Search menggunakan model Sentence Transformers dan Cosine Similarity pada koleksi 195 artikel kesehatan kulit dari Wikipedia Bahasa Indonesia. Aplikasi ini membandingkan hasil pencarian berbasis vektor dengan metode leksikal klasik (BM25 dan TF-IDF) serta penggabungan peringkat Hybrid Search (Reciprocal Rank Fusion).

- **Live Demo Aplikasi**: [Buka Prototipe Streamlit](https://GANTI-DENGAN-LINK-STREAMLIT-ANDA.streamlit.app)
- **Repositori Kode Sumber**: [tugas3-semantic-search-kulit](https://github.com/Ika-byte/tugas3-semantic-search-kulit)

---

## Daftar Isi

1. [Latar Belakang & Tujuan](#latar-belakang--tujuan)
2. [Fitur Utama Prototipe](#fitur-utama-prototipe)
3. [Metode & Model yang Digunakan](#metode--model-yang-digunakan)
4. [Preview Tampilan Antarmuka (Interface)](#preview-tampilan-antarmuka-interface)
5. [Hasil Evaluasi & Visualisasi](#hasil-evaluasi--visualisasi)
6. [Teknologi & Pustaka](#teknologi--pustaka)
7. [Struktur Direktori Proyek](#struktur-direktori-proyek)
8. [Panduan Menjalankan Proyek Secara Lokal](#panduan-menjalankan-proyek-secara-lokal)
9. [Penulis](#penulis)

---

## Latar Belakang & Tujuan

Sistem temu kembali informasi berbasis pencocokan kata kunci (lexical matching) seperti BM25 dan TF-IDF sering mengalami kendala ketika pengguna menuliskan pertanyaan menggunakan kalimat sehari-hari atau sinonim yang tidak muncul secara persis di dalam teks dokumen.

### Tujuan Pengembangan Prototipe:
- **Pencarian Berbasis Makna**: Menerapkan representasi vektor padat (dense embedding) untuk menangkap kedekatan semantik antara query pengguna dan potongan teks artikel.
- **Komparasi Metode**: Menyediakan tampilan perbandingan langsung antara pendekatan leksikal klasik (BM25, TF-IDF), pencarian semantik (Semantic Search), dan gabungan keduanya (Hybrid RRF).
- **Transparansi Peringkat**: Menampilkan skor kemiripan, potongan paragraf (passage) terbaik, penanda kecocokan kata, serta alur perhitungan vektor di balik layar.
- **Evaluasi Kuantitatif**: Mengukur performa seluruh metode secara konsisten pada 20 query uji menggunakan metrik P@5, R@5, MRR, MAP@10, dan nDCG@10.

---

## Fitur Utama Prototipe

- **Input Query Bebas & Contoh Cepat**: Pengguna dapat mengetik pertanyaan secara bebas atau memilih salah satu dari 8 contoh query yang tersedia.
- **Pemilihan Metode & Model Embedding**: Mendukung perpindahan metode (Semantic Search, BM25, TF-IDF + Cosine, Hybrid RRF) serta pilihan 3 model embedding melalui panel samping.
- **Pengaturan Lanjutan**: Pengguna dapat mengatur jumlah hasil (Top-K), jenis representasi dokumen (chunk terbaik atau 512 token awal), konstanta RRF, serta menampilkan label ground truth.
- **Komparasi 3 Metode Berdampingan**: Menampilkan daftar peringkat Top-K dari BM25, Semantic Search, dan Hybrid RRF dalam tiga kolom sejajar beserta jumlah irisan dokumennya.
- **Penjelasan Langkah Kerja**: Menguraikan 6 tahap pemrosesan mulai dari teks query, vektor embedding, perhitungan cosine similarity, hingga penggabungan skor RRF.
- **Dashboard Evaluasi**: Menyajikan grafik batang interaktif, tabel metrik rata-rata (seluruh query, query kata kunci, dan query parafrase), hasil ablasi, serta plot PCA.

---

## Metode & Model yang Digunakan

### 1. Semantic Search (Sentence Transformers)
Dokumen dipecah menjadi beberapa potongan (chunk) agar sesuai dengan batas panjang token model, lalu diubah menjadi vektor ternormalisasi. Skor dokumen dihitung berdasarkan nilai cosine similarity tertinggi di antara seluruh potongan dokumen tersebut.
- **Model Utama**: `intfloat/multilingual-e5-small` (dimensi 384)
- **Model Pembanding 1**: `intfloat/multilingual-e5-base` (dimensi 768)
- **Model Pembanding 2**: `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` (dimensi 384)

---

### 2. Metode Leksikal Klasik (Pembanding)
Teks melewati tahap prapemrosesan Bahasa Indonesia meliputi case folding, penghapusan tanda baca dan stopword, serta stemming menggunakan pustaka Sastrawi.
- **BM25**: Menggunakan parameter standar $k_1 = 1.2$ dan $b = 0.75$.
- **TF-IDF + Cosine Similarity**: Pembobotan term berbasis frekuensi kemunculan dan inverse document frequency.

---

### 3. Hybrid Search (Reciprocal Rank Fusion)
Menggabungkan daftar peringkat dari BM25 dan Semantic Search menggunakan rumus $RRF(d) = \sum \frac{1}{k + \text{peringkat}_i(d)}$ dengan nilai default $k = 60$ untuk menyeimbangkan ketepatan kata kunci dan pemahaman konteks.

---

## Preview Tampilan Antarmuka (Interface)

Berikut adalah dokumentasi tangkapan layar dari antarmuka prototipe yang telah di-deploy pada Streamlit Cloud:

### 1. Tab Hasil Pencarian & Penjelasan Relevansi
Menampilkan kartu ringkasan performa query, daftar peringkat dokumen, skor kemiripan, highlight kata yang cocok, serta potongan teks (passage) yang paling relevan.

<img width="947" height="495" alt="ss_bandingkan" src="https://github.com/user-attachments/assets/7214b3db-2bd5-4560-9a3d-96491f474206" />

---

### 2. Tab Bandingkan 3 Metode
Membandingkan peringkat Top-K antara BM25, Semantic Search, dan Hybrid RRF secara berdampingan untuk mengamati perbedaan hasil temu kembali.

<img width="945" height="492" alt="ss_carakerja" src="https://github.com/user-attachments/assets/55bc479e-6e54-4845-a391-1177896acba6" />

---

### 3. Tab Cara Kerja Sistem
Menampilkan rincian tahapan pemrosesan dari teks query menjadi vektor embedding, 3 potongan dokumen dengan skor tertinggi, hingga perhitungan skor akhir.

<img width="942" height="491" alt="ss_hasil" src="https://github.com/user-attachments/assets/fb020d6e-93d6-41ea-8cac-e8e7af687c06" />

---

## Hasil Evaluasi & Visualisasi

Evaluasi dilakukan pada 20 query uji (15 query kata kunci dan 5 query parafrase) dengan ground truth yang sama untuk seluruh metode:

### 1. Perbandingan Metrik Rata-Rata Seluruh Metode
![Grafik Perbandingan Metrik](grafik_metrik.png)

---

### 2. Nilai Average Precision (AP@10) per Query
![Grafik AP per Query](grafik_ap_per_query.png)

---

### 3. Visualisasi Ruang Embedding Dokumen (PCA 2-D)
![Ruang Embedding PCA](pca_embedding.png)

---

## Teknologi & Pustaka

| Kategori | Teknologi / Pustaka | Keterangan |
| :--- | :--- | :--- |
| **Bahasa Pemrograman** | Python 3.12 | Bahasa utama pengembangan sistem dan eksperimen |
| **Antarmuka Web** | Streamlit | Penyusun antarmuka aplikasi web interaktif |
| **Model Embedding** | Sentence Transformers, PyTorch | Ekstraksi vektor representasi teks multibahasa |
| **Pemrosesan Teks** | Sastrawi, Scikit-Learn | Stemming Bahasa Indonesia dan perhitungan TF-IDF |
| **Pengolahan & Visualisasi** | Pandas, NumPy, Altair | Manipulasi dataset, operasi matriks, dan grafik interaktif |
| **Deployment** | GitHub & Streamlit Cloud | Hosting repositori kode dan publikasi aplikasi web |

---

## Struktur Direktori Proyek

```text
tugas3-semantic-search-kulit/
│
├── app.py                               # Kode utama aplikasi web Streamlit
├── ir_core.py                           # Modul preprocessing, BM25, TF-IDF, dan RRF
├── Tugas3_Semantic_Search.ipynb         # Notebook eksperimen, ekstraksi embedding, dan evaluasi
├── requirements.txt                     # Daftar pustaka Python untuk deployment
├── config.toml                          # Konfigurasi tema tampilan Streamlit
│
├── dataset_crawling_ir.csv              # Dataset 195 artikel kesehatan kulit Wikipedia ID
├── dataset_preprocessed.csv             # Hasil preprocessing dan tokenisasi dokumen
├── queries.csv                          # Daftar 20 query uji beserta ground truth relevansi
├── run_info.json                        # Metadata model, dimensi vektor, dan versi pustaka
│
├── e5-small_chunks.npy / .csv           # Indeks embedding dan potongan teks model e5-small
├── e5-base_chunks.npy / .csv            # Indeks embedding dan potongan teks model e5-base
├── minilm-multi_chunks.npy / .csv       # Indeks embedding dan potongan teks model MiniLM
│
├── hasil_metrik_rata2_semua.csv         # Rekap metrik rata-rata 20 query
├── hasil_metrik_rata2_kata_kunci.csv    # Rekap metrik khusus query kata kunci (Q1-Q15)
├── hasil_metrik_rata2_parafrase.csv     # Rekap metrik khusus query parafrase (Q16-Q20)
├── hasil_ablasi_agregasi.csv            # Hasil perbandingan representasi dokumen
│
├── grafik_metrik.png                    # Grafik perbandingan metrik evaluasi
├── grafik_ap_per_query.png              # Grafik nilai AP@10 per query
├── pca_embedding.png                    # Visualisasi sebaran vektor dokumen (PCA)
│
├── ss_hasil.png                         # Screenshot antarmuka tab Hasil
├── ss_bandingkan.png                    # Screenshot antarmuka tab Bandingkan 3 Metode
├── ss_carakerja.png                     # Screenshot antarmuka tab Cara Kerja
└── README.md                            # Dokumentasi proyek


Penulis
- Nama: Ika Kurniati
- NIM: 202310370311381
- Program Studi: Informatika — Universitas Muhammadiyah Malang
- Mata Kuliah: Temu Kembali Informasi (Tugas 3)
- Catatan: Dataset berasal dari Wikipedia Bahasa Indonesia (lisensi CC BY-SA 4.0) dan hanya digunakan untuk keperluan akademik, bukan sebagai saran medis.
bagian penulis ini ditaru dimana
