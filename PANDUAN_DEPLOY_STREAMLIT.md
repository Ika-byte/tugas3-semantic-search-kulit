# Menjalankan & membuat tautan prototipe Streamlit

## A. Jalankan di komputer sendiri
```bash
cd folder-ini
pip install -r requirements.txt
streamlit run app.py          # otomatis terbuka di http://localhost:8501
```
Query pertama agak lama karena model diunduh sekali dari Hugging Face.

## B. Buat tautan publik (Streamlit Community Cloud, gratis) -> kolom "Link prototipe"
1. Buat akun di https://github.com, lalu **New repository** bernama `tugas3-semantic-search-kulit` (Public).
2. **Add file -> Upload files**: seret SEMUA isi folder ini (`app.py`, `ir_core.py`, `requirements.txt`, `README.md`, `Tugas3_Semantic_Search.ipynb`, folder `data`, `outputs`, dan `.streamlit` bila terlihat) -> *Commit changes*.
   Repo ini sekaligus menjadi **Link source code** (kolom E).
3. Buka https://share.streamlit.io -> *Continue with GitHub* -> **Create app** -> pilih repo tadi, Branch `main`, Main file path `app.py`.
   Pada *Advanced settings* pilih Python 3.12 -> **Deploy**.
4. Tunggu ±5–10 menit (menginstal PyTorch & model). Tautannya berbentuk `https://<nama-app>.streamlit.app` -> tempel di kolom **Link prototipe**.
5. Aplikasi gratis akan "tidur" bila lama tidak dibuka; buka tautannya sehari sebelum dikumpulkan dan klik *Wake up* bila diminta.

Jika deploy gagal, buka **Manage app -> Logs** dan kirim isinya ke chat. Jika memori habis saat memilih model `e5-base`, gunakan `e5-small` (default).
