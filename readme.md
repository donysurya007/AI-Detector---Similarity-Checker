# AI Detector & Similarity Checker

Aplikasi web berbasis Python dan Streamlit untuk mendeteksi kemungkinan teks buatan AI (**AI Text Detector**) sekaligus mengukur tingkat kemiripan serta indikasi parafrase antar dokumen (**AI Similarity Checker**). Dirancang dengan prinsip *KISS (Keep It Simple, Stupid)* sehingga seluruh logika utama berjalan dari satu file mandiri (`app.py`).

## Fitur Utama

- **AI Text Detector:** Menganalisis teks menggunakan metode stilometri (*burstiness*, variasi kosakata/TTR, pengulangan frasa) maupun *perplexity* berbasis model bahasa *transformer* (`cahya/gpt2-small-indonesian-522M` untuk Bahasa Indonesia dan `gpt2` untuk Bahasa Inggris).
- **AI Similarity Checker:** Membandingkan dua dokumen secara leksikal (*TF-IDF Cosine Similarity*) atau semantik (*Sentence Embeddings* multibahasa), lengkap dengan daftar pasangan kalimat yang paling mirip.
- **Multi-Format Dokumen:** Mendukung unggah file `.pdf`, `.docx`, `.doc`, dan `.txt`, serta input tempel teks langsung.
- **Mode Otomatis (`auto`):** Tetap berjalan lancar secara *offline* dengan mode ringan apabila pustaka *deep learning* belum terpasang.

## Prasyarat Sistem

- **Python 3.10** atau lebih baru (`python --version`)
- **pip** (pengelola paket Python)
- **Opsional (khusus file `.doc` lama):** [LibreOffice](https://www.libreoffice.org/) atau `antiword` terpasang di sistem agar file Word 97–2003 (`.doc`) dapat dikonversi ke teks. File `.docx`, `.pdf`, dan `.txt` tidak memerlukan perangkat lunak tambahan.

## Persiapan & Instalasi

### 1. Siapkan Direktori Proyek

Pastikan file `app.py` dan `requirements.txt` berada di dalam satu folder proyek yang sama, misalnya `E:\klien\similiarity\`.

### 2. Buat & Aktifkan Virtual Environment

Disarankan menggunakan *virtual environment* agar dependensi proyek terisolasi rapi.

**Windows (PowerShell / CMD):**

```powershell
python -m venv .venv
.venv\Scripts\activate
```

**macOS / Linux:**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Instal Dependensi

#### Opsi A: Instalasi Ringan (Mode Heuristik & Leksikal)

Cocok jika Anda ingin langsung menjalankan aplikasi dengan ukuran instalasi minimal:

```bash
pip install streamlit pypdf python-docx
```

#### Opsi B: Instalasi Penuh (Direkomendasikan — Termasuk Mode Transformer & Semantik)

Pastikan isi `requirements.txt` Anda mencakup seluruh paket berikut:

```text
streamlit>=1.32.0
pypdf>=4.0.0
python-docx>=1.1.0
transformers>=4.40.0
torch>=2.2.0
sentence-transformers>=2.6.0
```

Lalu jalankan:

```bash
pip install -r requirements.txt
```

> **Catatan:** Paket `torch` dan `transformers` berukuran sekitar 1–2 GB saat diunduh. Pada penggunaan pertama mode `transformer` atau `semantic`, model dari Hugging Face akan diunduh satu kali ke *cache* lokal Anda dan disimpan untuk pemakaian berikutnya.

## Menjalankan Aplikasi

Dari dalam folder proyek (dengan *virtual environment* aktif), jalankan perintah berikut:

```bash
streamlit run app.py
```

Setelah dijalankan, terminal akan menampilkan alamat lokal (umumnya `http://localhost:8501`) dan membuka antarmuka web secara otomatis di browser Anda.

## Panduan Mode Analisis

| Fitur | Mode | Cara Kerja | Kapan Digunakan |
| :--- | :--- | :--- | :--- |
| AI Text Detector | `heuristic` | Variasi panjang kalimat (*burstiness*) & kekayaan kosakata (TTR) | Cek cepat tanpa mengunduh model AI |
| AI Text Detector | `transformer` | Menghitung *perplexity* kalimat dengan model GPT-2 (ID/EN) | Akurasi lebih tinggi untuk teks panjang maupun pendek |
| AI Similarity Checker | `lexical` | *TF-IDF + Cosine Similarity* (pencocokan kata & frasa) | Mendeteksi salin-tempel kata yang persis sama |
| AI Similarity Checker | `semantic` | *Multilingual Sentence Embeddings* (kemiripan makna) | Mendeteksi parafrase dan kemiripan gagasan lintas kalimat |
| Keduanya | `auto` | Memakai `transformer`/`semantic` jika tersedia, otomatis turun ke mode ringan jika belum | Pilihan bawaan (*default*) yang aman di semua perangkat |

## Troubleshooting

- **`ModuleNotFoundError: No module named ...`:** Pastikan *virtual environment* (`.venv`) sudah aktif sebelum menjalankan `streamlit run app.py` dan seluruh paket di `requirements.txt` telah terinstal.
- **Pesan `UNEXPECTED: transformer.h.{0...11}.attn.masked_bias` di terminal:** Ini adalah pesan informasi normal dari `transformers` saat memuat *checkpoint* GPT-2 dan aman untuk diabaikan.
- **Skor `Perplexity` sangat tinggi (> 150) pada teks Bahasa Indonesia:** Pastikan pilihan **Model Bahasa** di antarmuka diatur ke **Bahasa Indonesia (`cahya/gpt2-small-indonesian-522M`)**, bukan `gpt2` (khusus Bahasa Inggris).
- **Gagal membaca file `.doc`:** Konversikan file `.doc` menjadi `.docx` atau `.pdf` terlebih dahulu, atau pasang LibreOffice di komputer Anda.
