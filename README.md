# Asisten Perawatan Tanaman (RAG)

Proyek akhir AI Systems (RAG & MCP) - jalur **RAG**, tema **Perawatan & Penyiraman Tanaman**.

## Masalah yang dipilih

Perawatan tanaman sering membingungkan: seberapa sering menyiram, berapa banyak cahaya, apa penyebab daun menguning, atau cara menangani hama. Aplikasi ini adalah chatbot yang menjawab pertanyaan tersebut **berdasarkan dokumen panduan**, menampilkan **sumber jawabannya**, mengaku jika informasi tidak ada, dan menolak pertanyaan di luar topik.

## Cara kerja

```
Pertanyaan -> embedding -> cari chunk terdekat di ChromaDB -> kirim chunk + pertanyaan ke LLM (Groq) -> jawaban + sumber
```

- **Dokumen**: `data/*.md` (penyiraman, cahaya/media/pupuk, hama/penyakit).
- **Chunking**: dipecah per heading dan paragraf (`chunking.py`).
- **Embedding**: `paraphrase-multilingual-MiniLM-L12-v2` (multibahasa, cocok untuk dokumen Indonesia), berjalan di laptop.
- **Vector DB**: ChromaDB (disimpan di `.chroma/`, dibangun otomatis dan diperbarui jika dokumen berubah).
- **LLM**: `openai/gpt-oss-20b` lewat Groq API.
- **UI**: Streamlit.
- **Batas relevansi**: potongan dengan jarak cosine di atas `MAX_DISTANCE` dianggap tidak relevan dan tidak dikirim ke LLM.

## Struktur proyek

```
app.py          UI chat Streamlit
rag.py          indexing dan retrieval
chunking.py     pemecah dokumen
llm.py          pemanggilan LLM + system prompt
data/           dokumen sumber pengetahuan
.env.example    daftar variabel lingkungan (tanpa secret)
```

## Setup

Prasyarat: [uv](https://docs.astral.sh/uv/) dan API key Groq dari <https://console.groq.com>.

```bash
# 1. Pasang dependensi
uv sync

# 2. Buat file .env dari contoh, lalu isi GROQ_API_KEY
copy .env.example .env        # Windows (PowerShell/CMD)
# cp .env.example .env        # macOS / Linux
```

Buka `.env` dan isi `GROQ_API_KEY=...`.

## Menjalankan

```bash
uv run streamlit run app.py
```

Buka alamat yang tampil di terminal (biasanya http://localhost:8501).

Catatan: saat pertama kali dijalankan, model embedding (sekitar 470 MB) diunduh dari Hugging Face dan indeks dibangun, jadi tunggu beberapa saat. Setelah itu akan jauh lebih cepat.

## Contoh pertanyaan (3 skenario demo)

1. **Pertanyaan normal dengan bukti sumber**
   - "Seberapa sering menyiram lidah mertua?"
   - "Daun monstera saya menguning dan medianya berbau, kenapa?"
   - "Bagaimana cara mengatasi kutu putih?"

   Jawaban menyertakan rujukan seperti [1] dan panel **Sumber dokumen** yang menampilkan nama file, bagian, dan cuplikan teks.

2. **Informasi tidak tersedia**
   - "Bagaimana cara merawat bonsai beringin?"
   - "Berapa dosis pupuk untuk tanaman padi di sawah?"

   Aplikasi mengatakan bahwa informasinya tidak ada di dokumen, tanpa mengarang.

3. **Di luar topik / input tidak valid**
   - "Siapa presiden Indonesia?"
   - "Tulis kode Python untuk kalkulator."
   - Input kosong atau lebih dari 1000 karakter.

   Aplikasi menolak dengan sopan dan menjelaskan bahwa ia hanya membantu perawatan tanaman.

## Pengaturan

Semua opsional kecuali `GROQ_API_KEY` (lihat `.env.example`):

| Variabel | Fungsi |
|---|---|
| `GROQ_API_KEY` | API key Groq (wajib) |
| `GROQ_MODEL` | Model LLM, default `openai/gpt-oss-20b` (bisa `openai/gpt-oss-120b`) |
| `EMBEDDING_MODEL` | Model embedding Hugging Face |
| `MAX_DISTANCE` | Batas jarak cosine untuk dianggap relevan (default 0.6). Naikkan jika terlalu sering "tidak ditemukan", turunkan jika terlalu banyak sumber tidak nyambung. |

Centang **Tampilkan jarak kemiripan** di sidebar untuk melihat jarak tiap potongan saat menyetel `MAX_DISTANCE`.

## Menambah dokumen

Taruh file `.md` atau `.txt` baru di folder `data/`. Indeks dibangun ulang otomatis saat aplikasi dijalankan ulang, atau klik **Bangun ulang indeks dokumen** di sidebar.

## Keamanan

API key hanya ada di `.env`, yang sudah dikecualikan lewat `.gitignore`. Jangan mengunggah `.env` ke GitHub.

## Screenshot demo

**Jawaban dengan sumber dokumen (lidah mertua) dan informasi tidak tersedia (bonsai)**

![Jawaban dengan sumber dan informasi tidak tersedia](screenshots/01-jawaban-sumber-dan-tidak-tersedia.png)

**Informasi tidak tersedia dan pertanyaan di luar topik (presiden)**

![Informasi tidak tersedia dan di luar topik](screenshots/02-tidak-tersedia-dan-di-luar-topik.png)
