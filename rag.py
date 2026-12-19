"""Pipeline RAG: baca dokumen -> chunking -> embedding -> ChromaDB -> retrieval."""

import hashlib
import os
from functools import lru_cache
from pathlib import Path

import chromadb
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer

from chunking import chunk_markdown

load_dotenv()

BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"
DB_DIR = BASE_DIR / ".chroma"
COLLECTION_NAME = "perawatan_tanaman"

# Dokumen berbahasa Indonesia, jadi default-nya model embedding multibahasa.
EMBEDDING_MODEL = os.getenv(
    "EMBEDDING_MODEL",
    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
)
# Jarak cosine: makin kecil makin mirip. Potongan dengan jarak di atas batas
# ini dianggap tidak relevan. Sesuaikan lewat .env jika perlu.
MAX_DISTANCE = float(os.getenv("MAX_DISTANCE", "0.6"))


@lru_cache(maxsize=1)
def _model() -> SentenceTransformer:
    return SentenceTransformer(EMBEDDING_MODEL)


def _embed(texts: list[str]) -> list[list[float]]:
    return _model().encode(texts, normalize_embeddings=True).tolist()


def _load_chunks() -> tuple[list[dict], str]:
    files = sorted([*DATA_DIR.glob("*.md"), *DATA_DIR.glob("*.txt")])
    if not files:
        raise FileNotFoundError(
            f"Tidak ada dokumen .md atau .txt di folder {DATA_DIR}. "
            "Tambahkan dokumen perawatan tanaman terlebih dahulu."
        )

    chunks: list[dict] = []
    digest = hashlib.sha256(EMBEDDING_MODEL.encode())
    for path in files:
        text = path.read_text(encoding="utf-8")
        digest.update(path.name.encode())
        digest.update(text.encode())
        chunks.extend(chunk_markdown(text, source=path.name))
    return chunks, digest.hexdigest()


@lru_cache(maxsize=1)
def _collection():
    """Ambil koleksi ChromaDB. Indeks dibangun ulang otomatis jika dokumen berubah."""
    chunks, digest = _load_chunks()
    client = chromadb.PersistentClient(path=str(DB_DIR))

    collection = client.get_or_create_collection(
        COLLECTION_NAME, metadata={"hnsw:space": "cosine"}
    )
    if (collection.metadata or {}).get("digest") == digest and collection.count() > 0:
        return collection

    client.delete_collection(COLLECTION_NAME)
    collection = client.create_collection(
        COLLECTION_NAME, metadata={"hnsw:space": "cosine", "digest": digest}
    )
    texts = [c["text"] for c in chunks]
    collection.add(
        ids=[f"chunk-{i}" for i in range(len(chunks))],
        documents=texts,
        embeddings=_embed(texts),
        metadatas=[{"source": c["source"], "heading": c["heading"]} for c in chunks],
    )
    return collection


def reindex() -> int:
    """Paksa bangun ulang indeks (dipakai tombol di UI). Mengembalikan jumlah chunk."""
    _collection.cache_clear()
    try:
        chromadb.PersistentClient(path=str(DB_DIR)).delete_collection(COLLECTION_NAME)
    except Exception:
        pass  # koleksi belum ada, tidak masalah
    return _collection().count()


def retrieve(query: str, k: int = 4) -> list[dict]:
    """Cari k chunk terdekat. Setiap hasil punya flag 'relevant' berdasar MAX_DISTANCE."""
    collection = _collection()
    result = collection.query(
        query_embeddings=_embed([query]),
        n_results=min(k, collection.count()),
    )
    hits = []
    for text, meta, distance in zip(
        result["documents"][0], result["metadatas"][0], result["distances"][0]
    ):
        hits.append(
            {
                "text": text,
                "source": meta["source"],
                "heading": meta["heading"],
                "distance": float(distance),
                "relevant": float(distance) <= MAX_DISTANCE,
            }
        )
    return hits
