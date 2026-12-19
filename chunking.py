"""Memecah dokumen Markdown menjadi potongan (chunk) per bagian/heading.

Modul ini sengaja tidak memakai library berat agar mudah diuji.
"""

import re


def chunk_markdown(text: str, source: str, max_chars: int = 800) -> list[dict]:
    """Pecah teks Markdown menjadi chunk.

    - Teks dipisah per heading (baris yang diawali '#').
    - Di dalam satu heading, paragraf digabung sampai mendekati max_chars.
    - Setiap chunk membawa nama file (source) dan heading terdekat.
    """
    sections: list[tuple[str, str]] = []
    heading = ""
    buf: list[str] = []

    for line in text.splitlines():
        if line.startswith("#"):
            body = "\n".join(buf).strip()
            if body:
                sections.append((heading, body))
            heading = line.lstrip("#").strip()
            buf = []
        else:
            buf.append(line)
    body = "\n".join(buf).strip()
    if body:
        sections.append((heading, body))

    chunks: list[dict] = []
    for heading, body in sections:
        paragraphs = [p.strip() for p in re.split(r"\n\s*\n", body) if p.strip()]
        current = ""
        for paragraph in paragraphs:
            if current and len(current) + len(paragraph) + 2 > max_chars:
                chunks.append(_make_chunk(source, heading, current))
                current = paragraph
            else:
                current = f"{current}\n\n{paragraph}" if current else paragraph
        if current:
            chunks.append(_make_chunk(source, heading, current))

    return chunks


def _make_chunk(source: str, heading: str, body: str) -> dict:
    # Heading ikut di teks agar ikut terbaca oleh model embedding dan LLM.
    text = f"{heading}\n{body}" if heading else body
    return {"source": source, "heading": heading or "(tanpa judul)", "text": text}
