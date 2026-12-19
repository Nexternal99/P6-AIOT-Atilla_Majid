"""UI chat Streamlit untuk Asisten Perawatan Tanaman (RAG)."""

import re

import streamlit as st
from dotenv import load_dotenv

load_dotenv()

import llm  # noqa: E402
import rag  # noqa: E402

MAX_INPUT_CHARS = 1000

st.set_page_config(page_title="Asisten Perawatan Tanaman", page_icon="🌱")
st.title("🌱 Asisten Perawatan Tanaman")
st.caption("Tanya soal penyiraman, cahaya, pupuk, hama, dan penyakit tanaman. Jawaban diambil dari dokumen.")

if "messages" not in st.session_state:
    st.session_state.messages = []

with st.sidebar:
    st.header("Pengaturan")
    top_k = st.slider("Jumlah potongan dokumen (top-k)", 1, 8, 4)
    show_debug = st.checkbox("Tampilkan jarak kemiripan")
    if st.button("Bangun ulang indeks dokumen"):
        with st.spinner("Membangun indeks..."):
            try:
                total = rag.reindex()
                st.success(f"Indeks dibangun ulang: {total} potongan.")
            except Exception as e:
                st.error(f"Gagal membangun indeks: {e}")
    if st.button("Hapus percakapan"):
        st.session_state.messages = []
        st.rerun()
    st.divider()
    st.markdown(
        "**Contoh pertanyaan**\n"
        "- Seberapa sering menyiram lidah mertua?\n"
        "- Daun monstera menguning, kenapa?\n"
        "- Cara mengatasi kutu putih?\n"
        "- Bagaimana merawat anggrek bulan? *(tidak ada di dokumen)*\n"
        "- Siapa presiden Indonesia? *(di luar topik)*"
    )


def render_sources(sources: list[dict], debug: bool) -> None:
    if not sources:
        st.caption("Tidak ada sumber dokumen yang dikutip untuk jawaban ini.")
        return
    with st.expander(f"Sumber dokumen ({len(sources)})"):
        for s in sources:
            label = f"**[{s['n']}] {s['source']}** - {s['heading']}"
            if debug:
                label += f" (jarak {s['distance']:.2f})"
            st.markdown(label)
            snippet = s["text"]
            st.text(snippet if len(snippet) <= 400 else snippet[:400] + "...")


for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.write(message["content"])
        if message["role"] == "assistant":
            render_sources(message.get("sources", []), show_debug)

prompt = st.chat_input("Tanyakan soal perawatan tanaman...")

if prompt is not None:
    prompt = prompt.strip()
    if not prompt:
        st.warning("Pertanyaan tidak boleh kosong.")
    elif len(prompt) > MAX_INPUT_CHARS:
        st.warning(f"Pertanyaan terlalu panjang (maksimal {MAX_INPUT_CHARS} karakter).")
    else:
        with st.chat_message("user"):
            st.write(prompt)

        with st.chat_message("assistant"):
            with st.spinner("Mencari di dokumen..."):
                try:
                    all_hits = rag.retrieve(prompt, k=top_k)
                    hits = [h for h in all_hits if h["relevant"]]
                    history = [
                        {"role": m["role"], "content": m["content"]}
                        for m in st.session_state.messages
                    ]
                    reply = llm.answer(prompt, hits, history)
                except (RuntimeError, FileNotFoundError) as e:
                    st.error(str(e))
                    reply = None
                except Exception as e:  # kesalahan jaringan, API key salah, dll.
                    st.error(f"Terjadi kesalahan saat memproses pertanyaan: {e}")
                    reply = None

            if reply is not None:
                st.write(reply)
                # Tampilkan hanya sumber yang benar-benar dikutip jawaban, mis. [1].
                cited = {int(n) for n in re.findall(r"\[(\d+)\]", reply)}
                hits = [{**h, "n": i} for i, h in enumerate(hits, 1) if i in cited]
                render_sources(hits, show_debug)
                if show_debug:
                    st.caption(
                        "Jarak semua kandidat: "
                        + ", ".join(f"{h['distance']:.2f}" for h in all_hits)
                        + f" (batas relevan {rag.MAX_DISTANCE})"
                    )
                st.session_state.messages.append({"role": "user", "content": prompt})
                st.session_state.messages.append(
                    {"role": "assistant", "content": reply, "sources": hits}
                )
