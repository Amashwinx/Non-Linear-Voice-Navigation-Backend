from __future__ import annotations
from pathlib import Path
import re
import pickle
import faiss
from sentence_transformers import SentenceTransformer


SECTION_RE = re.compile(r"^\s*\[(\d{1,3})\]\s*(.+?)\s*$")


def build_temp_index_from_txt(txt_path: str, out_dir: str, max_chars: int = 800) -> dict:
    """
    Reads a Sinhala .txt file, chunks it, embeds chunks, builds FAISS index.

    ✅ TXT Sections supported:
      - Detect headings like: [01] හැදින්වීම
      - Each chunk is tagged with meta[i]["section"] so VoiceNavigator section commands work.

    Saves:
      out_dir/faiss_index.bin
      out_dir/metadata.pkl

    Returns basic info for UI.
    """
    txt_path = Path(txt_path)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    raw = txt_path.read_text(encoding="utf-8", errors="ignore").strip()
    if not raw:
        raise ValueError("TXT file is empty")

    lines = [ln.rstrip() for ln in raw.splitlines()]

    # -------------------------------------------------
    # 1) Parse into SECTION BLOCKS using [01] style headings
    # -------------------------------------------------
    blocks = []  # list of dicts: {section, text}
    cur_section = "SECTION_START"
    buf = []

    def flush():
        nonlocal buf, cur_section, blocks
        text = "\n".join(buf).strip()
        if text:
            blocks.append({"section": cur_section, "text": text})
        buf = []

    for ln in lines:
        m = SECTION_RE.match(ln.strip())
        if m:
            # new section begins -> flush previous
            flush()
            sec_num = m.group(1)
            sec_title = m.group(2).strip()
            cur_section = f"[{sec_num}] {sec_title}"
            continue

        buf.append(ln)

    flush()

    # -------------------------------------------------
    # 2) Chunk each section block into <= max_chars chunks
    #    Keep the same section label for those chunks
    # -------------------------------------------------
    chunks = []
    chunk_sections = []

    for b in blocks:
        sec = b["section"]
        # paragraph-ish split
        paras = [p.strip() for p in re.split(r"\n\s*\n", b["text"]) if p.strip()]

        acc = ""
        for p in paras:
            if len(acc) + len(p) + 1 <= max_chars:
                acc = (acc + " " + p).strip()
            else:
                if acc:
                    chunks.append(acc)
                    chunk_sections.append(sec)
                acc = p

        if acc:
            chunks.append(acc)
            chunk_sections.append(sec)

    if not chunks:
        raise ValueError("No chunks produced from TXT")

    # -------------------------------------------------
    # 3) Embed + FAISS
    # -------------------------------------------------
    model = SentenceTransformer("sentence-transformers/paraphrase-multilingual-mpnet-base-v2")
    embs = model.encode(chunks, convert_to_numpy=True, show_progress_bar=True)

    dim = embs.shape[1]
    index = faiss.IndexFlatIP(dim)
    faiss.normalize_L2(embs)
    index.add(embs)

    faiss.write_index(index, str(out_dir / "faiss_index.bin"))

    # -------------------------------------------------
    # 4) Metadata (match VoiceNavigator schema)
    # -------------------------------------------------
    meta = []
    for i, c in enumerate(chunks):
        meta.append({
            "chunk": c,                          # ✅ required by VoiceNavigator
            "page": None,
            "chunk_in_page": None,               # VoiceNavigator prints chunk_in_page
            "section": chunk_sections[i],        # ✅ REAL section label
            "source": str(txt_path),
            "chunk_id": i
        })

    with open(out_dir / "metadata.pkl", "wb") as f:
        pickle.dump(meta, f)

    return {"chunks": len(chunks), "dim": dim, "out_dir": str(out_dir)}