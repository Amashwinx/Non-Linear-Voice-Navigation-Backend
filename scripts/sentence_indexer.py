from __future__ import annotations
from pathlib import Path
import re
import pickle
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer

SECTION_RE = re.compile(r"^\s*\[(\d{1,3})\]\s*(.+?)\s*$")

# Sinhala/English sentence split (good starter for PP2)
SENT_SPLIT = re.compile(r"(?<=[\.\?\!\:\;。])\s+|\n+")


def build_sentence_index_from_txt(txt_path: str, out_dir: str, min_len: int = 12) -> dict:
    """
    Builds a Sentence-level FAISS index for TXT.

    Saves:
      out_dir/sent_index.bin
      out_dir/sent_meta.pkl

    Each meta row:
      { sentence_id, text, section, source }
    """
    txt_path = Path(txt_path)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    raw = txt_path.read_text(encoding="utf-8", errors="ignore").strip()
    if not raw:
        raise ValueError("TXT file is empty")

    lines = [ln.rstrip() for ln in raw.splitlines()]

    # -----------------------------------------
    # 1) Parse into SECTION BLOCKS using [01] headings
    # -----------------------------------------
    blocks = []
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
            flush()
            sec_num = m.group(1)
            sec_title = m.group(2).strip()
            cur_section = f"[{sec_num}] {sec_title}"
            continue
        buf.append(ln)

    flush()

    # -----------------------------------------
    # 2) Split each block into SENTENCES
    # -----------------------------------------
    sentences = []
    sent_sections = []

    def clean(s: str) -> str:
        s = (s or "").strip()
        s = re.sub(r"\s+", " ", s)
        return s

    for b in blocks:
        sec = b["section"]
        text = clean(b["text"])
        if not text:
            continue

        parts = [clean(x) for x in SENT_SPLIT.split(text)]
        parts = [p for p in parts if p and len(p) >= min_len]

        for p in parts:
            sentences.append(p)
            sent_sections.append(sec)

    if not sentences:
        raise ValueError("No sentences produced (check min_len or punctuation)")

    # -----------------------------------------
    # 3) Embed + FAISS (cosine = IP + normalize)
    # -----------------------------------------
    model = SentenceTransformer("sentence-transformers/paraphrase-multilingual-mpnet-base-v2")
    embs = model.encode(sentences, convert_to_numpy=True, show_progress_bar=True).astype(np.float32)

    faiss.normalize_L2(embs)
    index = faiss.IndexFlatIP(embs.shape[1])
    index.add(embs)

    faiss.write_index(index, str(out_dir / "sent_index.bin"))

    meta = []
    for i, s in enumerate(sentences):
        meta.append({
            "sentence_id": i,
            "text": s,
            "section": sent_sections[i],
            "source": str(txt_path),
        })

    with open(out_dir / "sent_meta.pkl", "wb") as f:
        pickle.dump(meta, f)

    return {"sentences": len(sentences), "dim": int(embs.shape[1]), "out_dir": str(out_dir)}