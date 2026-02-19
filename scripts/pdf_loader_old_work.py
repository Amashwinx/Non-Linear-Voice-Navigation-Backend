from __future__ import annotations
from pathlib import Path
from typing import List, Dict, Any
import re
import pickle
import numpy as np
import faiss
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer


def extract_pdf_pages(pdf_path: str) -> List[Dict[str, Any]]:
    """
    Returns [{page: 1-based, text: "..."}...]
    """
    reader = PdfReader(pdf_path)
    pages = []
    for i, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        # light cleanup
        text = text.replace("\ufeff", "")
        text = re.sub(r"[ \t]+", " ", text)
        text = re.sub(r"\n{3,}", "\n\n", text).strip()
        pages.append({"page": i, "text": text})
    return pages


def split_to_paragraphs(text: str) -> List[str]:
    # Split by blank lines; fallback to lines if needed
    paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    if paras:
        return paras
    lines = [l.strip() for l in text.split("\n") if l.strip()]
    return lines if lines else []


def chunk_paragraphs(paras: List[str], max_chars: int = 900, overlap: int = 120) -> List[str]:
    """
    Merge paragraphs until max_chars; if a paragraph is too long, hard-split it.
    """
    chunks = []
    cur = ""

    def flush():
        nonlocal cur
        if cur.strip():
            chunks.append(cur.strip())
        cur = ""

    for p in paras:
        if len(cur) + len(p) + 2 <= max_chars:
            cur = (cur + "\n\n" + p).strip()
        else:
            flush()
            if len(p) <= max_chars:
                cur = p
            else:
                # hard split big paragraph
                start = 0
                while start < len(p):
                    end = min(start + max_chars, len(p))
                    piece = p[start:end].strip()
                    if piece:
                        chunks.append(piece)
                    start = max(end - overlap, end)

    flush()
    return chunks


def build_temp_index_from_pdf(
    pdf_path: str,
    out_dir: str = "vector_store/temp_pdf",
    embed_model: str = "sentence-transformers/paraphrase-multilingual-mpnet-base-v2",
    max_chars: int = 900,
) -> Dict[str, Any]:
    """
    PDF -> extract -> chunk -> embed -> FAISS (cosine via normalized IP)
    Saves:
      out_dir/faiss_index.bin
      out_dir/metadata.pkl
    """
    pdf_path = str(Path(pdf_path))
    outp = Path(out_dir)
    outp.mkdir(parents=True, exist_ok=True)

    pages = extract_pdf_pages(pdf_path)
    if not pages or all(not p["text"].strip() for p in pages):
        raise ValueError(
            "No text extracted. If this is a scanned PDF (images), you need OCR first."
        )

    # Build metadata list (each row = chunk)
    metadata = []
    for p in pages:
        paras = split_to_paragraphs(p["text"])
        chunks = chunk_paragraphs(paras, max_chars=max_chars)
        for ci, chunk in enumerate(chunks):
            metadata.append({
                "chunk": chunk,
                "page": p["page"],
                "chunk_in_page": ci
            })

    if not metadata:
        raise ValueError("No chunks produced from PDF text.")

    print(f"🧩 Chunks built: {len(metadata)}")

    # Embed
    embedder = SentenceTransformer(embed_model)
    texts = [m["chunk"] for m in metadata]
    vecs = embedder.encode(texts, convert_to_numpy=True).astype(np.float32)
    faiss.normalize_L2(vecs)

    dim = vecs.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(vecs)

    # Save
    faiss.write_index(index, str(outp / "faiss_index.bin"))
    with open(outp / "metadata.pkl", "wb") as f:
        pickle.dump(metadata, f)

    return {
        "pdf": pdf_path,
        "out_dir": str(outp),
        "chunks": len(metadata),
        "dim": int(dim),
    }
