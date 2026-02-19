from __future__ import annotations
from pathlib import Path
from typing import List, Dict, Any, Tuple
import re
import pickle
import numpy as np
import faiss
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer


# -----------------------------------------
# 1) PDF extraction
# -----------------------------------------
def extract_pdf_pages(pdf_path: str) -> List[Dict[str, Any]]:
    """
    Returns [{page: 1-based, text: "..."}...]
    """
    reader = PdfReader(pdf_path)
    pages: List[Dict[str, Any]] = []

    for i, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""

        # light cleanup
        text = text.replace("\ufeff", "")
        text = re.sub(r"[ \t]+", " ", text)
        text = re.sub(r"\n{3,}", "\n\n", text).strip()

        pages.append({"page": i, "text": text})

    return pages


# -----------------------------------------
# 2) Paragraph splitting
# -----------------------------------------
def split_to_paragraphs(text: str) -> List[str]:
    # Split by blank lines; fallback to lines if needed
    paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    if paras:
        return paras
    lines = [l.strip() for l in text.split("\n") if l.strip()]
    return lines if lines else []


# -----------------------------------------
# 3) Heading-based segmentation (MORE FORGIVING)
# -----------------------------------------
_HEADING_RE = re.compile(
    r"(අධ්‍යාය|අධ්යය|අධ්යාය|අධ‍්‍යාය|පරිච්ඡේදය|පරිච්ඡේද|chapter)\s*([0-9]{1,3})",
    re.IGNORECASE
)

def _is_heading(line: str) -> bool:
    line = line.strip()
    # Must contain keyword+number and be short-ish (avoid false positives)
    return bool(_HEADING_RE.search(line)) and len(line) <= 100


def _para_has_heading(p: str) -> bool:
    # Check each line inside the paragraph
    for ln in p.split("\n"):
        if _is_heading(ln):
            return True
    return False


def split_by_headings(paras: List[str]) -> List[Tuple[str, List[str]]]:
    """
    Returns list of (section_title, section_paragraphs).

    Strategy:
    - Treat any paragraph that contains a heading line as a section boundary.
    - Everything until next heading belongs to that section.
    - If a heading is embedded in a multi-line paragraph, we extract it and keep the remaining text.
    """
    sections: List[Tuple[str, List[str]]] = []
    current_title = "SECTION_START"
    current: List[str] = []

    def flush():
        nonlocal current, current_title
        if current:
            sections.append((current_title, current))
        current = []

    for p in paras:
        lines = [ln.strip() for ln in p.split("\n") if ln.strip()]
        if not lines:
            continue

        heading_line = None
        for ln in lines:
            if _is_heading(ln):
                heading_line = ln
                break

        if heading_line:
            flush()
            current_title = heading_line

            # Keep remaining text (if the paragraph had more content than the heading)
            remaining = p.replace(heading_line, "").strip()
            if remaining:
                current.append(remaining)
        else:
            current.append(p)

    flush()
    return sections


# -----------------------------------------
# 4) Chunk paragraphs (within each section)
# -----------------------------------------
def chunk_paragraphs(
    paras: List[str],
    max_chars: int = 900,
    overlap: int = 120
) -> List[str]:
    """
    Merge paragraphs until max_chars; if a paragraph is too long, hard-split it.
    """
    chunks: List[str] = []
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


def build_chunks_with_headings(
    page_text: str,
    max_chars: int = 900,
    overlap: int = 120
) -> List[Dict[str, Any]]:
    """
    Build chunks for ONE page, but keep headings as structure.

    Output rows (without page info):
      {"chunk": "...", "section": "අධ්‍යාය 1 ...", "chunk_in_section": 0}
    """
    paras = split_to_paragraphs(page_text)

    # If no heading exists, fall back to normal chunking
    if not any(_para_has_heading(p) for p in paras):
        chunks = chunk_paragraphs(paras, max_chars=max_chars, overlap=overlap)
        return [
            {"chunk": c, "section": "NO_HEADING", "chunk_in_section": i}
            for i, c in enumerate(chunks)
        ]

    sections = split_by_headings(paras)

    rows: List[Dict[str, Any]] = []
    for sec_title, sec_paras in sections:
        # Include the heading inside the first chunk for better context & search
        if sec_title and sec_title != "SECTION_START":
            sec_paras = [sec_title] + sec_paras

        sec_chunks = chunk_paragraphs(sec_paras, max_chars=max_chars, overlap=overlap)

        for i, c in enumerate(sec_chunks):
            rows.append({
                "chunk": c,
                "section": sec_title,
                "chunk_in_section": i
            })

    return rows


# -----------------------------------------
# 5) Build temp index from PDF
# -----------------------------------------
def build_temp_index_from_pdf(
    pdf_path: str,
    out_dir: str = "vector_store/temp_pdf",
    embed_model: str = "sentence-transformers/paraphrase-multilingual-mpnet-base-v2",
    max_chars: int = 900,
) -> Dict[str, Any]:
    """
    PDF -> extract -> heading-chunk -> embed -> FAISS (cosine via normalized IP)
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

    metadata: List[Dict[str, Any]] = []

    for p in pages:
        rows = build_chunks_with_headings(
            p["text"],
            max_chars=max_chars,
            overlap=120
        )
        for j, row in enumerate(rows):
            metadata.append({
                "chunk": row["chunk"],
                "page": p["page"],
                "chunk_in_page": j,  # keep old field (so your navigator still works)
                "section": row.get("section"),
                "chunk_in_section": row.get("chunk_in_section", 0),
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
