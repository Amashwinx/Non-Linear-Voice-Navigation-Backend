from __future__ import annotations

from pathlib import Path
import re
import pickle
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer


# =========================================================
# OCR text cleanup helpers
# =========================================================

def normalize_ocr_text(text: str) -> str:
    """
    Normalize OCR text while preserving line structure enough for heading detection.
    """
    if not text:
        return ""

    # Normalize line endings
    text = text.replace("\r\n", "\n").replace("\r", "\n")

    # Remove zero-width / BOM-like chars
    text = text.replace("\ufeff", "")
    text = text.replace("\u200b", "")
    text = text.replace("\u200c", "")
    text = text.replace("\u200d", "")

    # Normalize dash variants
    text = text.replace("–", "-").replace("—", "-").replace("−", "-")

    # Normalize repeated spaces/tabs inside lines
    cleaned_lines = []
    for ln in text.split("\n"):
        ln = ln.replace("\t", " ")
        ln = re.sub(r"[ ]{2,}", " ", ln).strip()
        cleaned_lines.append(ln)

    text = "\n".join(cleaned_lines)

    # Reduce huge blank gaps
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()


def normalize_heading_text(s: str) -> str:
    """
    Normalize heading text formatting.
    """
    s = s.strip()
    s = re.sub(r"\s{2,}", " ", s)
    s = s.replace(" .", ".")
    s = s.replace(" ,", ",")
    s = s.replace(" :", ":")
    s = s.replace(" ;", ";")
    s = s.replace(" ?", "?")
    return s.strip()


def clean_chunk_text(s: str) -> str:
    """
    Clean chunk text for embedding/storage.
    """
    s = s.replace("\t", " ")
    s = re.sub(r"[ ]{2,}", " ", s)
    s = re.sub(r"\n{3,}", "\n\n", s)
    s = s.replace(" .", ".")
    s = s.replace(" ,", ",")
    s = s.replace(" :", ":")
    s = s.strip()
    return s


# =========================================================
# Multi-pattern Sinhala OCR heading detection (robust)
# =========================================================

# ✅ FIXED: [01] / [ 01 ] / [1] / [ 1 ]
SECTION_RE_BRACKETS = re.compile(r"^\s*\[\s*(\d{1,3})\s*\]\s*(.+?)\s*$")

# 1.1 Title / 1.1.1 Title / 2.3.4 Title
SECTION_RE_NUM_DOTTED = re.compile(r"^\s*(\d+(?:\.\d+){1,4})\s+(.+?)\s*$")

# 1) Title / 1. Title / 1 - Title / 1: Title
SECTION_RE_NUM_SINGLE = re.compile(r"^\s*(\d{1,3})\s*[\)\.\-:]\s*(.+?)\s*$")

# (a) Title / (b) Title
SECTION_RE_PAREN_LETTER = re.compile(r"^\s*\(([A-Za-z])\)\s*(.+?)\s*$")

# a) Title
SECTION_RE_LETTER_BRACKET = re.compile(r"^\s*([A-Za-z])\)\s*(.+?)\s*$")

# Sinhala letter numbering: අ) / ආ) / ඉ) ...
SECTION_RE_SIN_LETTER = re.compile(
    r"^\s*([අආඇඈඉඊඋඌඑඒඔඕකගචජටඩතදපබමයරලවශෂසහළං])\)\s*(.+?)\s*$"
)

# Sinhala/English keyword-only headings
SECTION_RE_KEYWORDS = re.compile(
    r"^\s*(හැඳින්වීම|හැදින්වීම|අරමුණ|නිගමනය|සාරාංශය|සාරාංශ|ව්‍යායාම|ප්‍රශ්න|උදාහරණ|"
    r"විස්තරය|අර්ථ දැක්වීම|සාකච්ඡාව|පරිච්ඡේදය|අධ්‍යායය|අධ්‍යාය|අධ්යාය|අධයාය|"
    r"පාඩම|ඒකකය|කොටස|Chapter|CHAPTER|Unit|UNIT|Lesson|LESSON|Introduction|"
    r"Objectives|Objective|Conclusion|Summary)\s*$"
)

# Figure/Table headings
SECTION_RE_FIG_TABLE = re.compile(
    r"^\s*((?:රූපය|වගුව|Figure|FIGURE|Table|TABLE)\s*\d+(?:\.\d+)*\b.*)\s*$"
)

# OCR split: number-only line then next line is title
SECTION_RE_NUM_ONLY = re.compile(r"^\s*(\d+(?:\.\d+){1,4}|\d{1,3})\s*$")

# අධ්‍යාය 1 - Title / අධ්‍යාය 1: Title
SECTION_RE_ADHYAYA = re.compile(
    r"^\s*(අධ්‍යාය|අධ්‍යායය|අධ්යාය|අධයාය)\s*(\d{1,3})\s*[-:]\s*(.+?)\s*$"
)

# අධ්‍යාය 1
SECTION_RE_ADHYAYA_ONLY = re.compile(
    r"^\s*(අධ්‍යාය|අධ්‍යායය|අධ්යාය|අධයාය)\s*(\d{1,3})\s*$"
)

# ✅ NEW: bracket-number-only line like [ 01 ]
SECTION_RE_BRACKET_NUM_ONLY = re.compile(r"^\s*\[\s*(\d{1,3})\s*\]\s*$")


def _looks_like_page_number(line: str) -> bool:
    s = line.strip()
    if not s:
        return True

    # Alone numbers: "2", "12", "- 12 -"
    if re.fullmatch(r"\d{1,4}", s):
        return True
    if re.fullmatch(r"[-]?\s*\d{1,4}\s*[-]?", s):
        return True

    # "Page 3" / "পৃষ্ঠা 4"
    if re.fullmatch(r"(Page|PAGE|පිටුව)\s*\d{1,4}", s):
        return True

    return False


def _is_sentence_like(line: str) -> bool:
    """
    If it looks like running text, don't treat as heading.
    """
    s = line.strip()

    if len(s) > 140:
        return True
    if re.search(r"[.!?।]$", s):
        return True
    if s.count(",") >= 2:
        return True
    if len(s.split()) > 18:
        return True

    return False


def _is_probable_heading_line(line: str) -> bool:
    s = line.strip()
    if not s:
        return False
    if _looks_like_page_number(s):
        return False
    if _is_sentence_like(s):
        return False
    if len(s) > 120:
        return False
    return True


def parse_heading(ln: str, next_ln: str | None = None) -> tuple[str, int] | None:
    """
    Returns (heading_title, skip_lines)
      - skip_lines=1 normally
      - skip_lines=2 if next line is consumed as heading title
    """
    s = normalize_heading_text(ln)
    n = normalize_heading_text(next_ln or "")

    if not s:
        return None
    if _looks_like_page_number(s):
        return None
    if len(s) > 160:
        return None

    # ✅ "අධ්‍යාය 1 - Title"
    m = SECTION_RE_ADHYAYA.match(s)
    if m:
        num = m.group(2).strip()
        title = normalize_heading_text(m.group(3))
        heading = f"අධ්‍යාය {num} - {title}"
        if not _is_sentence_like(heading):
            return (heading, 1)

    # ✅ "අධ්‍යාය 1" + next line title
    m = SECTION_RE_ADHYAYA_ONLY.match(s)
    if m and n:
        if _is_probable_heading_line(n):
            heading = f"අධ්‍යාය {m.group(2).strip()} - {n}"
            return (heading, 2)

    # ✅ [01] Title / [ 01 ] Title
    m = SECTION_RE_BRACKETS.match(s)
    if m:
        num = m.group(1).strip()
        title = normalize_heading_text(m.group(2))
        heading = f"[{num}] {title}"
        if not _is_sentence_like(heading):
            return (heading, 1)

    # ✅ [01] on one line + title on next line
    m = SECTION_RE_BRACKET_NUM_ONLY.match(s)
    if m and n:
        if _is_probable_heading_line(n):
            heading = f"[{m.group(1).strip()}] {n}"
            return (heading, 2)

    # 1.1 Title / 1.1.1 Title
    m = SECTION_RE_NUM_DOTTED.match(s)
    if m:
        title = f"{m.group(1)} {normalize_heading_text(m.group(2))}"
        if not _is_sentence_like(title):
            return (title, 1)

    # 1) / 1. / 1 - / 1:
    m = SECTION_RE_NUM_SINGLE.match(s)
    if m:
        title = f"{m.group(1)} {normalize_heading_text(m.group(2))}"
        if not _is_sentence_like(title):
            return (title, 1)

    # (a) Title
    m = SECTION_RE_PAREN_LETTER.match(s)
    if m:
        title = f"({m.group(1)}) {normalize_heading_text(m.group(2))}"
        if not _is_sentence_like(title):
            return (title, 1)

    # a) Title
    m = SECTION_RE_LETTER_BRACKET.match(s)
    if m:
        title = f"{m.group(1)}) {normalize_heading_text(m.group(2))}"
        if not _is_sentence_like(title):
            return (title, 1)

    # අ) Title
    m = SECTION_RE_SIN_LETTER.match(s)
    if m:
        title = f"{m.group(1)}) {normalize_heading_text(m.group(2))}"
        if not _is_sentence_like(title):
            return (title, 1)

    # keyword-only headings
    m = SECTION_RE_KEYWORDS.match(s)
    if m:
        return (normalize_heading_text(m.group(1)), 1)

    # figure/table headings
    m = SECTION_RE_FIG_TABLE.match(s)
    if m:
        title = normalize_heading_text(m.group(1))
        if len(title) <= 120:
            return (title, 1)

    # OCR: number-only line + next line title
    m = SECTION_RE_NUM_ONLY.match(s)
    if m and n:
        if _is_probable_heading_line(n):
            if not SECTION_RE_NUM_ONLY.match(n) and not SECTION_RE_ADHYAYA_ONLY.match(n):
                return (f"{m.group(1)} {n}", 2)

    return None


def split_long_text_by_sentences(text: str, max_chars: int) -> list[str]:
    """
    Split long text into smaller chunks by sentence-ish boundaries.
    """
    text = clean_chunk_text(text)
    if not text:
        return []

    if len(text) <= max_chars:
        return [text]

    # Sinhala + English punctuation boundaries
    parts = re.split(r"(?<=[\.\?!।])\s+", text)
    parts = [p.strip() for p in parts if p.strip()]

    if not parts:
        return [text[i:i + max_chars] for i in range(0, len(text), max_chars)]

    out = []
    acc = ""

    for p in parts:
        if not acc:
            acc = p
            continue

        if len(acc) + 1 + len(p) <= max_chars:
            acc = f"{acc} {p}"
        else:
            out.append(acc.strip())
            acc = p

    if acc.strip():
        out.append(acc.strip())

    # Fallback in case one sentence is still too long
    final_out = []
    for x in out:
        if len(x) <= max_chars:
            final_out.append(x)
        else:
            final_out.extend([x[i:i + max_chars].strip() for i in range(0, len(x), max_chars)])

    return [x for x in final_out if x]


def build_temp_index_from_txt(txt_path: str, out_dir: str, max_chars: int = 800) -> dict:
    """
    Reads a Sinhala .txt file, detects OCR-robust headings, chunks by section,
    embeds chunks, and builds a FAISS index.

    Supported headings:
      - [01] හැඳින්වීම
      - [ 01 ] හැඳින්වීම
      - [01]   (next line title)
      - 1.1 පදාර්ථය ...
      - 1) / 1. / 1 - / 1:
      - (a) / a)
      - අ) / ආ)
      - keyword-only lines: හැඳින්වීම / අරමුණ / සාරාංශය ...
      - figure/table lines: රූපය 1.2 / වගුව 3.1
      - OCR broken: "1.1" on one line + title on next line
      - අධ්‍යාය 1 - Title
      - අධ්‍යාය 1 + next line title

    Saves:
      out_dir/faiss_index.bin
      out_dir/metadata.pkl
    """
    txt_path = Path(txt_path)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    raw = txt_path.read_text(encoding="utf-8", errors="ignore")
    raw = normalize_ocr_text(raw)

    if not raw:
        raise ValueError("TXT file is empty")

    lines = [ln.rstrip() for ln in raw.splitlines()]

    # -------------------------------------------------
    # 1) Parse into section blocks
    # -------------------------------------------------
    blocks: list[dict] = []
    cur_section = "(TXT Start)"
    buf: list[str] = []

    def flush():
        nonlocal buf, cur_section, blocks
        text = "\n".join(buf).strip()
        text = clean_chunk_text(text)
        if text:
            blocks.append({
                "section": cur_section,
                "text": text
            })
        buf = []

    i = 0
    while i < len(lines):
        ln = lines[i].rstrip()
        nxt = lines[i + 1].rstrip() if i + 1 < len(lines) else None

        parsed = parse_heading(ln, nxt)
        if parsed:
            heading, skip = parsed
            flush()
            cur_section = heading
            i += skip
            continue

        # ignore pure empty lines softly, but preserve paragraph gaps using buf
        if ln.strip():
            buf.append(ln.strip())
        else:
            # paragraph boundary
            if buf and buf[-1] != "":
                buf.append("")

        i += 1

    flush()

    if not blocks:
        blocks = [{"section": "(TXT Start)", "text": raw}]

    # -------------------------------------------------
    # 2) Chunk section blocks into <= max_chars
    # -------------------------------------------------
    chunks: list[str] = []
    chunk_sections: list[str] = []

    for b in blocks:
        sec = b["section"]
        sec_text = b["text"]

        # paragraph-ish split
        paras = [p.strip() for p in re.split(r"\n\s*\n", sec_text) if p.strip()]
        if not paras:
            paras = [sec_text.strip()]

        acc = ""

        for p in paras:
            p = clean_chunk_text(p)
            if not p:
                continue

            # if a paragraph itself is too large, split it further
            if len(p) > max_chars:
                if acc:
                    chunks.append(acc.strip())
                    chunk_sections.append(sec)
                    acc = ""

                small_parts = split_long_text_by_sentences(p, max_chars)
                for sp in small_parts:
                    if sp.strip():
                        chunks.append(sp.strip())
                        chunk_sections.append(sec)
                continue

            if not acc:
                acc = p
            elif len(acc) + 2 + len(p) <= max_chars:
                acc = f"{acc}\n\n{p}"
            else:
                chunks.append(acc.strip())
                chunk_sections.append(sec)
                acc = p

        if acc.strip():
            chunks.append(acc.strip())
            chunk_sections.append(sec)

    if not chunks:
        raise ValueError("No chunks produced from TXT")

    # -------------------------------------------------
    # 3) Embed + FAISS
    # -------------------------------------------------
    model = SentenceTransformer("sentence-transformers/paraphrase-multilingual-mpnet-base-v2")
    embs = model.encode(chunks, convert_to_numpy=True, show_progress_bar=True)

    if not isinstance(embs, np.ndarray):
        embs = np.array(embs, dtype="float32")
    embs = embs.astype("float32")

    dim = embs.shape[1]
    faiss.normalize_L2(embs)

    index = faiss.IndexFlatIP(dim)
    index.add(embs)

    faiss.write_index(index, str(out_dir / "faiss_index.bin"))

    # -------------------------------------------------
    # 4) Metadata
    # -------------------------------------------------
    meta = []
    for j, c in enumerate(chunks):
        meta.append({
            "chunk": c,
            "page": None,
            "chunk_in_page": None,
            "section": chunk_sections[j],
            "source": str(txt_path),
            "chunk_id": j
        })

    with open(out_dir / "metadata.pkl", "wb") as f:
        pickle.dump(meta, f)

    # unique sections for UI/debug
    unique_sections = []
    seen = set()
    for s in chunk_sections:
        if s not in seen:
            seen.add(s)
            unique_sections.append(s)

    return {
        "chunks": len(chunks),
        "dim": dim,
        "out_dir": str(out_dir),
        "sections_detected": len(unique_sections),
        "section_names": unique_sections
    }