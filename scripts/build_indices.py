import re, json
from pathlib import Path

# ---------- Step A: paragraph segmentation ----------
def split_paragraphs(text: str):
    # split by new lines (baseline)
    paras = [p.strip() for p in text.split("\n") if p.strip()]
    return paras

# ---------- Step B: sentence segmentation ----------
def split_sentences(paragraph: str):
    # Sinhala-friendly simple split (baseline)
    parts = re.split(r'(?<=[.!?।])\s+', paragraph.strip())
    return [s.strip() for s in parts if s.strip()]

# ---------- Step C: build indices ----------
def build_indices(text: str):
    segments = []
    sentences = []
    sent_id = 0

    paras = split_paragraphs(text)

    for seg_id, para in enumerate(paras):
        segments.append({"seg_id": seg_id, "text": para})

        for s in split_sentences(para):
            sentences.append({"sent_id": sent_id, "seg_id": seg_id, "text": s})
            sent_id += 1

    return segments, sentences

if __name__ == "__main__":
    # Input doc
    doc_path = Path("data/docs/sample.txt")
    text = doc_path.read_text(encoding="utf-8")

    segments, sentences = build_indices(text)

    # Output
    Path("index").mkdir(exist_ok=True)
    Path("index/segments.json").write_text(json.dumps(segments, ensure_ascii=False, indent=2), encoding="utf-8")
    Path("index/sentences.json").write_text(json.dumps(sentences, ensure_ascii=False, indent=2), encoding="utf-8")

    print("✅ segments created:", len(segments))
    print("✅ sentences created:", len(sentences))
    print("Example segment:", segments[0] if segments else None)
    print("Example sentence:", sentences[0] if sentences else None)
