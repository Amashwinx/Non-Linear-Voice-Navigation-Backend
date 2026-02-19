import re
import unicodedata

# -----------------------------------------------
#  UNICODE NORMALIZATION
# -----------------------------------------------
def normalize_sinhala(text: str) -> str:
    return unicodedata.normalize("NFC", text)


# -----------------------------------------------
#  CLEAN + DE-WRAP (Fix broken lines)
# -----------------------------------------------
def dewrap_text(text: str) -> str:
    lines = text.split("\n")
    merged = []
    skip = False

    for i in range(len(lines)):
        if skip:
            skip = False
            continue

        line = lines[i].strip()

        if i < len(lines) - 1:
            nxt = lines[i + 1].strip()

            # Sinhala letters unicode range: 0D80–0DFF
            if nxt and (nxt[0].islower() or "\u0D80" <= nxt[0] <= "\u0DFF"):
                line = line + " " + nxt
                skip = True

        merged.append(line)

    return " ".join(merged)


# -----------------------------------------------
#  PARAGRAPH SEGMENTATION
# -----------------------------------------------
def segment_paragraphs(text: str):
    # split on 2+ newlines → paragraph break
    paragraphs = re.split(r"\n\s*\n", text)
    return [p.strip() for p in paragraphs if p.strip()]


# -----------------------------------------------
#  SENTENCE SEGMENTATION (Sinhala)
# -----------------------------------------------
def segment_sentences(paragraph):
    # Common Sinhala abbreviations we should NOT split
    abbreviations = [
        "මු\\.ව", "කො\\.ජ", "ජා\\.ක", "ඒ\\.ස", "වි\\.වි",
        "ව\\.", "ජ\\.", "ඩ\\.", "ඩි\\.", "මි\\.", "ලී\\."
    ]
    abbr_regex = "(" + "|".join(abbreviations) + ")"

    # Temporarily replace abbreviations with placeholders
    placeholder = "§§§"
    paragraph_safe = re.sub(abbr_regex, lambda m: m.group(1).replace(".", placeholder), paragraph)

    # Split using Sinhala punctuation
    raw_sentences = re.split(r"(?<=[\.?!])\s+", paragraph_safe)

    # Restore abbreviations
    sentences = [
        s.replace(placeholder, ".").strip()
        for s in raw_sentences if s.strip()
    ]

    # Additional Sinhala sentence patterns
    refined = []
    for s in sentences:
        parts = re.split(r"(?<=[“”\'\"])\s+", s)
        refined.extend(parts)

    # Clean & filter short accidental fragments
    return [s for s in refined if len(s) > 2]


# -----------------------------------------------
#  FULL PIPELINE
# -----------------------------------------------
def sinhala_segment(text: str):
    text = normalize_sinhala(text)
    text = dewrap_text(text)

    paragraphs = segment_paragraphs(text)

    output = []
    for p in paragraphs:
        sentences = segment_sentences(p)
        output.append({
            "paragraph": p,
            "sentences": sentences
        })

    return output


# -----------------------------------------------
# EXAMPLE USAGE
# -----------------------------------------------
if __name__ == "__main__":
    sample = """
    ගොඩාක් මහන්සිවෙලා කිරීමෙන් කෙනෙක් දෙයක් කළාම 
    ඒකට ඇගයීමක් ලැබෙද්දී ලොකු සතුටක් දැනෙන්නේ. 
    
    එතකොට එයාලා තවත් කටයුතු කරන්න 
    කැමති වෙනවා.
    """

    result = sinhala_segment(sample)

    for i, block in enumerate(result):
        print(f"\n📌 Paragraph {i+1}:")
        for s in block["sentences"]:
            print("  •", s)
