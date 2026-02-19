import re
import pandas as pd
from math import ceil

# -------------------------------
# Sinhala Chunking Function
# -------------------------------
def chunk_sentences(
    sentences,
    chunk_size=120,      # ~120 words per chunk (good for embeddings)
    overlap=30           # overlap keeps context consistent in RAG
):
    chunks = []
    current_chunk = []
    current_len = 0

    for sent in sentences:
        word_count = len(sent.split())

        # If adding the sentence exceeds chunk size → finalize chunk
        if current_len + word_count > chunk_size:
            if current_chunk:
                chunks.append(" ".join(current_chunk))

            # Start new chunk with overlap
            if overlap > 0:
                overlap_words = " ".join(" ".join(current_chunk).split()[-overlap:])
                current_chunk = [overlap_words] if overlap_words else []
                current_len = len(overlap_words.split())
            else:
                current_chunk = []
                current_len = 0

        # Add sentence to chunk
        current_chunk.append(sent)
        current_len += word_count

    # Add last remaining chunk
    if current_chunk:
        chunks.append(" ".join(current_chunk))

    return chunks


# -------------------------------
# Master function for CSV dataset
# -------------------------------
def chunk_dataset(
    input_csv, 
    output_csv,
    sentence_col="sentences",
    chunk_size=120,
    overlap=30
):
    df = pd.read_csv(input_csv)
    output = []

    for i, row in df.iterrows():
        sents = [s.strip() for s in str(row[sentence_col]).split("|") if s.strip()]
        chunks = chunk_sentences(
            sents,
            chunk_size=chunk_size,
            overlap=overlap
        )

        for c_id, chunk in enumerate(chunks):
            output.append({
                "doc_id": i,
                "chunk_id": c_id,
                "chunk": chunk
            })

    pd.DataFrame(output).to_csv(output_csv, index=False, encoding="utf-8")
    print(f"✔ Chunking Complete! Saved to {output_csv}")


# -------------------------------
# Example execution
# -------------------------------
if __name__ == "__main__":
    chunk_dataset(
        input_csv="data/cleaned/segmented_sinhala.csv",
        output_csv="data/cleaned/chunked_sinhala.csv",
        sentence_col="sentences",
        chunk_size=120,
        overlap=30
    )
