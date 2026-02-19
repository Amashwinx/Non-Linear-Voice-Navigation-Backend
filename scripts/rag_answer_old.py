import pickle
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
from openai import OpenAI
from tts_sinhala import speak_sinhala

# ============================================
# Load FAISS + Metadata
# ============================================
print("📦 Loading FAISS index...")
index = faiss.read_index("vector_store/faiss_index.bin")

print("📦 Loading metadata...")
with open("vector_store/metadata.pkl", "rb") as f:
    metadata = pickle.load(f)

print("🔧 Loading embed model...")
embedder = SentenceTransformer("sentence-transformers/paraphrase-multilingual-mpnet-base-v2")

# OpenAI Client
client = OpenAI()


# ============================================
# RAG Search
# ============================================
def rag_search(query, top_k=5):
    vec = embedder.encode([query], convert_to_numpy=True).astype(np.float32)
    scores, idx = index.search(vec, top_k)

    results = []
    for i, score in zip(idx[0], scores[0]):
        text = metadata[i]["chunk"]  # <-- FIXED KEY
        results.append({"score": float(score), "text": text})
    return results


# ============================================
# Summarization Function
# ============================================
def summarize(text, style="small"):
    SYSTEM = """
You are a Sinhala assistant. Summarize the text.
Styles:
- small: 2–3 sentences.
- medium: one paragraph.
- long: multi-paragraph detailed summary.
"""

    user_msg = f"Style: {style}\nText:\n{text}"

    completion = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": user_msg}
        ]
    )
    return completion.choices[0].message.content


# ============================================
# MAIN LOOP
# ============================================
if __name__ == "__main__":
    print("\n===== Sinhala RAG Summarizer =====")
    print("Type a Sinhala question OR 'exit'\n")

    while True:
        query = input("📝 Query: ")
        if query.lower() == "exit":
            break

        print("\n🔍 Retrieving relevant chunks...")
        docs = rag_search(query, top_k=3)

        context = "\n\n".join([d["text"] for d in docs])

        print("✨ Generating summaries...")

        small = summarize(context, "small")
        medium = summarize(context, "medium")
        long = summarize(context, "long")

        print("\n===== SUMMARIES =====")
        print("\n🟢 SMALL:\n", small)
        print("\n🟡 MEDIUM:\n", medium)
        print("\n🔵 LONG:\n", long)

        # Optional TTS
        ans = input("\n▶ Play SMALL summary audio? (y/n): ")
        if ans.lower() == "y":
            speak_sinhala(small)
