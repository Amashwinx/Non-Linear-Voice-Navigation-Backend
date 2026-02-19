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

print("🧠 Metadata rows:", len(metadata))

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
        text = metadata[i]["chunk"]  # <-- uses your existing key
        results.append({
            "score": float(score),
            "text": text
        })
    return results


# ============================================
# RAG Answer Generation (instead of plain summary)
# ============================================
def answer_with_rag(query, docs, style="small"):
    """
    Generate a Sinhala answer to `query` using the retrieved `docs`.
    style: 'small' | 'medium' | 'long'
    """

    # Join context nicely so model sees multiple chunks
    context = "\n\n".join(
        [f"[Chunk {i+1}]\n{d['text']}" for i, d in enumerate(docs)]
    )

    SYSTEM = """
You are a helpful Sinhala assistant.

You will receive:
- A user question in Sinhala.
- Several Sinhala context passages (chunks) retrieved from a database.

Your tasks:
1. Answer the question ONLY using information from the context as much as possible.
2. If the context does not contain enough information, clearly say in Sinhala
   that the information is not available in the given පිටු රැස (context).
3. Do NOT create new facts that are not in the context.
4. Answer fully in Sinhala.

Styles:
- small  = concise answer in 2–3 sentences.
- medium = one paragraph explanation.
- long   = multi-paragraph, detailed explanation in Sinhala.
"""

    user_msg = f"""
Question (Sinhala):
{query}

Context (Sinhala, multiple chunks):
{context}

Required style: {style}

Now give the final answer in Sinhala only.
"""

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
    print("\n===== Sinhala RAG Answering =====")
    print("Type a Sinhala question OR 'exit'\n")

    while True:
        query = input("📝 Query: ")
        if query.lower() == "exit":
            break

        print("\n🔍 Retrieving relevant chunks...")
        docs = rag_search(query, top_k=3)

        if not docs:
            print("⚠️ No relevant context found from FAISS.")
            continue

        print("✨ Generating answers...")

        small = answer_with_rag(query, docs, "small")
        medium = answer_with_rag(query, docs, "medium")
        long = answer_with_rag(query, docs, "long")

        print("\n===== ANSWERS =====")
        print("\n🟢 SMALL:\n", small)
        print("\n🟡 MEDIUM:\n", medium)
        print("\n🔵 LONG:\n", long)

        # Optional TTS
        ans = input("\n▶ Play SMALL answer audio? (y/n): ")
        if ans.lower() == "y":
            speak_sinhala(small)
