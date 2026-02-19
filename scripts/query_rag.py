# scripts/query_rag.py

import faiss
import pickle
import numpy as np
from sentence_transformers import SentenceTransformer

FAISS_PATH = "vector_store/faiss_index.bin"
META_PATH = "vector_store/metadata.pkl"

# load
print("📦 Loading FAISS index...")
index = faiss.read_index(FAISS_PATH)

print("📦 Loading metadata...")
with open(META_PATH, "rb") as f:
    metadata = pickle.load(f)

print(f"🧠 Metadata rows: {len(metadata)}")

print("🔧 Loading embed model...")
embedder = SentenceTransformer("sentence-transformers/paraphrase-multilingual-mpnet-base-v2")

def search(query: str, top_k=5):
    print(f"\n🔍 Query: {query}")
    print(f"Top-K: {top_k}")

    # embed query
    vec = embedder.encode([query], convert_to_numpy=True).astype(np.float32)

    # search
    D, I = index.search(vec, top_k)

    results = []
    for score, idx in zip(D[0], I[0]):
        row = metadata[idx]
        results.append({
            "faiss_id": int(idx),
            "score": float(score),
            "doc_id": row["doc_id"],
            "chunk_id": row["chunk_id"],
            "chunk": row["chunk"]
        })

    return results

if __name__ == "__main__":
    while True:
        q = input("\nEnter Sinhala query (or 'exit'): ")
        if q.lower() == "exit":
            break

        res = search(q, top_k=5)
        print("\n====== RESULTS ======")
        for r in res:
            print(f"\n📌 Score: {r['score']}")
            print(f"📝 Chunk ID: {r['chunk_id']}")
            print(f"📄 Doc ID: {r['doc_id']}")
            print(f"🔹 Text: {r['chunk'][:250]} ...")
