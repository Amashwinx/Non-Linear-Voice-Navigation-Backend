import pickle
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

FAISS_PATH = "vector_store/faiss_index.bin"
META_PATH = "vector_store/metadata.pkl"

print("📦 Loading metadata...")
with open(META_PATH, "rb") as f:
    metadata = pickle.load(f)

print("🧠 Metadata rows:", len(metadata))

print("🔧 Loading embed model...")
embedder = SentenceTransformer("sentence-transformers/paraphrase-multilingual-mpnet-base-v2")

# Extract text safely (in case some chunks are None)
texts = []
for row in metadata:
    text = row.get("chunk")
    if text is None:
        text = ""
    texts.append(text)

print("🧮 Encoding embeddings (this can take a while)...")
emb = embedder.encode(
    texts,
    convert_to_numpy=True,
    batch_size=64,            # you can reduce to 32 if RAM is low
    show_progress_bar=True
).astype(np.float32)

print("🧪 Normalizing embeddings...")
faiss.normalize_L2(emb)

dim = emb.shape[1]
print("📐 Embedding dimension:", dim)

print("🏗️ Building FAISS index (IndexFlatIP)...")
index = faiss.IndexFlatIP(dim)
index.add(emb)

print("💾 Saving index to:", FAISS_PATH)
faiss.write_index(index, FAISS_PATH)

print("✅ Done. Index size:", index.ntotal)
