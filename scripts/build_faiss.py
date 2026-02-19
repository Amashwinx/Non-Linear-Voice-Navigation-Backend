import pandas as pd
import numpy as np
import faiss
import pickle

PARQUET_PATH = "data/cleaned/embedded_sinhala.parquet"
FAISS_PATH = "vector_store/faiss_index.bin"
META_PATH = "vector_store/metadata.pkl"

BATCH_SIZE = 50000   # stream 50k rows at a time (safe)

print("📥 Loading parquet in streaming mode...")

# Read parquet in chunks
df_iter = pd.read_parquet(PARQUET_PATH, engine="pyarrow", columns=["doc_id", "chunk_id", "chunk", "embedding"])

# Get embedding dimension from first row
first_emb = np.array(df_iter.iloc[0]["embedding"], dtype="float32")
dim = first_emb.shape[0]

print(f"🧠 Embedding dimension: {dim}")

# Create FAISS index
index = faiss.IndexFlatL2(dim)

metadata = []
batch_vectors = []

count = 0

print("⚙️ Building FAISS index incrementally...")

for i, row in df_iter.iterrows():
    emb = np.array(row["embedding"], dtype="float32")  # convert only one row
    batch_vectors.append(emb)

    metadata.append({
        "doc_id": int(row["doc_id"]),
        "chunk_id": int(row["chunk_id"]),
        "chunk": row["chunk"]
    })

    # Process batch
    if len(batch_vectors) == BATCH_SIZE:
        batch_np = np.vstack(batch_vectors)
        index.add(batch_np)
        batch_vectors = []
        print(f"🔹 Added batch up to row {i:,}")

# Add remaining embeddings
if len(batch_vectors) > 0:
    batch_np = np.vstack(batch_vectors)
    index.add(batch_np)
    print("🔹 Added final batch")

# Save FAISS index
faiss.write_index(index, FAISS_PATH)
print("💾 Saved FAISS index")

# Save metadata
with open(META_PATH, "wb") as f:
    pickle.dump(metadata, f)

print(f"🎉 DONE — Total vectors: {index.ntotal}")
