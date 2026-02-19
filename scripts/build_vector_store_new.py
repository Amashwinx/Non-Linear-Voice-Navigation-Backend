import faiss
import numpy as np
import pandas as pd
import pickle
import pyarrow.parquet as pq
from tqdm import tqdm
import os

# ===========================================
#   CONFIG
# ===========================================
PARQUET_PATH = "data/cleaned/embedded_sinhala.parquet"
OUTPUT_DIR = "vector_store"
FAISS_PATH = f"{OUTPUT_DIR}/faiss_index.bin"
META_PATH = f"{OUTPUT_DIR}/metadata.pkl"
EMBED_DIM = 768   # mpnet-base-v2


# ===========================================
#   LOAD PARQUET IN STREAMING MODE
# ===========================================
def stream_parquet(path):
    print(f"📥 Streaming Parquet: {path}")
    parquet_file = pq.ParquetFile(path)

    for batch in parquet_file.iter_batches(batch_size=5000):
        df = batch.to_pandas()
        yield df


# ===========================================
#   MAIN
# ===========================================
def build_vectorstore():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("🔧 Initializing FAISS index...")
    index = faiss.IndexFlatL2(EMBED_DIM)

    metadata = []

    # Stream and add vectors
    for df in stream_parquet(PARQUET_PATH):
        # Embeddings → numpy
        embeds = np.vstack(df["embedding"].tolist()).astype("float32")

        # Add to FAISS
        index.add(embeds)

        # Keep metadata
        metadata.extend(df["chunk"].tolist())

        print(f"➕ Added {len(embeds)} vectors (total: {index.ntotal})")

    print("💾 Saving FAISS index...")
    faiss.write_index(index, FAISS_PATH)

    print("💾 Saving metadata...")
    with open(META_PATH, "wb") as f:
        pickle.dump(metadata, f)

    print("\n🎉 Vector Store Successfully Built!")
    print(f"📦 Index: {FAISS_PATH}")
    print(f"📄 Metadata: {META_PATH}")


if __name__ == "__main__":
    build_vectorstore()
