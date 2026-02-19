import faiss
import pyarrow.parquet as pq
import numpy as np
import pickle
from tqdm import tqdm
import os

# ================================
# PATHS
# ================================
PARQUET_PATH = "data/cleaned/embedded_sinhala.parquet"
INDEX_PATH = "vector_store/faiss_index.bin"
META_PATH = "vector_store/metadata.pkl"

# ================================
# LOAD PARQUET (PyArrow only)
# ================================
def read_parquet_batches(parquet_path, batch_size=50000):
    """Stream parquet rows in batches using PyArrow"""
    table = pq.ParquetFile(parquet_path)
    total = table.metadata.num_rows

    for offset in range(0, total, batch_size):
        length = min(batch_size, total - offset)
        batch = table.read_row_group(offset // table.row_group_size)
        df = batch.to_pydict()
        yield df


# ================================
# BUILD FAISS INDEX
# ================================
def build_faiss_index():
    print(f"📂 Loading parquet: {PARQUET_PATH}")

    # Load schema
    pf = pq.ParquetFile(PARQUET_PATH)
    total_rows = pf.metadata.num_rows
    print(f"📌 Total rows: {total_rows:,}")

    # Dimension of embedding
    sample_batch = pf.read_row_group(0).to_pydict()
    dim = len(sample_batch["embedding"][0])
    print(f"📌 Embedding dimension: {dim}")

    # Create FAISS index
    index = faiss.IndexFlatL2(dim)
    metadata = []

    # Iterate row groups
    num_row_groups = pf.num_row_groups
    print(f"📦 Row groups: {num_row_groups}")

    for rg in range(num_row_groups):
        print(f"\n➡ Reading row group {rg+1}/{num_row_groups}")
        batch = pf.read_row_group(rg).to_pydict()

        embeddings = np.array(batch["embedding"], dtype="float32")

        # Add to FAISS
        index.add(embeddings)

        # Save metadata (doc_id, chunk_id, chunk_text)
        for d, c, t in zip(batch["doc_id"], batch["chunk_id"], batch["chunk"]):
            metadata.append({"doc_id": d, "chunk_id": c, "chunk": t})

        print(f"   + Added {len(embeddings):,} vectors → index size = {index.ntotal:,}")

    # Save index
    os.makedirs("vector_store", exist_ok=True)

    print(f"\n💾 Saving index → {INDEX_PATH}")
    faiss.write_index(index, INDEX_PATH)

    print(f"💾 Saving metadata → {META_PATH}")
    with open(META_PATH, "wb") as f:
        pickle.dump(metadata, f)

    print("\n🎉 DONE! FAISS index + metadata ready.")


if __name__ == "__main__":
    build_faiss_index()
