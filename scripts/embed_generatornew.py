import pandas as pd
import numpy as np
from tqdm import tqdm
from sentence_transformers import SentenceTransformer
import pyarrow as pa
import pyarrow.parquet as pq


# ======================================================
#  LOCAL EMBEDDING GENERATOR (Batch + Parquet)
#  **Same model as your existing FAISS index**
#  → 768 dimension (paraphrase-multilingual-mpnet-base-v2)
# ======================================================
class BatchEmbeddingGenerator:
    def __init__(self, model_name="sentence-transformers/paraphrase-multilingual-mpnet-base-v2", batch_size=64):
        print(f"\n🟢 Loading local embedding model: {model_name} ...\n")
        self.model = SentenceTransformer(model_name)
        self.batch_size = batch_size
        print("✔ Model loaded successfully! (dim=768)\n")

    # --------------------------------------------------
    # Embed a batch of text
    # --------------------------------------------------
    def embed_batch(self, texts):
        cleaned = [t if isinstance(t, str) and t.strip() != "" else "" for t in texts]
        embeddings = self.model.encode(cleaned, show_progress_bar=False).tolist()
        return embeddings

    # --------------------------------------------------
    # Process CSV in chunks → Write embeddings to Parquet
    # --------------------------------------------------
    def embed_csv_to_parquet(self, input_csv, output_parquet, chunk_col="chunk", chunksize=5000):
        print(f"📥 Streaming CSV in chunks: {input_csv}")
        
        parquet_writer = None
        df_stream = pd.read_csv(input_csv, chunksize=chunksize)

        for df_chunk in df_stream:
            texts = df_chunk[chunk_col].fillna("").tolist()

            print(f"\n🔍 Embedding {len(texts)} rows (batch_size={self.batch_size})...")
            batch_vectors = []

            # Embedding in batches
            for i in tqdm(range(0, len(texts), self.batch_size)):
                batch = texts[i:i+self.batch_size]
                try:
                    batch_vectors.extend(self.embed_batch(batch))
                except Exception as e:
                    print(f"❌ Batch embedding failed: {e}")
                    # Fallback: insert zero vectors (768-dim)
                    for _ in batch:
                        batch_vectors.append(np.zeros(768).tolist())

            df_chunk["embedding"] = batch_vectors

            # Convert to Arrow Table
            table = pa.Table.from_pandas(df_chunk)

            if parquet_writer is None:
                parquet_writer = pq.ParquetWriter(output_parquet, table.schema, compression="zstd")

            parquet_writer.write_table(table)

        if parquet_writer:
            parquet_writer.close()

        print(f"\n✔ Embedding Parquet saved to: {output_parquet}")
        print("🎉 Completed successfully!")


# ======================================================
#  RUN MAIN
# ======================================================
if __name__ == "__main__":
    generator = BatchEmbeddingGenerator(
        model_name="sentence-transformers/paraphrase-multilingual-mpnet-base-v2",
        batch_size=64
    )

    generator.embed_csv_to_parquet(
        input_csv="data/cleaned/chunked_sinhala.csv",
        output_parquet="data/cleaned/embedded_sinhala.parquet",
        chunk_col="chunk",
        chunksize=5000
    )
