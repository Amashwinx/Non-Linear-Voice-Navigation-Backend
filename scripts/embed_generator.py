import pandas as pd
from tqdm import tqdm
import numpy as np
from sentence_transformers import SentenceTransformer


# ======================================================
#  LOCAL EMBEDDING GENERATOR (Parquet Output)
# ======================================================
class EmbeddingGenerator:
    def __init__(self, model_name="sentence-transformers/paraphrase-multilingual-mpnet-base-v2"):
        print(f"\n🟢 Loading Local Embedding Model: {model_name} ...\n")
        self.model_name = model_name
        self.model = SentenceTransformer(self.model_name)
        print("✔ Model loaded successfully!\n")

    # --------------------------------------------------
    # Generate single embedding
    # --------------------------------------------------
    def embed(self, text):
        if not isinstance(text, str) or text.strip() == "":
            return np.zeros(768).tolist()
        return self.model.encode(text).tolist()

    # --------------------------------------------------
    # Embed entire CSV file → Parquet
    # --------------------------------------------------
    def embed_csv_to_parquet(self, input_csv, output_parquet, chunk_col="chunk"):
        print(f"📥 Loading: {input_csv}")
        df = pd.read_csv(input_csv)
        print(f"📌 Rows to embed: {len(df)}\n")

        vectors = []
        for text in tqdm(df[chunk_col].fillna("").tolist(), desc="🔍 Embedding"):
            try:
                vectors.append(self.embed(text))
            except Exception as e:
                print(f"❌ Failed embedding: {e}")
                vectors.append(np.zeros(768).tolist())

        df["embedding"] = vectors

        print("\n💾 Saving Parquet (high compression)…")
        df.to_parquet(output_parquet, index=False, compression="zstd")

        print(f"✔ Parquet saved to: {output_parquet}")
        print("🎉 Completed successfully!")


# ======================================================
#  RUN DIRECTLY
# ======================================================
if __name__ == "__main__":
    generator = EmbeddingGenerator(
        model_name="sentence-transformers/paraphrase-multilingual-mpnet-base-v2"
    )

    generator.embed_csv_to_parquet(
        input_csv="data/cleaned/chunked_sinhala.csv",
        output_parquet="data/cleaned/embedded_sinhala.parquet",
        chunk_col="chunk"
    )
