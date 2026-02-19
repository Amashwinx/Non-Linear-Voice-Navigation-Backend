import faiss
import pickle
import numpy as np
from sentence_transformers import SentenceTransformer

# ================================================================
# CONFIG — CHANGE ONLY IF YOU USE A NEW MODEL
# ================================================================

CURRENT_MODEL = "intfloat/multilingual-e5-large"

# ================================================================
# READ FAISS DIMENSION
# ================================================================

def check_faiss_dimension(index_path):
    print("\n===== CHECKING FAISS INDEX =====")
    try:
        index = faiss.read_index(index_path)
        dim = index.d  # vector dimension
        print(f"📐 Stored FAISS vector dimension: {dim}")
        return dim
    except Exception as e:
        print("❌ Failed to read FAISS index:", e)
        return None


# ================================================================
# READ METADATA
# ================================================================

def check_metadata(meta_path):
    print("\n===== CHECKING METADATA FILE =====")
    try:
        with open(meta_path, "rb") as f:
            meta = pickle.load(f)
        print(f"📄 Metadata entries: {len(meta)}")
        return meta
    except Exception as e:
        print("❌ Failed to load metadata:", e)
        return None


# ================================================================
# CHECK CURRENT MODEL OUTPUT DIMENSION
# ================================================================

def check_current_model_dim(model_name):
    print("\n===== CHECKING CURRENT MODEL DIMENSION =====")
    try:
        model = SentenceTransformer(model_name)
        test_vec = model.encode(["test"], convert_to_numpy=True)
        dim = test_vec.shape[1]
        print(f"📐 Current model ({model_name}) dimension: {dim}")
        return dim
    except Exception as e:
        print("❌ Failed to load embedding model:", e)
        return None


# ================================================================
# FINAL DECISION
# ================================================================

def final_decision(faiss_dim, current_dim):
    print("\n===== FINAL DECISION =====")

    if faiss_dim is None or current_dim is None:
        print("❌ Cannot determine compatibility → REBUILD RECOMMENDED")
        return

    if faiss_dim != current_dim:
        print(f"❌ MISMATCH! (FAISS = {faiss_dim}, model = {current_dim})")
        print("➡ REBUILD EMBEDDINGS REQUIRED")
    else:
        print("✅ Dimensions MATCH!")
        print("➡ Vector store is compatible with the current model.")
        print("⭐ If RAG results are irrelevant → rebuild anyway.")


# ================================================================
# MAIN
# ================================================================

if __name__ == "__main__":
    # CORRECT paths for your folder structure
    INDEX_PATH = "vector_store/faiss_index.bin"
    META_PATH  = "vector_store/metadata.pkl"

    # Run checks
    faiss_dim = check_faiss_dimension(INDEX_PATH)
    metadata_info = check_metadata(META_PATH)
    current_dim = check_current_model_dim(CURRENT_MODEL)

    final_decision(faiss_dim, current_dim)
