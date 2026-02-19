import faiss
import pickle

# load
index = faiss.read_index("vector_store/faiss_index.bin")
with open("vector_store/metadata.pkl","rb") as f:
    meta = pickle.load(f)

print("FAISS vectors:", index.ntotal)
print("Metadata rows:", len(meta))

# check first 5 rows
for i in range(5):
    print("\nID:", i)
    print("Text:", meta[i]["chunk"][:200])
