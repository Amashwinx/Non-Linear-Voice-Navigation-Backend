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
# RAG Search  (FAISS + lexical re-ranking)
# ============================================
def rag_search(query, top_k=5, fetch_k=50, debug=False):
    """
    1) Use FAISS to get top `fetch_k` semantically close chunks.
    2) Re-rank them using simple Sinhala keyword overlap with the query.
    3) Return the best `top_k` after re-ranking.
    """
    # FAISS semantic search
    vec = embedder.encode([query], convert_to_numpy=True).astype(np.float32)
    scores, idx = index.search(vec, fetch_k)

    # Query tokens for overlap (very simple)
    query_tokens = [w.strip() for w in query.split() if w.strip()]

    def keyword_overlap(text: str) -> int:
        # Count how many query tokens appear as substrings in the text
        return sum(1 for t in query_tokens if t in text)

    docs = []
    for i, score in zip(idx[0], scores[0]):
        text = metadata[i]["chunk"]
        overlap = keyword_overlap(text)
        docs.append({
            "score": float(score),
            "overlap": overlap,
            "text": text
        })

    # Re-rank: first by overlap (desc), then by FAISS score (desc)
    docs.sort(key=lambda d: (d["overlap"], d["score"]), reverse=True)

    # Optional debugging: see what we actually retrieved
    if debug:
        print("\n===== DEBUG: Top retrieved chunks (after re-ranking) =====")
        for rank, d in enumerate(docs[:top_k], start=1):
            print(f"\n--- Result {rank} ---")
            print(f"Score: {d['score']:.4f} | Overlap: {d['overlap']}")
            print("Text snippet:", d["text"][:250].replace("\n", " "))
        print("==========================================================\n")

    # Return only the top_k
    return docs[:top_k]


# ============================================
# Helper: no-info templates (Sinhala)
# ============================================
def no_info_answer(style: str) -> str:
    if style == "small":
        return "මෙම ලබාදී ඇති පිටු රැස තුළින් ඔබ ඇසූ ප්‍රශ්නයට සම්බන්ධ තොරතුරු හමු නොවුණා."
    elif style == "medium":
        return (
            "ලබාදී ඇති කට්ටලය තුළ ඔබගේ ප්‍රශ්නයට සෘජුව සම්බන්ධ විය හැකි "
            "තොරතුරු අඩංගු නොවන නිසා, විශ්වාසදායක සහ සත්‍යඩංගු පිළිතුරක් "
            "ලබා දිය නොහැක. මෙම දත්ත සමුදායෙන් පිටත දැනුම භාවිතා කර උත්තර "
            "කිරීම වැරදි වන නිසා, එය hereදී නොකෙරේ."
        )
    else:  # long
        return (
            "ඔබ ඉල්ලූ ප්‍රශ්නයට සෘජුව සම්බන්ධ තොරතුරු මෙම දත්ත සමුදායේ ලබාදී ඇති "
            "කට්ටලයන් තුළ හමු නොවෙන බව විමර්ශනයෙන් අනාවරණය වුණා.\n\n"
            "ඒ අනුව, ඉහත පිටු රැසට අයත් නොවන බාහිර දැනුම භාවිතා කර ඔබගේ ප්‍රශ්නයට "
            "උත්තරයක් හදන්නේ එම දත්ත සමුදාය මත පදනම් නොවූ අනුමාන සහ උපකල්පනා "
            "වලට spaceදීමක් බවින් සැලකේ. එවකට වඩා නිවැරදි ක්‍රමය වන්නේ, "
            "මෙම දත්ත තුළ එම තොරතුර නොමැති බව පැහැදිලිව දැනුම් දීමයි."
        )


# ============================================
# RAG Answer Generation
# ============================================
def answer_with_rag(query, docs, style="small"):
    """
    Generate a Sinhala answer to `query` using the retrieved `docs`.
    style: 'small' | 'medium' | 'long'
    """

    # If even after re-ranking there is *zero* overlap in all docs -> clearly no info
    if docs and all(d.get("overlap", 0) == 0 for d in docs):
        return no_info_answer(style)

    # Build context
    context = "\n\n".join(
        [f"[Chunk {i+1}]\n{d['text']}" for i, d in enumerate(docs)]
    )

    SYSTEM = """
You are a helpful Sinhala assistant.

You will receive:
- A user question in Sinhala.
- Several Sinhala context passages (chunks) retrieved from a database.

CRITICAL RULES (DO NOT BREAK):
1. Use ONLY the information explicitly present in the context.
2. You are FORBIDDEN to use any outside knowledge or guesses.
3. If the context does not contain enough information to answer,
   you MUST clearly say (in Sinhala) that the answer is not available
   in the given පිටු රැස, and you MUST NOT add any extra facts.
4. Do NOT generalize, imagine, or define concepts that are not mentioned.
5. Answer fully in Sinhala.

Styles:
- small  = concise answer in 2–3 sentences.
- medium = one paragraph explanation.
- long   = multi-paragraph, detailed explanation in Sinhala.
"""

    user_msg = f"""
ප්‍රශ්නය (Sinhala / User Question):
{query}

අදාළ පසුබිම් පිටු රැස (Sinhala Context, multiple chunks):
{context}

අවශ්‍ය රීතිය (Required style): {style}

ඉහත පිටු රැස තුළ ඇති දත්ත පමණක් භාවිතා කරමින්, අවසාන උත්තරය Sinhala වලින් පමණක් ඉදිරිපත් කරන්න.
"""

    completion = client.chat.completions.create(
        model="gpt-4o-mini",
        temperature=0.0,  # deterministic & non-creative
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
        # Turn debug=True once to see what comes back
        docs = rag_search(query, top_k=3, fetch_k=50, debug=True)

        if not docs:
            print("⚠️ No relevant context found from FAISS at all.")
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
            try:
                speak_sinhala(small)
            except PermissionError:
                print("⚠️ Audio file is locked by another process. "
                      "Please close any player using it and try again.")
