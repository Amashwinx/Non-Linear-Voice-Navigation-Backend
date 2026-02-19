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
# RAG Search  (FAISS + lexical fallback)
# ============================================
def rag_search(query, top_k=5, fetch_k=300, debug=False):
    """
    1) Use FAISS to get top `fetch_k` semantically close chunks.
    2) Prefer chunks that contain the main keyword (first token in query, e.g. 'ගිම්හානි').
    3) If FAISS results don't contain that keyword at all, do a lexical scan
       over the whole metadata to find chunks with that word.
    4) Return the best `top_k` after re-ranking.
    """

    # ---- FAISS semantic search (with normalized query) ----
    vec = embedder.encode([query], convert_to_numpy=True).astype(np.float32)
    faiss.normalize_L2(vec)
    scores, idx = index.search(vec, fetch_k)
    # -------------------------------------------------------

    # Query tokens
    query_tokens = [w.strip() for w in query.split() if w.strip()]
    # Use FIRST word as main token (good for Sinhala questions: "ගිම්හානි ගැන...")
    main_token = query_tokens[0] if query_tokens else None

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
            "text": text,
            "faiss_id": int(i),
        })

    # ---- Prefer docs containing the main keyword (e.g. 'ගිම්හානි') from FAISS ----
    docs_with_main = []
    if main_token:
        docs_with_main = [d for d in docs if main_token in d["text"]]

    if docs_with_main:
        docs_to_rank = docs_with_main
        source = "faiss_main_token"
    else:
        # ---- HARD FALLBACK: lexical scan over entire metadata ----
        lexical_docs = []
        if main_token:
            print(f"⚠️ FAISS did not return any chunks with '{main_token}'. Using lexical fallback...")
            for i, row in enumerate(metadata):
                text = row.get("chunk") or ""
                if main_token in text:
                    overlap = keyword_overlap(text)
                    lexical_docs.append({
                        "score": 0.0,  # we don't have FAISS scores here
                        "overlap": overlap,
                        "text": text,
                        "faiss_id": int(i),
                    })
                    # stop after fetch_k lexical hits
                    if len(lexical_docs) >= fetch_k:
                        break

        if lexical_docs:
            docs_to_rank = lexical_docs
            source = "lexical_fallback"
        else:
            # Truly no hits at all → fall back to all FAISS docs
            docs_to_rank = docs
            source = "faiss_all"

    # Re-rank: first by overlap, then by FAISS score
    docs_to_rank.sort(key=lambda d: (d["overlap"], d["score"]), reverse=True)

    # Optional debugging: see what we actually keep
    if debug:
        print("\n===== DEBUG: Top retrieved chunks (after re-ranking) =====")
        print(f"Source used: {source}")
        print(f"Main token: {main_token}")
        for rank, d in enumerate(docs_to_rank[:top_k], start=1):
            print(f"\n--- Result {rank} ---")
            print(
                f"FAISS ID: {d['faiss_id']} | Score: {d['score']:.4f} | "
                f"Overlap: {d['overlap']} | Main token in text: {main_token in d['text'] if main_token else False}"
            )
            print("Text snippet:", d["text"][:250].replace('\n', ' '))
        print("==========================================================\n")

    return docs_to_rank[:top_k]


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
            "කිරීම වැරදි වන නිසා, ඒවා මෙහි භාවිතා නොකරයි."
        )
    else:  # long
        return (
            "ඔබ ඉල්ලූ ප්‍රශ්නයට සෘජුව සම්බන්ධ තොරතුරු මෙම දත්ත සමුදායේ ලබාදී ඇති "
            "කට්ටලයන් තුළ හමු නොවෙන බව විමර්ශනයෙන් අනාවරණය වුණා.\n\n"
            "ඒ අනුව, ඉහත පිටු රැසට අයත් නොවන බාහිර දැනුම භාවිතා කර ඔබගේ ප්‍රශ්නයට "
            "උත්තරයක් සකස් කිරීමෙන් වඩා, මෙහි දත්ත තුළ එම තොරතුර නොමැති බව පැහැදිලිව "
            "දැනුම් දීමයි වත්මන් තොරතුරු මත පදනම් වූ නිවැරදි ක්‍රියාව."
        )


# ============================================
# RAG Answer Generation  (Mode: answer)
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

    try:
        completion = client.chat.completions.create(
            model="gpt-4o-mini",
            temperature=0.0,  # deterministic & non-creative
            messages=[
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content": user_msg}
            ]
        )
        return completion.choices[0].message.content
    except Exception as e:
        print("⚠️ OpenAI API connection error:", e)
        return (
            "පසුබිම් දත්ත සොයා ගැළපෙන කට්ටල ලබා ගත්තත්, "
            "OpenAI සේවාව සමඟ සම්බන්ධ වීමට නොහැකි නිසා උත්තරය ජනනය කළ නොහැකි වුණා."
        )


# ============================================
# Context Summarization  (Mode: summary)
# ============================================
def summarize_context(docs, style="small"):
    """
    Summarize the retrieved Sinhala chunks (WITHOUT QA),
    keeping your original 'small / medium / long' idea.
    """
    context = "\n\n".join(d["text"] for d in docs)

    SYSTEM = """
You are a Sinhala assistant. Summarize the given Sinhala text.

Styles:
- small: 2–3 sentence concise summary.
- medium: one paragraph.
- long: multi-paragraph detailed summary.
"""

    user_msg = f"Style: {style}\nText:\n{context}"

    try:
        completion = client.chat.completions.create(
            model="gpt-4o-mini",
            temperature=0.2,  # tiny bit of freedom for nicer language
            messages=[
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content": user_msg}
            ]
        )
        return completion.choices[0].message.content
    except Exception as e:
        print("⚠️ OpenAI API connection error (summary):", e)
        return (
            "පසුබිම් වචන රැස එකතු කළත්, OpenAI සේවාව සමඟ සම්බන්ධ වීමට "
            "නොහැකි නිසා සාරාංශය ජනනය කළ නොහැකි වුණා."
        )


# ============================================
# MAIN LOOP
# ============================================
if __name__ == "__main__":
    print("\n===== Sinhala RAG Tool =====")
    print("Modes: 'answer' (RAG QA) or 'summary' (context summary)")
    print("Type 'exit' to quit.\n")

    while True:
        mode = input("🔧 Mode (answer/summary): ").strip().lower()
        if mode == "exit":
            break
        if mode not in ("answer", "summary"):
            print("❌ Invalid mode. Type 'answer' or 'summary' or 'exit'.")
            continue

        query = input("📝 Query (Sinhala): ")
        if query.lower() == "exit":
            break

        print("\n🔍 Retrieving relevant chunks...")
        # use default fetch_k=300 now
        docs = rag_search(query, top_k=3, debug=True)

        if not docs:
            print("⚠️ No relevant context found from FAISS at all.")
            continue

        print("✨ Generating outputs...")

        if mode == "answer":
            small = answer_with_rag(query, docs, "small")
            medium = answer_with_rag(query, docs, "medium")
            long = answer_with_rag(query, docs, "long")
        else:  # summary mode
            small = summarize_context(docs, "small")
            medium = summarize_context(docs, "medium")
            long = summarize_context(docs, "long")

        print("\n===== OUTPUTS =====")
        print("\n🟢 SMALL:\n", small)
        print("\n🟡 MEDIUM:\n", medium)
        print("\n🔵 LONG:\n", long)

        # ============================
        # Optional TTS (user chooses)
        # ============================
        print("\n▶ Play audio version?")
        print("   s = small")
        print("   m = medium")
        print("   l = long")
        print("   n = none")

        choice = input("Your choice: ").strip().lower()

        def play_audio(text, label):
            try:
                print(f"🔊 Opening {label} audio...")
                speak_sinhala(text)
            except PermissionError:
                print(
                    "⚠️ Audio file is locked by another process.\n"
                    "Please close the media player and try again."
                )

        if choice == "s":
            play_audio(small, "SMALL")
        elif choice == "m":
            play_audio(medium, "MEDIUM")
        elif choice == "l":
            play_audio(long, "LONG")
        else:
            print("⏭️ Audio skipped.")

            