from __future__ import annotations
import pickle
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
from openai import OpenAI
from tts_sinhala import speak_sinhala


class VoiceNavigator:
    """
    Non-linear navigation over a temp PDF index.
    Text commands now; later you can plug in real voice->text easily.
    """

    def __init__(self, index_path: str, meta_path: str):
        self.index = faiss.read_index(index_path)
        with open(meta_path, "rb") as f:
            self.meta = pickle.load(f)

        self.embedder = SentenceTransformer("sentence-transformers/paraphrase-multilingual-mpnet-base-v2")
        self.client = OpenAI()

        self.cur = 0

    def clamp(self):
        self.cur = max(0, min(self.cur, len(self.meta) - 1))

    def info(self) -> str:
        r = self.meta[self.cur]
        return f"Chunk {self.cur}/{len(self.meta)-1} | Page {r.get('page')} | InPage {r.get('chunk_in_page')}"

    def read_current(self, tts: bool = True):
        self.clamp()
        r = self.meta[self.cur]
        text = r["chunk"]

        print("\n📍", self.info())
        print(text[:900] + ("..." if len(text) > 900 else ""))

        if tts:
            # plays using your current tts_sinhala implementation (user-select works best)
            speak_sinhala(text)

    def next(self):
        self.cur += 1
        self.read_current()

    def prev(self):
        self.cur -= 1
        self.read_current()

    def jump(self, idx: int):
        self.cur = idx
        self.read_current()

    def list_nearby(self, n: int = 12):
        start = max(0, self.cur - n // 2)
        end = min(len(self.meta), start + n)
        print("\n🧭 Nearby chunks:")
        for i in range(start, end):
            r = self.meta[i]
            snippet = r["chunk"].replace("\n", " ")
            snippet = snippet[:70] + ("..." if len(snippet) > 70 else "")
            mark = "👉" if i == self.cur else "  "
            print(f"{mark} {i:>6} | p{r.get('page')} | {snippet}")

    def search_jump(self, query: str, fetch_k: int = 20):
        vec = self.embedder.encode([query], convert_to_numpy=True).astype(np.float32)
        faiss.normalize_L2(vec)
        scores, idx = self.index.search(vec, fetch_k)
        best = int(idx[0][0])
        self.cur = best
        print(f"\n🔎 Jumped to best match chunk: {best} (score={float(scores[0][0]):.4f})")
        self.read_current(tts=False)

    def _retrieve_context(self, query: str, top_k: int = 4) -> str:
        vec = self.embedder.encode([query], convert_to_numpy=True).astype(np.float32)
        faiss.normalize_L2(vec)
        scores, idx = self.index.search(vec, top_k)
        parts = []
        for rank, i in enumerate(idx[0], start=1):
            r = self.meta[int(i)]
            parts.append(f"[Chunk {rank} | page {r.get('page')}]\n{r['chunk']}")
        return "\n\n".join(parts)

    def summarize(self, style: str):
        self.clamp()
        r = self.meta[self.cur]
        text = r["chunk"]

        SYSTEM = (
            "You are a Sinhala assistant. Summarize the given Sinhala text.\n\n"
            "Styles:\n"
            "- small: 2–3 sentence concise summary.\n"
            "- medium: one paragraph.\n"
            "- long: multi-paragraph detailed summary.\n"
        )
        user_msg = f"Style: {style}\nText:\n{text}"

        out = self.client.chat.completions.create(
            model="gpt-4o-mini",
            temperature=0.2,
            messages=[{"role": "system", "content": SYSTEM},
                      {"role": "user", "content": user_msg}]
        ).choices[0].message.content

        print("\n🧾 SUMMARY:\n", out)
        speak_sinhala(out)

    def answer(self, question: str, style: str):
        context = self._retrieve_context(question, top_k=4)

        SYSTEM = """
You are a helpful Sinhala assistant.

CRITICAL RULES:
1. Use ONLY the information explicitly present in the context.
2. Do NOT use outside knowledge.
3. If context is insufficient, say clearly (in Sinhala) that it is not available in the given text.
4. Answer fully in Sinhala.

Styles:
- small  = concise answer in 2–3 sentences.
- medium = one paragraph explanation.
- long   = multi-paragraph detailed explanation in Sinhala.
"""
        user_msg = f"Question:\n{question}\n\nContext:\n{context}\n\nStyle: {style}"

        out = self.client.chat.completions.create(
            model="gpt-4o-mini",
            temperature=0.0,
            messages=[{"role": "system", "content": SYSTEM},
                      {"role": "user", "content": user_msg}]
        ).choices[0].message.content

        print("\n✅ ANSWER:\n", out)
        speak_sinhala(out)

    def run(self):
        print("\n===== Voice Navigation (Text Commands) =====")
        print("Commands:")
        print("  read")
        print("  next | prev")
        print("  jump <idx>")
        print("  list")
        print("  where")
        print("  search <query>        (jump to best matching section)")
        print("  summarize <small|medium|long>")
        print("  answer <small|medium|long> : <question>")
        print("  exit\n")

        self.read_current(tts=False)

        while True:
            cmd = input("\n🎤 Command: ").strip()
            if not cmd:
                continue

            if cmd == "exit":
                break
            elif cmd == "read":
                self.read_current()
            elif cmd == "next":
                self.next()
            elif cmd == "prev":
                self.prev()
            elif cmd.startswith("jump "):
                try:
                    self.jump(int(cmd.split(" ", 1)[1].strip()))
                except:
                    print("❌ Usage: jump 120")
            elif cmd == "list":
                self.list_nearby()
            elif cmd == "where":
                print("📍", self.info())
            elif cmd.startswith("search "):
                q = cmd.split(" ", 1)[1].strip()
                self.search_jump(q)
            elif cmd.startswith("summarize "):
                style = cmd.split(" ", 1)[1].strip().lower()
                if style not in ("small", "medium", "long"):
                    print("❌ summarize small|medium|long")
                else:
                    self.summarize(style)
            elif cmd.startswith("answer "):
                # format: answer small : question
                try:
                    rest = cmd[len("answer "):].strip()
                    style_part, q = rest.split(":", 1)
                    style = style_part.strip().lower()
                    q = q.strip()
                    if style not in ("small", "medium", "long") or not q:
                        raise ValueError
                    self.answer(q, style)
                except:
                    print("❌ Usage: answer small : ගිම්හානි චරිතය ගැන කියන්න")
            else:
                print("❌ Unknown command.")
