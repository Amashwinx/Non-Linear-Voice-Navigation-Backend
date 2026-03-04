from __future__ import annotations
from pathlib import Path
import re
import pickle
import faiss
import numpy as np
import io
from contextlib import redirect_stdout
from sentence_transformers import SentenceTransformer
from openai import OpenAI
from tts_sinhala import speak_sinhala


class VoiceNavigator:
    """
    Non-linear navigation over a temp PDF/TXT index.

    Supports:
      - read (read current chunk)
      - next / prev
      - jump <idx>
      - list
      - where
      - sections
      - jump_section <n> / jump section <n>
      - next_section / prev_section
      - read_section (current section) / read_section <n> (by section index)
      - search <query> (chunk-level search + heading lexical fallback)
      - search_sentence <query> (sentence-level semantic search if sent_index exists)
      - summarize <small|medium|long> (current chunk)
      - summarize_doc <small|medium|long> (whole document)
      - answer <style> : <q> (current section)
      - answer_chunk <style> : <q> (current chunk)
      - answer_doc <style> : <q> (whole doc; chapter-aware)
    """


    def __init__(self, index_path: str, meta_path: str):
        # -------------------------
        # Load CHUNK index + metadata
        # -------------------------
        self.index = faiss.read_index(index_path)
        with open(meta_path, "rb") as f:
            self.meta = pickle.load(f)

        self.embedder = SentenceTransformer(
            "sentence-transformers/paraphrase-multilingual-mpnet-base-v2"
        )
        self.client = OpenAI()

        self.cur = 0

        # -------------------------
        # Sentence-level index (optional)
        # -------------------------
        self.sent_index = None
        self.sent_meta = None

        base_dir = Path(index_path).parent
        sent_index_path = base_dir / "sent_index.bin"
        sent_meta_path = base_dir / "sent_meta.pkl"

        if sent_index_path.exists() and sent_meta_path.exists():
            print("✅ Sentence index detected — loading...")
            self.sent_index = faiss.read_index(str(sent_index_path))
            with open(sent_meta_path, "rb") as f:
                self.sent_meta = pickle.load(f)
            print(f"✅ Loaded {len(self.sent_meta)} sentences")
        else:
            print("⚠️ No sentence index found")


 
        # -------------------------
        # Backend TTS memory (IMPORTANT for /command_tts)
        # -------------------------
        self.last_spoken_text = ""

        # -------------------------
        # Section mapping
        # -------------------------
        self.section_order, self.section_start_idx = self._build_section_index()
    # ----------------------------
    # Helpers
    # ----------------------------
    def clamp(self):
        self.cur = max(0, min(self.cur, len(self.meta) - 1))

    def _cur_section(self) -> str:
        self.clamp()
        sec = (self.meta[self.cur].get("section") or "").strip()
        if not sec or sec == "NO_HEADING":
            return "SECTION_START"
        return sec

    def _build_section_index(self):
        order = []
        start_idx = {}
        for i, r in enumerate(self.meta):
            sec = (r.get("section") or "").strip()
            if not sec or sec == "NO_HEADING":
                sec = "SECTION_START"
            if sec not in start_idx:
                start_idx[sec] = i
                order.append(sec)
        return order, start_idx

    def _section_bounds(self, section_title: str):
        if section_title not in self.section_start_idx:
            return None, None
        start = self.section_start_idx[section_title]
        idx_in_order = self.section_order.index(section_title)
        if idx_in_order == len(self.section_order) - 1:
            end = len(self.meta)
        else:
            next_sec = self.section_order[idx_in_order + 1]
            end = self.section_start_idx[next_sec]
        return start, end

    def info(self) -> str:
        r = self.meta[self.cur]
        sec = (r.get("section") or "").strip()
        sec_show = (
            f" | {sec}" if sec and sec not in ("NO_HEADING", "SECTION_START") else ""
        )
        return (
            f"Chunk {self.cur}/{len(self.meta)-1} | "
            f"Page {r.get('page')} | InPage {r.get('chunk_in_page')}{sec_show}"
        )

    def _starts_with_section(self, snippet: str, section: str) -> bool:
        if not section:
            return False
        s = snippet.strip().lower()
        sec = section.strip().lower()
        return s.startswith(sec)

    # ----------------------------
    # Read current
    # ----------------------------
    def read_current(self, tts: bool = True):
        self.clamp()
        r = self.meta[self.cur]
        text = r.get("chunk") or ""

        # ✅ store what should be spoken
        self.last_spoken_text = text

        print("\n📍", self.info())
        print(text[:900] + ("..." if len(text) > 900 else ""))

        if tts:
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

     # ----------------------------
    # List nearby + read list
    # ----------------------------
    def list_nearby(self, n: int = 12):
        start = max(0, self.cur - n // 2)
        end = min(len(self.meta), start + n)

        print("\n🧭 Nearby chunks:")
        for i in range(start, end):
            r = self.meta[i]
            snippet = (r.get("chunk") or "").replace("\n", " ").strip()
            snippet = snippet[:70] + ("..." if len(snippet) > 70 else "")
            mark = "👉" if i == self.cur else "  "

            sec = (r.get("section") or "").strip()
            show_sec = (
                sec
                and sec not in ("NO_HEADING", "SECTION_START")
                and len(sec) <= 45
                and not self._starts_with_section(snippet, sec)
            )
            sec_short = f" | {sec}" if show_sec else ""

            print(f"{mark} {i:>6} | p{r.get('page')} | {snippet}{sec_short}")

    def list_read(self, n: int = 12):
        start = max(0, self.cur - n // 2)
        end = min(len(self.meta), start + n)

        lines = []
        for i in range(start, end):
            r = self.meta[i]
            sec = (r.get("section") or "").strip()
            snippet = (r.get("chunk") or "").replace("\n", " ").strip()
            snippet = snippet[:90] + ("..." if len(snippet) > 90 else "")

            if sec and sec not in ("NO_HEADING", "SECTION_START") and not self._starts_with_section(snippet, sec):
                lines.append(f"{i} වැනි කොටස: {sec}. {snippet}")
            else:
                lines.append(f"{i} වැනි කොටස: {snippet}")

        text_to_read = "\n".join(lines)
        self.last_spoken_text = text_to_read
        print("\n🔊 Reading list...")
        speak_sinhala(text_to_read)

     # ----------------------------
    # Chunk-level search (lexical heading first, semantic fallback)
    # ----------------------------
    def search_jump(self, query: str, fetch_k: int = 20):
        q = (query or "").strip()
        if not q:
            print("❌ Usage: search <query>")
            return

        q_low = q.lower()
        heading_keywords = ["අධ්‍යාය", "අධ්යය", "අධ්යාය", "පරිච්ඡේද", "chapter"]
        looks_like_heading = any(k in q_low for k in heading_keywords) or re.search(
            r"\b[0-9]{1,3}\b", q_low
        )

        if looks_like_heading:
            best_i = None
            best_score = -1
            tokens = [t for t in re.split(r"\s+", q_low) if t]
            num_match = re.search(r"\b([0-9]{1,3})\b", q_low)
            wanted_num = num_match.group(1) if num_match else None

            for i, r in enumerate(self.meta):
                sec = (r.get("section") or "").lower()
                if not sec:
                    continue
                score = sum(1 for t in tokens if t in sec)
                if wanted_num and wanted_num in sec:
                    score += 3
                if score > best_score:
                    best_score = score
                    best_i = i

            if best_i is not None and best_score > 0:
                self.cur = best_i
                print(f"\n🔎 (Lexical) Jumped to best heading match chunk: {best_i} (score={best_score})")
                self.read_current(tts=False)
                return

            print("⚠️ No exact heading match found. Falling back to semantic search...")

        vec = self.embedder.encode([q], convert_to_numpy=True).astype(np.float32)
        faiss.normalize_L2(vec)
        scores, idx = self.index.search(vec, fetch_k)

        best = int(idx[0][0])
        self.cur = best
        print(f"\n🔎 (Semantic) Jumped to best match chunk: {best} (score={float(scores[0][0]):.4f})")
        self.read_current(tts=False)


    def search_sentence(self, query: str, top_k: int = 5):
        """
        Sentence-level semantic search.
        Finds best matching sentences instead of chunks.
        """

        if self.sent_index is None or self.sent_meta is None:
         print("❌ Sentence index not loaded.")
         return

        q = (query or "").strip()
        if not q:
         print("❌ Usage: search_sentence <query>")
         return

        vec = self.embedder.encode(
        [q],
        convert_to_numpy=True
            ).astype(np.float32)

        faiss.normalize_L2(vec)

        scores, idx = self.sent_index.search(vec, top_k)

        print("\n🔎 Best matching sentences:")

        for rank, sid in enumerate(idx[0]):
            r = self.sent_meta[int(sid)]

            sec = r.get("section") or "SECTION_START"
            txt = r.get("text") or ""

            print(
                f"{rank+1}. "
                f"(score={float(scores[0][rank]):.3f}) "
                f"{sec} :: {txt}"
            )
    # ----------------------------
    # Sections
    # ----------------------------
    def sections(self):
        print("\n📚 Sections found:")
        for i, sec in enumerate(self.section_order):
            start = self.section_start_idx[sec]
            label = sec if sec != "SECTION_START" else "(No Heading Section)"
            print(f"  {i}. {label}  (start chunk {start})")

    def sections_read(self):
        lines = ["අංශ ලැයිස්තුව මෙන්න."]
        for i, sec in enumerate(self.section_order):
            start = self.section_start_idx[sec]
            label = sec if sec != "SECTION_START" else "ශීර්ෂයක් නැති කොටස"
            lines.append(f"{i} වන අංශය: {label}. ආරම්භ කොටස {start}.")
        text_to_read = "\n".join(lines)
        self.last_spoken_text = text_to_read
        print("\n🔊 Reading sections...")
        speak_sinhala(text_to_read)

    def jump_section(self, section_number: int):
        if section_number < 0 or section_number >= len(self.section_order):
            print("❌ Invalid section number. Use: sections")
            return
        sec = self.section_order[section_number]
        self.cur = self.section_start_idx[sec]
        print(f"\n➡️ Jumped to section {section_number}: {sec}")
        self.read_current(tts=False)

    def next_section(self):
        cur_sec = self._cur_section()
        idx = self.section_order.index(cur_sec)
        if idx >= len(self.section_order) - 1:
            print("⚠️ Already at the last section.")
            return
        next_sec = self.section_order[idx + 1]
        self.cur = self.section_start_idx[next_sec]
        print(f"\n➡️ Next section: {next_sec}")
        self.read_current(tts=False)

    def prev_section(self):
        cur_sec = self._cur_section()
        idx = self.section_order.index(cur_sec)
        if idx <= 0:
            print("⚠️ Already at the first section.")
            return
        prev_sec = self.section_order[idx - 1]
        self.cur = self.section_start_idx[prev_sec]
        print(f"\n⬅️ Previous section: {prev_sec}")
        self.read_current(tts=False)

    def _read_section_by_title(self, sec: str):
        start, end = self._section_bounds(sec)
        if start is None:
            print("⚠️ No section info found.")
            return

        print(f"\n🔊 Reading whole section: {sec}  (chunks {start}..{end-1})")

        full_text = []
        for i in range(start, end):
            t = (self.meta[i].get("chunk") or "").strip()
            if t:
                full_text.append(t)

        text_to_read = "\n\n".join(full_text)

        # ✅ store for backend MP3
        self.last_spoken_text = text_to_read

        print(text_to_read[:900] + ("..." if len(text_to_read) > 900 else ""))
        speak_sinhala(text_to_read)

    def read_section(self, section_number: int | None = None):
        if section_number is None:
            sec = self._cur_section()
            self._read_section_by_title(sec)
            return

        if section_number < 0 or section_number >= len(self.section_order):
            print("❌ Usage: read_section 2  (check with: sections)")
            return

        sec = self.section_order[section_number]
        self._read_section_by_title(sec)
    # ----------------------------
    # Summaries
    # ----------------------------
    def summarize(self, style: str):
        self.clamp()
        text = self.meta[self.cur].get("chunk") or ""

        SYSTEM = (
            "You are a Sinhala assistant. Summarize the given Sinhala text.\n\n"
            "Styles:\n"
            "- small: 2–3 sentence concise summary.\n"
            "- medium: one paragraph.\n"
            "- long: multi-paragraph detailed summary.\n"
        )
        user_msg = f"Style: {style}\nText:\n{text}"

        out = (
            self.client.chat.completions.create(
                model="gpt-4o-mini",
                temperature=0.2,
                messages=[
                    {"role": "system", "content": SYSTEM},
                    {"role": "user", "content": user_msg},
                ],
            )
            .choices[0]
            .message.content
        )

        self.last_spoken_text = out
        print("\n🧾 SUMMARY:\n", out)
        speak_sinhala(out)

    def summarize_document(self, style: str, batch_chars: int = 4500):
        SYSTEM = """
You are a Sinhala assistant. Summarize the given Sinhala text.

Styles:
- small: 2–3 sentence concise summary.
- medium: one paragraph.
- long: multi-paragraph detailed summary.

Rules:
- Cover the whole document (main topics + structure).
- Do NOT add outside knowledge.
""".strip()

        batches = []
        cur = ""
        for row in self.meta:
            t = (row.get("chunk") or "").strip()
            if not t:
                continue
            if len(cur) + len(t) + 2 <= batch_chars:
                cur = (cur + "\n\n" + t).strip()
            else:
                if cur.strip():
                    batches.append(cur.strip())
                cur = t
        if cur.strip():
            batches.append(cur.strip())

        if not batches:
            print("⚠️ No text to summarize in this document.")
            return

        print(f"\n📚 Document batches: {len(batches)}")

        partials = []
        for i, b in enumerate(batches, start=1):
            print(f"🧩 Summarizing batch {i}/{len(batches)}...")
            user_msg = f"Style: medium\nText:\n{b}"
            out = (
                self.client.chat.completions.create(
                    model="gpt-4o-mini",
                    temperature=0.2,
                    messages=[
                        {"role": "system", "content": SYSTEM},
                        {"role": "user", "content": user_msg},
                    ],
                )
                .choices[0]
                .message.content
            )
            partials.append(out)

        print("🧾 Creating final overall summary...")
        combined = "\n\n".join(partials)
        user_msg = f"Style: {style}\nText:\n{combined}"

        final = (
            self.client.chat.completions.create(
                model="gpt-4o-mini",
                temperature=0.2,
                messages=[
                    {"role": "system", "content": SYSTEM},
                    {"role": "user", "content": user_msg},
                ],
            )
            .choices[0]
            .message.content
        )

        self.last_spoken_text = final
        print("\n📄 OVERALL PDF SUMMARY:\n", final)
        speak_sinhala(final)

    # ----------------------------
    # Answer helpers
    # ----------------------------
    def _ask_openai_with_context(self, question: str, context: str, style: str) -> str:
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
""".strip()

        user_msg = f"Question:\n{question}\n\nContext:\n{context}\n\nStyle: {style}"

        return (
            self.client.chat.completions.create(
                model="gpt-4o-mini",
                temperature=0.0,
                messages=[
                    {"role": "system", "content": SYSTEM},
                    {"role": "user", "content": user_msg},
                ],
            )
            .choices[0]
            .message.content
        )

    def _retrieve_doc_context(self, query: str, top_k: int = 8) -> str:
        vec = self.embedder.encode([query], convert_to_numpy=True).astype(np.float32)
        faiss.normalize_L2(vec)

        fetch_k = max(top_k * 4, 20)
        scores, idx = self.index.search(vec, fetch_k)

        parts = []
        for i in idx[0]:
            r = self.meta[int(i)]
            chunk = (r.get("chunk") or "").strip()
            if not chunk:
                continue
            if len(chunk) < 40:
                continue

            sec = (r.get("section") or "").strip()
            sec_line = f" | {sec}" if sec and sec not in ("NO_HEADING", "SECTION_START") else ""
            parts.append(f"[page {r.get('page')}{sec_line}]\n{chunk}")

            if len(parts) >= top_k:
                break

        return "\n\n".join(parts)

    def _retrieve_section_context(self, section_title: str) -> str:
        start, end = self._section_bounds(section_title)
        if start is None:
            return ""
        parts = []
        for i in range(start, end):
            parts.append(self.meta[i].get("chunk") or "")
        return "\n\n".join(p for p in parts if p.strip())
     # ----------------------------
    # Answer
    # ----------------------------
    def answer(self, question: str, style: str, scope: str = "section"):
        self.clamp()

        if scope == "chunk":
            r = self.meta[self.cur]
            context = f"[Current Chunk | page {r.get('page')}]\n{r.get('chunk')}"
            label = "CURRENT CHUNK"
        else:
            sec = self._cur_section()
            context = self._retrieve_section_context(sec)
            label = f"CURRENT SECTION: {sec}"

        if not context.strip():
            print("⚠️ No context available for answering.")
            return

        out = self._ask_openai_with_context(question, context, style)
        self.last_spoken_text = out
        print(f"\n✅ ANSWER ({label}):\n", out)
        speak_sinhala(out)

    def answer_doc(self, question: str, style: str):
        q = (question or "").strip()
        q_low = q.lower()

        heading_keywords = ["අධ්‍යාය", "අධ්යය", "අධ්යාය", "පරිච්ඡේද", "chapter"]
        looks_like_heading = any(k in q_low for k in heading_keywords) or re.search(
            r"\b[0-9]{1,3}\b", q_low
        )

        if looks_like_heading:
            best_sec = None
            best_score = -1

            tokens = [t for t in re.split(r"\s+", q_low) if t]
            num_match = re.search(r"\b([0-9]{1,3})\b", q_low)
            wanted_num = num_match.group(1) if num_match else None

            for sec in self.section_order:
                sec_low = sec.lower()
                score = sum(1 for t in tokens if t in sec_low)
                if wanted_num and wanted_num in sec_low:
                    score += 3
                if score > best_score:
                    best_score = score
                    best_sec = sec

            if best_sec and best_score > 0:
                context = self._retrieve_section_context(best_sec)
                if context.strip():
                    out = self._ask_openai_with_context(q, context, style)
                    self.last_spoken_text = out
                    print(f"\n✅ ANSWER (TARGET SECTION: {best_sec}):\n", out)
                    speak_sinhala(out)
                    return

        context = self._retrieve_doc_context(q, top_k=8)
        out = self._ask_openai_with_context(q, context, style)
        self.last_spoken_text = out
        print("\n✅ ANSWER (WHOLE DOC):\n", out)
        speak_sinhala(out)

     # ----------------------------
    # API-friendly command runner
    # ----------------------------
    def process_command(self, cmd: str) -> str:
        cmd = (cmd or "").strip()
        cmd_low = cmd.lower()
        if not cmd:
            return "❌ Empty command"

        buf = io.StringIO()
        with redirect_stdout(buf):
            if cmd_low == "exit":
                print("✅ exit (ignored in API mode)")

            elif cmd_low == "read":
                # ✅ store for backend MP3 (API mode is silent)
                self.last_spoken_text = (self.meta[self.cur].get("chunk") or "").strip()
                self.read_current(tts=False)

            elif cmd_low == "next":
                self.cur += 1
                self.read_current(tts=False)

            elif cmd_low == "prev":
                self.cur -= 1
                self.read_current(tts=False)

            elif cmd_low.startswith("jump "):
                try:
                    self.jump(int(cmd.split(" ", 1)[1].strip()))
                except:
                    print("❌ Usage: jump 120")

            elif cmd_low == "list":
                self.list_nearby()

            elif cmd_low == "where":
                print("📍", self.info())

            elif cmd_low == "sections":
                self.sections()

            elif cmd_low == "sections_read":
                print("✅ sections_read disabled in API mode (use sections).")

            elif cmd_low.startswith("jump_section "):
                try:
                    n = int(cmd.split(" ", 1)[1].strip())
                    self.jump_section(n)
                except:
                    print("❌ Usage: jump_section 2")

            elif cmd_low.startswith("jump section "):
                try:
                    n = int(cmd.split(" ", 2)[2].strip())
                    self.jump_section(n)
                except:
                    print("❌ Usage: jump section 2")

            elif cmd_low == "read_section":
                # terminal method does TTS; in API we want silent behavior:
                sec = self._cur_section()
                start, end = self._section_bounds(sec)
                if start is None:
                    print("⚠️ No section info found.")
                else:
                    full_text = []
                    for i in range(start, end):
                        t = (self.meta[i].get("chunk") or "").strip()
                        if t:
                            full_text.append(t)
                    text_to_read = "\n\n".join(full_text)
                    self.last_spoken_text = text_to_read
                    print(text_to_read[:1200] + ("..." if len(text_to_read) > 1200 else ""))

            elif cmd_low.startswith("read_section "):
                try:
                    n = int(cmd.split(" ", 1)[1].strip())
                    sec = self.section_order[n]
                    start, end = self._section_bounds(sec)
                    if start is None:
                        print("⚠️ No section info found.")
                    else:
                        full_text = []
                        for i in range(start, end):
                            t = (self.meta[i].get("chunk") or "").strip()
                            if t:
                                full_text.append(t)
                        text_to_read = "\n\n".join(full_text)

                        # ✅ store for backend MP3
                        self.last_spoken_text = text_to_read

                        print(text_to_read[:1200] + ("..." if len(text_to_read) > 1200 else ""))
                except:
                    print("❌ Usage: read_section 2")

            elif cmd_low == "next_section":
                self.next_section()

            elif cmd_low == "prev_section":
                self.prev_section()

            elif cmd_low.startswith("search_sentence "):
                q = cmd.split(" ", 1)[1].strip()
                self.search_sentence(q)

            elif cmd_low.startswith("search "):
                q = cmd.split(" ", 1)[1].strip()
                self.search_jump(q)

            elif cmd_low.startswith("summarize_doc "):
                style = cmd.split(" ", 1)[1].strip().lower()
                if style not in ("small", "medium", "long"):
                    print("❌ summarize_doc small|medium|long")
                else:
                    self.summarize_document(style)

            elif cmd_low.startswith("summarize "):
                style = cmd.split(" ", 1)[1].strip().lower()
                if style not in ("small", "medium", "long"):
                    print("❌ summarize small|medium|long")
                else:
                    self.summarize(style)

            elif cmd_low.startswith("answer_doc "):
                try:
                    rest = cmd[len("answer_doc "):].strip()
                    style_part, q = rest.split(":", 1)
                    style = style_part.strip().lower()
                    q = q.strip()
                    if style not in ("small", "medium", "long") or not q:
                        raise ValueError
                    self.answer_doc(q, style)
                except:
                    print("❌ Usage: answer_doc small : ප්‍රශ්නය මෙතන")

            elif cmd_low.startswith("answer_chunk "):
                try:
                    rest = cmd[len("answer_chunk "):].strip()
                    style_part, q = rest.split(":", 1)
                    style = style_part.strip().lower()
                    q = q.strip()
                    if style not in ("small", "medium", "long") or not q:
                        raise ValueError
                    self.answer(q, style, scope="chunk")
                except:
                    print("❌ Usage: answer_chunk small : ප්‍රශ්නය මෙතන")

            elif cmd_low.startswith("answer "):
                try:
                    rest = cmd[len("answer "):].strip()
                    style_part, q = rest.split(":", 1)
                    style = style_part.strip().lower()
                    q = q.strip()
                    if style not in ("small", "medium", "long") or not q:
                        raise ValueError
                    self.answer(q, style, scope="section")
                except:
                    print("❌ Usage: answer small : ප්‍රශ්නය මෙතන")

            else:
                print("❌ Unknown command.")

        return buf.getvalue().strip()


    # ----------------------------
    # Terminal mode loop
    # ----------------------------
    def run(self):
        print("\n===== Voice Navigation (Text Commands) =====")
        print("Commands:")
        print("  read")
        print("  next | prev")
        print("  jump <idx>")
        print("  list | list_read")
        print("  where")
        print("  sections | sections_read | jump_section <n> | jump section <n>")
        print("  read_section            (current)")
        print("  read_section <n>        (by number)")
        print("  next_section | prev_section")
        print("  search <query>")
        print("  search_sentence <query>")
        print("  summarize <small|medium|long>")
        print("  summarize_doc <small|medium|long>")
        print("  answer <small|medium|long> : <question>")
        print("  answer_chunk <small|medium|long> : <question>")
        print("  answer_doc <small|medium|long> : <question>")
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
            elif cmd.startswith("jump section "):
                try:
                    n = int(cmd.split("jump section ", 1)[1].strip())
                    self.jump_section(n)
                except:
                    print("❌ Usage: jump section 2")
            elif cmd.startswith("jump "):
                try:
                    self.jump(int(cmd.split(" ", 1)[1].strip()))
                except:
                    print("❌ Usage: jump 120")
            elif cmd == "list":
                self.list_nearby()
            elif cmd == "list_read":
                self.list_read()
            elif cmd == "where":
                print("📍", self.info())
            elif cmd == "sections":
                self.sections()
            elif cmd == "sections_read":
                self.sections_read()
            elif cmd.startswith("jump_section "):
                try:
                    n = int(cmd.split(" ", 1)[1].strip())
                    self.jump_section(n)
                except:
                    print("❌ Usage: jump_section 2")
            elif cmd == "read_section":
                self.read_section(None)
            elif cmd.startswith("read_section "):
                try:
                    n = int(cmd.split(" ", 1)[1].strip())
                    self.read_section(n)
                except:
                    print("❌ Usage: read_section 2")
            elif cmd == "next_section":
                self.next_section()
            elif cmd == "prev_section":
                self.prev_section()
            elif cmd.startswith("search_sentence "):
                q = cmd.split(" ", 1)[1].strip()
                self.search_sentence(q)
            elif cmd.startswith("search "):
                q = cmd.split(" ", 1)[1].strip()
                self.search_jump(q)
            elif cmd.startswith("summarize_doc "):
                style = cmd.split(" ", 1)[1].strip().lower()
                if style not in ("small", "medium", "long"):
                    print("❌ summarize_doc small|medium|long")
                else:
                    self.summarize_document(style)
            elif cmd.startswith("summarize "):
                style = cmd.split(" ", 1)[1].strip().lower()
                if style not in ("small", "medium", "long"):
                    print("❌ summarize small|medium|long")
                else:
                    self.summarize(style)
            elif cmd.startswith("answer_doc "):
                try:
                    rest = cmd[len("answer_doc "):].strip()
                    style_part, q = rest.split(":", 1)
                    style = style_part.strip().lower()
                    q = q.strip()
                    if style not in ("small", "medium", "long") or not q:
                        raise ValueError
                    self.answer_doc(q, style)
                except:
                    print("❌ Usage: answer_doc small : ප්‍රශ්නය මෙතන")
            elif cmd.startswith("answer_chunk "):
                try:
                    rest = cmd[len("answer_chunk "):].strip()
                    style_part, q = rest.split(":", 1)
                    style = style_part.strip().lower()
                    q = q.strip()
                    if style not in ("small", "medium", "long") or not q:
                        raise ValueError
                    self.answer(q, style, scope="chunk")
                except:
                    print("❌ Usage: answer_chunk small : ප්‍රශ්නය මෙතන")
            elif cmd.startswith("answer "):
                try:
                    rest = cmd[len("answer "):].strip()
                    style_part, q = rest.split(":", 1)
                    style = style_part.strip().lower()
                    q = q.strip()
                    if style not in ("small", "medium", "long") or not q:
                        raise ValueError
                    self.answer(q, style, scope="section")
                except:
                    print("❌ Usage: answer small : ප්‍රශ්නය මෙතන")
            else:
                print("❌ Unknown command.")
