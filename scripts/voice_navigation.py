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
      - read
      - next / prev
      - jump <idx>
      - list
      - where
      - sections
      - jump_section <n> / jump section <n>
      - next_section / prev_section
      - read_section (current section) / read_section <n>
      - search <query>
      - search_sentence <query>
      - summarize <small|medium|long>
      - summarize_doc <small|medium|long>
      - answer <style> : <q>
      - answer_chunk <style> : <q>
      - answer_doc <style> : <q>

    Important:
      - terminal mode -> local Sinhala TTS can speak
      - api mode -> local TTS is disabled
    """

    FAKE_SECTIONS = {"", "NO_HEADING", "SECTION_START", "(TXT Start)", "(No Heading Section)"}

    def __init__(self, index_path: str, meta_path: str, api_mode: bool = False):
        # -------------------------
        # Load chunk index + metadata
        # -------------------------
        self.index = faiss.read_index(index_path)
        with open(meta_path, "rb") as f:
            self.meta = pickle.load(f)

        self.embedder = SentenceTransformer(
            "sentence-transformers/paraphrase-multilingual-mpnet-base-v2"
        )
        self.client = OpenAI()

        self.cur = 0
        self.api_mode = api_mode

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
        # TTS memory
        # -------------------------
        self.last_spoken_text = ""

        # -------------------------
        # Section mapping
        # -------------------------
        self.section_order, self.section_start_idx = self._build_section_index()

    # =========================================================
    # Basic helpers
    # =========================================================
    def clamp(self):
        if not self.meta:
            self.cur = 0
            return
        self.cur = max(0, min(self.cur, len(self.meta) - 1))

    def _speak(self, text: str):
        self.last_spoken_text = (text or "").strip()
        if not self.api_mode and self.last_spoken_text:
            speak_sinhala(self.last_spoken_text)

    def _normalize_section(self, sec: str | None) -> str:
        s = (sec or "").strip()
        if s in self.FAKE_SECTIONS:
            return "SECTION_START"
        return s

    def _is_real_section(self, sec: str | None) -> bool:
        s = (sec or "").strip()
        return s not in self.FAKE_SECTIONS and s != "SECTION_START"

    def _normalize_search_text(self, text: str | None) -> str:
        s = (text or "").strip().lower()
        s = s.replace("–", "-").replace("—", "-")
        s = s.replace("හැඳින්වීම", "හැදින්වීම")
        s = re.sub(r"\s+", " ", s)
        return s.strip()

    def _cur_section(self) -> str:
        self.clamp()
        sec = self.meta[self.cur].get("section")
        return self._normalize_section(sec)

    def _build_section_index(self):
        order = []
        start_idx = {}

        for i, r in enumerate(self.meta):
            sec = self._normalize_section(r.get("section"))
            if sec not in start_idx:
                start_idx[sec] = i
                order.append(sec)

        return order, start_idx

    def get_real_sections(self):
        items = []
        for internal_i, sec in enumerate(self.section_order):
            if not self._is_real_section(sec):
                continue
            items.append({
                "internal_i": internal_i,
                "title": sec,
                "start_chunk": self.section_start_idx[sec]
            })
        return items

    def has_real_sections(self) -> bool:
        return len(self.get_real_sections()) > 0

    def user_to_internal_section(self, user_n: int) -> int | None:
        real_sections = self.get_real_sections()
        if user_n < 1 or user_n > len(real_sections):
            return None
        return real_sections[user_n - 1]["internal_i"]

    def _section_bounds(self, section_title: str):
        section_title = self._normalize_section(section_title)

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
        self.clamp()
        r = self.meta[self.cur]
        sec = self._normalize_section(r.get("section"))
        sec_show = f" | {sec}" if self._is_real_section(sec) else ""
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

    def _build_section_text(self, sec: str) -> str:
        start, end = self._section_bounds(sec)
        if start is None:
            return ""

        full_text = []
        for i in range(start, end):
            t = (self.meta[i].get("chunk") or "").strip()
            if t:
                full_text.append(t)

        return "\n\n".join(full_text).strip()

    def _best_section_match(self, query: str) -> tuple[int | None, int]:
        q_low = self._normalize_search_text(query)
        tokens = [t for t in re.split(r"\s+", q_low) if t]

        best_i = None
        best_score = -1

        for i, r in enumerate(self.meta):
            sec = self._normalize_search_text(self._normalize_section(r.get("section")))

            if not self._is_real_section(sec):
                continue

            score = 0

            # strong exact/substring bonus
            if q_low == sec:
                score += 20
            if q_low and q_low in sec:
                score += 10
            if sec and sec in q_low:
                score += 8

            # token overlap
            score += sum(2 for t in tokens if t in sec)

            # number bonus
            q_num = re.search(r"\b(\d{1,3})\b", q_low)
            if q_num and q_num.group(1) in sec:
                score += 5

            if score > best_score:
                best_score = score
                best_i = i

        return best_i, best_score

    # =========================================================
    # Reading
    # =========================================================
    def read_current(self, tts: bool = True):
        self.clamp()
        r = self.meta[self.cur]
        text = (r.get("chunk") or "").strip()

        self.last_spoken_text = text

        print("\n📍", self.info())
        print(text[:900] + ("..." if len(text) > 900 else ""))

        if tts:
            self._speak(text)

    def next(self, tts: bool = True):
        self.cur += 1
        self.read_current(tts=tts)

    def prev(self, tts: bool = True):
        self.cur -= 1
        self.read_current(tts=tts)

    def jump(self, idx: int, tts: bool = True):
        self.cur = idx
        self.read_current(tts=tts)

    # =========================================================
    # Nearby listing
    # =========================================================
    def list_nearby(self, n: int = 12):
        start = max(0, self.cur - n // 2)
        end = min(len(self.meta), start + n)

        print("\n🧭 Nearby chunks:")
        for i in range(start, end):
            r = self.meta[i]
            snippet = (r.get("chunk") or "").replace("\n", " ").strip()
            snippet = snippet[:70] + ("..." if len(snippet) > 70 else "")
            mark = "👉" if i == self.cur else "  "

            sec = self._normalize_section(r.get("section"))
            show_sec = (
                self._is_real_section(sec)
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
            sec = self._normalize_section(r.get("section"))
            snippet = (r.get("chunk") or "").replace("\n", " ").strip()
            snippet = snippet[:90] + ("..." if len(snippet) > 90 else "")

            if self._is_real_section(sec) and not self._starts_with_section(snippet, sec):
                lines.append(f"{i} වැනි කොටස: {sec}. {snippet}")
            else:
                lines.append(f"{i} වැනි කොටස: {snippet}")

        text_to_read = "\n".join(lines).strip()
        print("\n🔊 Reading list...")
        self._speak(text_to_read)

    # =========================================================
    # Search
    # =========================================================
    def search_jump(self, query: str, fetch_k: int = 20):
        q = (query or "").strip()
        if not q:
            print("❌ Usage: search <query>")
            return

        q_low = self._normalize_search_text(q)

        # ---------------------------------
        # 1) Strong section-title match first
        # ---------------------------------
        best_i, best_score = self._best_section_match(q_low)
        if best_i is not None and best_score >= 6:
            self.cur = best_i
            print(
                f"\n🔎 (Section match) Jumped to: {self.meta[best_i]['section']} "
                f"(score={best_score})"
            )
            self.read_current(tts=False)
            return

        # ---------------------------------
        # 2) Exact text match in chunks
        # ---------------------------------
        for i, r in enumerate(self.meta):
            if not self._is_real_section(r.get("section")):
                continue

            chunk_text = self._normalize_search_text(r.get("chunk") or "")
            if q_low in chunk_text:
                self.cur = i
                print(f"\n🔎 (Exact text match) Jumped to chunk: {i}")
                self.read_current(tts=False)
                return

        # ---------------------------------
        # 3) Semantic search fallback
        # ---------------------------------
        vec = self.embedder.encode([q], convert_to_numpy=True).astype(np.float32)
        faiss.normalize_L2(vec)
        scores, idx = self.index.search(vec, fetch_k)

        best = None
        best_score_sem = -1.0

        for rank, idx_val in enumerate(idx[0]):
            i = int(idx_val)

            # ignore fake/no-heading chunk
            if not self._is_real_section(self.meta[i].get("section")):
                continue

            score = float(scores[0][rank])

            if score > best_score_sem:
                best_score_sem = score
                best = i

        if best is None:
            print("⚠️ No valid search result found.")
            return

        # weak-score guard
        if best_score_sem < 0.50:
            print(f"⚠️ Weak match (score={best_score_sem:.4f}). Try another keyword.")
            return

        self.cur = best
        print(
            f"\n🔎 (Semantic) Jumped to best match chunk: {best} "
            f"(score={best_score_sem:.4f})"
        )
        self.read_current(tts=False)

    def search_sentence(self, query: str, top_k: int = 5):
        if self.sent_index is None or self.sent_meta is None:
            print("❌ Sentence index not loaded.")
            return

        q = (query or "").strip()
        if not q:
            print("❌ Usage: search_sentence <query>")
            return

        vec = self.embedder.encode([q], convert_to_numpy=True).astype(np.float32)
        faiss.normalize_L2(vec)

        scores, idx = self.sent_index.search(vec, top_k)

        print("\n🔎 Best matching sentences:")
        for rank, sid in enumerate(idx[0]):
            r = self.sent_meta[int(sid)]
            sec = self._normalize_section(r.get("section"))
            txt = r.get("text") or ""

            print(
                f"{rank+1}. "
                f"(score={float(scores[0][rank]):.3f}) "
                f"{sec} :: {txt}"
            )

    # =========================================================
    # Sections
    # =========================================================
    def sections(self):
        real_sections = self.get_real_sections()

        if not real_sections:
            print("\n⚠️ No real sections found. OCR headings may not have been detected.")
            return

        print("\n📚 Sections found:")
        for user_i, item in enumerate(real_sections, start=1):
            print(
                f"  {user_i}. {item['title']}  "
                f"(internal {item['internal_i']}, start chunk {item['start_chunk']})"
            )

    def sections_read(self):
        real_sections = self.get_real_sections()

        if not real_sections:
            text_to_read = "කොටස් සොයාගත නොහැකි විය. OCR heading detection එක පරීක්ෂා කරන්න."
            print("\n🔊 Reading sections...")
            self._speak(text_to_read)
            return

        lines = ["අංශ ලැයිස්තුව මෙන්න."]
        for user_i, item in enumerate(real_sections, start=1):
            lines.append(
                f"{user_i} වන අංශය: {item['title']}. ආරම්භ කොටස {item['start_chunk']}."
            )
        text_to_read = "\n".join(lines).strip()
        print("\n🔊 Reading sections...")
        self._speak(text_to_read)

    def jump_section(self, section_number: int, user_mode: bool = False):
        """
        user_mode=False -> section_number is internal index
        user_mode=True  -> section_number is user-facing 1..N number
        """
        if user_mode:
            internal_idx = self.user_to_internal_section(section_number)
            if internal_idx is None:
                print("❌ Invalid user section number. Use: sections")
                return
        else:
            internal_idx = section_number
            if internal_idx < 0 or internal_idx >= len(self.section_order):
                print("❌ Invalid section number. Use: sections")
                return

        sec = self.section_order[internal_idx]
        self.cur = self.section_start_idx[sec]
        print(f"\n➡️ Jumped to section {section_number}: {sec}")
        self.read_current(tts=False)

    def next_section(self):
        cur_sec = self._cur_section()
        cur_internal = self.section_order.index(cur_sec)

        for i in range(cur_internal + 1, len(self.section_order)):
            sec = self.section_order[i]
            if self._is_real_section(sec):
                self.cur = self.section_start_idx[sec]
                print(f"\n➡️ Next section: {sec}")
                self.read_current(tts=False)
                return

        print("⚠️ Already at the last real section.")

    def prev_section(self):
        cur_sec = self._cur_section()
        cur_internal = self.section_order.index(cur_sec)

        for i in range(cur_internal - 1, -1, -1):
            sec = self.section_order[i]
            if self._is_real_section(sec):
                self.cur = self.section_start_idx[sec]
                print(f"\n⬅️ Previous section: {sec}")
                self.read_current(tts=False)
                return

        print("⚠️ Already at the first real section.")

    def _read_section_by_title(self, sec: str, tts: bool = True):
        start, end = self._section_bounds(sec)
        if start is None:
            print("⚠️ No section info found.")
            return

        print(f"\n🔊 Reading whole section: {sec}  (chunks {start}..{end-1})")
        text_to_read = self._build_section_text(sec)

        self.last_spoken_text = text_to_read
        print(text_to_read[:900] + ("..." if len(text_to_read) > 900 else ""))

        if tts:
            self._speak(text_to_read)

    def read_section(self, section_number: int | None = None, tts: bool = True, user_mode: bool = False):
        if section_number is None:
            sec = self._cur_section()
            self._read_section_by_title(sec, tts=tts)
            return

        if user_mode:
            internal_idx = self.user_to_internal_section(section_number)
            if internal_idx is None:
                print("❌ Usage: read_section 1  (check with: sections)")
                return
        else:
            internal_idx = section_number
            if internal_idx < 0 or internal_idx >= len(self.section_order):
                print("❌ Usage: read_section 2  (check with: sections)")
                return

        sec = self.section_order[internal_idx]
        self._read_section_by_title(sec, tts=tts)

    # =========================================================
    # Summaries
    # =========================================================
    def summarize(self, style: str, tts: bool = True):
        self.clamp()
        text = (self.meta[self.cur].get("chunk") or "").strip()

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

        out = (out or "").strip()
        print("\n🧾 SUMMARY:\n", out)
        self.last_spoken_text = out
        if tts:
            self._speak(out)

    def summarize_document(self, style: str, batch_chars: int = 4500, tts: bool = True):
        SYSTEM = """
You are a Sinhala assistant. Summarize the given Sinhala text.

Styles:
- small: 2–3 sentence concise summary.
- medium: one paragraph.
- long: multi-paragraph detailed summary.

Rules:
- Cover the whole document.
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
            partials.append((out or "").strip())

        print("🧾 Creating final overall summary...")
        combined = "\n\n".join(partials).strip()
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

        final = (final or "").strip()
        print("\n📄 OVERALL PDF SUMMARY:\n", final)
        self.last_spoken_text = final
        if tts:
            self._speak(final)

    # =========================================================
    # Answer helpers
    # =========================================================
    def _ask_openai_with_context(self, question: str, context: str, style: str) -> str:
        SYSTEM = """
You are a helpful Sinhala assistant.

CRITICAL RULES:
1. Use ONLY the information explicitly present in the context.
2. Do NOT use outside knowledge.
3. If context is insufficient, say clearly in Sinhala that it is not available in the given text.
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

            sec = self._normalize_section(r.get("section"))
            sec_line = f" | {sec}" if self._is_real_section(sec) else ""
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

    # =========================================================
    # Answer
    # =========================================================
    def answer(self, question: str, style: str, scope: str = "section", tts: bool = True):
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
        out = (out or "").strip()
        print(f"\n✅ ANSWER ({label}):\n", out)
        self.last_spoken_text = out
        if tts:
            self._speak(out)

    def answer_doc(self, question: str, style: str, tts: bool = True):
        q = (question or "").strip()

        # try section-targeting first
        best_i, best_score = self._best_section_match(q)
        if best_i is not None and best_score >= 2:
            sec = self.meta[best_i].get("section") or ""
            context = self._retrieve_section_context(sec)
            if context.strip():
                out = self._ask_openai_with_context(q, context, style)
                out = (out or "").strip()
                print(f"\n✅ ANSWER (TARGET SECTION: {sec}):\n", out)
                self.last_spoken_text = out
                if tts:
                    self._speak(out)
                return

        context = self._retrieve_doc_context(q, top_k=8)
        out = self._ask_openai_with_context(q, context, style)
        out = (out or "").strip()
        print("\n✅ ANSWER (WHOLE DOC):\n", out)
        self.last_spoken_text = out
        if tts:
            self._speak(out)

    # =========================================================
    # API-friendly command runner
    # =========================================================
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
                self.read_current(tts=False)

            elif cmd_low == "next":
                self.next(tts=False)

            elif cmd_low == "prev":
                self.prev(tts=False)

            elif cmd_low.startswith("jump "):
                try:
                    self.jump(int(cmd.split(" ", 1)[1].strip()), tts=False)
                except Exception:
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
                    self.jump_section(n, user_mode=False)
                except Exception:
                    print("❌ Usage: jump_section 2")

            elif cmd_low.startswith("jump section "):
                try:
                    n = int(cmd.split(" ", 2)[2].strip())
                    self.jump_section(n, user_mode=False)
                except Exception:
                    print("❌ Usage: jump section 2")

            elif cmd_low == "read_section":
                self.read_section(None, tts=False)

            elif cmd_low.startswith("read_section "):
                try:
                    n = int(cmd.split(" ", 1)[1].strip())
                    self.read_section(n, tts=False, user_mode=False)
                except Exception:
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
                    self.summarize_document(style, tts=False)

            elif cmd_low.startswith("summarize "):
                style = cmd.split(" ", 1)[1].strip().lower()
                if style not in ("small", "medium", "long"):
                    print("❌ summarize small|medium|long")
                else:
                    self.summarize(style, tts=False)

            elif cmd_low.startswith("answer_doc "):
                try:
                    rest = cmd[len("answer_doc "):].strip()
                    style_part, q = rest.split(":", 1)
                    style = style_part.strip().lower()
                    q = q.strip()
                    if style not in ("small", "medium", "long") or not q:
                        raise ValueError
                    self.answer_doc(q, style, tts=False)
                except Exception:
                    print("❌ Usage: answer_doc small : ප්‍රශ්නය මෙතන")

            elif cmd_low.startswith("answer_chunk "):
                try:
                    rest = cmd[len("answer_chunk "):].strip()
                    style_part, q = rest.split(":", 1)
                    style = style_part.strip().lower()
                    q = q.strip()
                    if style not in ("small", "medium", "long") or not q:
                        raise ValueError
                    self.answer(q, style, scope="chunk", tts=False)
                except Exception:
                    print("❌ Usage: answer_chunk small : ප්‍රශ්නය මෙතන")

            elif cmd_low.startswith("answer "):
                try:
                    rest = cmd[len("answer "):].strip()
                    style_part, q = rest.split(":", 1)
                    style = style_part.strip().lower()
                    q = q.strip()
                    if style not in ("small", "medium", "long") or not q:
                        raise ValueError
                    self.answer(q, style, scope="section", tts=False)
                except Exception:
                    print("❌ Usage: answer small : ප්‍රශ්නය මෙතන")

            else:
                print("❌ Unknown command.")

        return buf.getvalue().strip()

    # =========================================================
    # Terminal mode loop
    # =========================================================
    def run(self):
        print("\n===== Voice Navigation (Text Commands) =====")
        print("Commands:")
        print("  read")
        print("  next | prev")
        print("  jump <idx>")
        print("  list | list_read")
        print("  where")
        print("  sections | sections_read | jump_section <n> | jump section <n>")
        print("  read_section")
        print("  read_section <n>")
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
                self.read_current(tts=True)
            elif cmd == "next":
                self.next(tts=True)
            elif cmd == "prev":
                self.prev(tts=True)
            elif cmd.startswith("jump section "):
                try:
                    n = int(cmd.split("jump section ", 1)[1].strip())
                    self.jump_section(n, user_mode=False)
                except Exception:
                    print("❌ Usage: jump section 2")
            elif cmd.startswith("jump "):
                try:
                    self.jump(int(cmd.split(" ", 1)[1].strip()), tts=True)
                except Exception:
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
                    self.jump_section(n, user_mode=False)
                except Exception:
                    print("❌ Usage: jump_section 2")
            elif cmd == "read_section":
                self.read_section(None, tts=True)
            elif cmd.startswith("read_section "):
                try:
                    n = int(cmd.split(" ", 1)[1].strip())
                    self.read_section(n, tts=True, user_mode=False)
                except Exception:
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
                    self.summarize_document(style, tts=True)
            elif cmd.startswith("summarize "):
                style = cmd.split(" ", 1)[1].strip().lower()
                if style not in ("small", "medium", "long"):
                    print("❌ summarize small|medium|long")
                else:
                    self.summarize(style, tts=True)
            elif cmd.startswith("answer_doc "):
                try:
                    rest = cmd[len("answer_doc "):].strip()
                    style_part, q = rest.split(":", 1)
                    style = style_part.strip().lower()
                    q = q.strip()
                    if style not in ("small", "medium", "long") or not q:
                        raise ValueError
                    self.answer_doc(q, style, tts=True)
                except Exception:
                    print("❌ Usage: answer_doc small : ප්‍රශ්නය මෙතන")
            elif cmd.startswith("answer_chunk "):
                try:
                    rest = cmd[len("answer_chunk "):].strip()
                    style_part, q = rest.split(":", 1)
                    style = style_part.strip().lower()
                    q = q.strip()
                    if style not in ("small", "medium", "long") or not q:
                        raise ValueError
                    self.answer(q, style, scope="chunk", tts=True)
                except Exception:
                    print("❌ Usage: answer_chunk small : ප්‍රශ්නය මෙතන")
            elif cmd.startswith("answer "):
                try:
                    rest = cmd[len("answer "):].strip()
                    style_part, q = rest.split(":", 1)
                    style = style_part.strip().lower()
                    q = q.strip()
                    if style not in ("small", "medium", "long") or not q:
                        raise ValueError
                    self.answer(q, style, scope="section", tts=True)
                except Exception:
                    print("❌ Usage: answer small : ප්‍රශ්නය මෙතන")
            else:
                print("❌ Unknown command.")