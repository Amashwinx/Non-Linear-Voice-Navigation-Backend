# =========================
# ✅ UPDATED BACKEND (Step B v2.7)
# + manual typed text -> intent prediction (/manual_intent + /manual_intent_tts)
# + keeps old /command (expert CLI)
# + OCR upload integration:
#     - /upload_ocr
#     - /current_doc
# + section preview support
# + hybrid intent handling:
#     - ML-based intent prediction
#     - rule-based fallback for critical Sinhala commands
# + summarize fallback
# + better real-section detection
# + OCR section fallback text
# + safer section numbering for users
# + NEW:
#     - SEARCH query cleaning
#     - Sinhala ASR search normalization
#     - heading search shortcuts
# =========================
from __future__ import annotations

import os
import sys
import re
import uuid
import joblib
import tempfile
from pathlib import Path

from flask import Flask, request, jsonify, send_file
from flask_cors import CORS
from dotenv import load_dotenv
from openai import OpenAI
from werkzeug.utils import secure_filename

# -------------------------------------------------------
# Ensure we can import your scripts/ modules
# -------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = PROJECT_ROOT / "scripts"
sys.path.insert(0, str(SCRIPTS_DIR))

# -------------------------------------------------------
# Load env
# -------------------------------------------------------
load_dotenv()

from pdf_loader import build_temp_index_from_pdf  # noqa: E402
from txt_loader import build_temp_index_from_txt  # noqa: E402
from sentence_indexer import build_sentence_index_from_txt  # noqa: E402
from voice_navigation import VoiceNavigator  # noqa: E402

app = Flask(__name__)
CORS(app)

client = OpenAI()

# -------------------------------------------------------
# Folders
# -------------------------------------------------------
AUDIO_DIR = PROJECT_ROOT / "vector_store" / "audio"
AUDIO_DIR.mkdir(parents=True, exist_ok=True)

DOCS_DIR = PROJECT_ROOT / "data" / "docs"
DOCS_DIR.mkdir(parents=True, exist_ok=True)

# -------------------------------------------------------
# ML Intent Model
# -------------------------------------------------------
MODEL_PATH = PROJECT_ROOT / "models" / "intent_svm_v4.pkl"
VEC_PATH = PROJECT_ROOT / "models" / "tfidf_vectorizer_v4.pkl"

clf = None
vec = None


def _load_intent_model():
    global clf, vec
    if clf is None or vec is None:
        if not MODEL_PATH.exists():
            raise FileNotFoundError(f"Missing model: {MODEL_PATH}")
        if not VEC_PATH.exists():
            raise FileNotFoundError(f"Missing vectorizer: {VEC_PATH}")
        clf = joblib.load(MODEL_PATH)
        vec = joblib.load(VEC_PATH)


NAV: VoiceNavigator | None = None
CURRENT_DOC_PATH: str | None = None

CONF_THRESH = 0.55
MIN_TEXT_LEN = 4

QUESTION_HINTS = ["?", "ද?", "මොක", "ඇයි", "කෙසේ", "කොහෙද", "කවුද", "කියන්නද", "ද කියලා"]
SUMMARY_HINTS = ["සාරාංශ", "සාරංශ", "summary"]
STOP_HINTS = ["නවතන්න", "නවත්වන්න", "අතහරින්න", "stop", "pause"]
STOPWORDS_ONLY = {"කරන්න", "යන්න", "අන්න"}


# -------------------------------------------------------
# Helpers
# -------------------------------------------------------
def _safe_clear_temp_index():
    temp_dir = PROJECT_ROOT / "vector_store" / "temp_pdf"
    if temp_dir.exists():
        for p in sorted(temp_dir.rglob("*"), reverse=True):
            try:
                if p.is_file():
                    p.unlink()
                else:
                    p.rmdir()
            except Exception:
                pass
        try:
            temp_dir.rmdir()
        except Exception:
            pass


def _safe_clear_temp_txt_index():
    temp_dir = PROJECT_ROOT / "vector_store" / "temp_txt"
    if temp_dir.exists():
        for p in sorted(temp_dir.rglob("*"), reverse=True):
            try:
                if p.is_file():
                    p.unlink()
                else:
                    p.rmdir()
            except Exception:
                pass
        try:
            temp_dir.rmdir()
        except Exception:
            pass


def _cleanup_audio_dir(max_files: int = 50):
    files = sorted(AUDIO_DIR.glob("*.mp3"), key=lambda p: p.stat().st_mtime, reverse=True)
    for p in files[max_files:]:
        try:
            p.unlink()
        except Exception:
            pass


def _speech_to_bytes(resp) -> bytes:
    if resp is None:
        return b""
    if isinstance(resp, (bytes, bytearray)):
        return bytes(resp)
    if hasattr(resp, "read"):
        return resp.read()
    return bytes(resp)


def _normalize_asr_text(text: str) -> str:
    t = (text or "").strip()
    t = re.sub(r"\s+", " ", t)
    t = t.replace("।", ".").replace("..", ".")

    fixes = {
        # navigation
        "පේරට්ටයමු": "පෙරට යමු",
        "පේරට්ට යමු": "පෙරට යමු",
        "පේරට යමු": "පෙරට යමු",
        "ඉන්ඩිරියෙට යාමු": "ඊළඟට යමු",
        "ඉන්ඩිරියට යමු": "ඊළඟට යමු",
        "ඏන්ඩීරියට යාමු": "ඊළඟට යමු",

        # search noise
        "පොයන්න": "හොයන්න",
        "සොයන්ඩ": "සොයන්න",
        "සර්ච්": "search",
        "සර්වි": "search",
    }
    for bad, good in fixes.items():
        if bad in t:
            t = t.replace(bad, good)

    summary_variants = {
        "සාවාන්ෂය": "සාරාංශය",
        "සාවාන්ශය": "සාරාංශය",
        "සරාන්ෂය": "සාරාංශය",
        "සරාන්ශය": "සාරාංශය",
        "සාවන්ෂය": "සාරාංශය",
        "සරංච": "සාරාංශය",
        "සරංශ": "සාරාංශය",
        "සාරංච": "සාරාංශය",
        "සාවාන්ෂ": "සාරාංශය",
    }
    for bad, good in summary_variants.items():
        if bad in t:
            t = t.replace(bad, good)

    return t


def _clean_search_query(text: str) -> str:
    q = (text or "").strip()

    remove_words = [
        "සොයන්න", "හොයන්න", "පොයන්න",
        "සොයනවා", "හොයනවා",
        "search",
        "කරන්න", "දෙන්න",
        "මට", "මේක", "එක", "මෙක"
    ]

    for w in remove_words:
        q = q.replace(w, " ")

    q = re.sub(r"\s+", " ", q).strip()
    return q


def _looks_like_paragraph(t: str) -> bool:
    if len(t) > 80:
        return True
    bad = ["ට්‍රාන්ස්ක්‍රයිබ්", "spaces", "නොඇසුණු", "සාමාන්‍ය විධාන"]
    return sum(x in t for x in bad) >= 2


def _run_nav_command(cmd: str) -> str:
    global NAV
    if NAV is None:
        return "❌ Document not loaded yet. Call /load_txt, /upload_ocr or /load_pdf first."
    try:
        return NAV.process_command(cmd)
    except Exception as e:
        return f"❌ Command error: {e}"


def _collect_sections():
    global NAV
    sections = []
    if NAV is None:
        return sections

    try:
        for i, sec in enumerate(NAV.section_order):
            label = sec if sec not in ("SECTION_START", "(TXT Start)") else "(TXT Start)"
            sections.append({
                "i": i,
                "title": label,
                "start_chunk": NAV.section_start_idx.get(sec, 0)
            })
    except Exception:
        pass

    return sections


def _collect_real_sections():
    sections = _collect_sections()
    cleaned = []
    for sec in sections:
        title = (sec.get("title") or "").strip()
        if title in ("(TXT Start)", "SECTION_START", "(No Heading Section)", ""):
            continue
        cleaned.append(sec)
    return cleaned


def _has_real_sections() -> bool:
    return len(_collect_real_sections()) > 0


def _build_sections_preview_text(limit: int = 8) -> str:
    real_sections = _collect_real_sections()
    if not real_sections:
        return "No real sections detected from OCR text."

    spoken = []
    total = len(real_sections)

    for user_i, sec in enumerate(real_sections[:limit], start=1):
        spoken.append(f"කොටස {user_i}: {sec['title']}")

    if total > limit:
        spoken.append(f"තවත් කොටස් {total - limit} ක් ඇත.")

    return "\n".join(spoken)


def _build_sections_full_text() -> str:
    real_sections = _collect_real_sections()
    if not real_sections:
        return "No real sections detected from OCR text."

    spoken = []
    for user_i, sec in enumerate(real_sections, start=1):
        spoken.append(f"කොටස {user_i}: {sec['title']}")

    return "\n".join(spoken)


def _get_internal_section_index_from_user_number(user_n: int) -> int | None:
    real_sections = _collect_real_sections()
    if user_n < 1 or user_n > len(real_sections):
        return None
    return real_sections[user_n - 1]["i"]


def _get_speak_text_for_cmd(cmd: str, output: str) -> str:
    global NAV
    if NAV is None:
        return output

    c = (cmd or "").strip().lower()

    if c == "sections":
        return _build_sections_full_text()

    if c == "read":
        NAV.clamp()
        return (NAV.meta[NAV.cur].get("chunk") or "").strip()

    if c.startswith("read_section"):
        try:
            parts = c.split()

            if len(parts) == 1:
                sec_title = NAV._cur_section()
            else:
                internal_idx = int(parts[1])
                if internal_idx < 0 or internal_idx >= len(NAV.section_order):
                    return output
                sec_title = NAV.section_order[internal_idx]

            start, end = NAV._section_bounds(sec_title)
            if start is None:
                return output

            full = []
            for i in range(start, end):
                tt = (NAV.meta[i].get("chunk") or "").strip()
                if tt:
                    full.append(tt)

            return "\n\n".join(full).strip()
        except Exception:
            return output

    if c.startswith("jump_section"):
        NAV.clamp()
        return (NAV.meta[NAV.cur].get("chunk") or "").strip()

    if c in ("next", "prev", "next_section", "prev_section", "search", "where"):
        NAV.clamp()
        return (NAV.meta[NAV.cur].get("chunk") or "").strip()

    return output


def _apply_search_safety_guard(intent_str: str, transcript: str) -> str:
    if intent_str != "SEARCH":
        return intent_str

    t = (transcript or "").strip()
    if len(t) < MIN_TEXT_LEN or t in STOPWORDS_ONLY:
        return "UNKNOWN"
    if any(h in t for h in SUMMARY_HINTS):
        return "UNKNOWN"
    if any(h in t for h in STOP_HINTS):
        return "UNKNOWN"
    return intent_str


def _predict_intent_with_confidence(text: str) -> tuple[str, float]:
    _load_intent_model()
    X = vec.transform([text])

    if hasattr(clf, "predict_proba"):
        proba = clf.predict_proba(X)[0]
        best_i = int(proba.argmax())
        intent = str(clf.classes_[best_i]).strip()
        conf = float(proba[best_i])
        return intent, conf

    intent = str(clf.predict(X)[0]).strip()
    return intent, 1.0


def _load_txt_into_nav(txt_path: Path, max_chars: int = 800):
    global NAV, CURRENT_DOC_PATH

    if not txt_path.exists():
        return {
            "ok": False,
            "error": f"TXT not found: {txt_path}"
        }, 404

    _safe_clear_temp_txt_index()

    out_dir = PROJECT_ROOT / "vector_store" / "temp_txt"
    out_dir.mkdir(parents=True, exist_ok=True)

    info = build_temp_index_from_txt(
        txt_path=str(txt_path),
        out_dir=str(out_dir),
        max_chars=max_chars,
    )

    sent_info = build_sentence_index_from_txt(
        txt_path=str(txt_path),
        out_dir=str(out_dir),
    )

    NAV = VoiceNavigator(
        index_path=str(out_dir / "faiss_index.bin"),
        meta_path=str(out_dir / "metadata.pkl"),
        api_mode=True,
    )

    CURRENT_DOC_PATH = str(txt_path.relative_to(PROJECT_ROOT))

    sections_all = _collect_sections()
    sections_real = _collect_real_sections()
    sections_preview_text = _build_sections_preview_text(limit=8)

    return {
        "ok": True,
        "info": info,
        "sent_info": sent_info,
        "sections": sections_all,
        "real_sections": sections_real,
        "has_real_sections": len(sections_real) > 0,
        "sections_preview_text": sections_preview_text,
        "loaded_path": CURRENT_DOC_PATH,
        "filename": txt_path.name,
        "message": (
            "OCR TXT loaded with detected sections."
            if sections_real else
            "OCR TXT loaded, but no real headings were detected. Check txt_loader heading regex / OCR format."
        ),
    }, 200


SIN_NUM = {
    "එක": 1, "පළවෙනි": 1, "පළමුවැනි": 1,
    "දෙක": 2, "දෙවැනි": 2,
    "තුන": 3, "තුන්වැනි": 3,
    "හතර": 4, "හතරවැනි": 4,
    "පහ": 5, "පස්වැනි": 5,
    "හය": 6, "හයවැනි": 6,
    "හත": 7, "හත්වැනි": 7,
    "අට": 8, "අටවැනි": 8,
    "නවය": 9, "නවවැනි": 9,
    "දහය": 10, "දහවැනි": 10,
    "එකොළොස්": 11, "එකොළොස්වැනි": 11,
    "දොළොස්": 12, "දොළොස්වැනි": 12,
    "දහතුන්": 13, "දහතුන්වැනි": 13,
    "දහහතර": 14, "දහහතරවැනි": 14,
    "පහලොස්": 15, "පහලොස්වැනි": 15,
}


def extract_section_number(text: str) -> int | None:
    t = (text or "").strip().lower()

    m = re.search(r"\b(\d{1,3})\b", t)
    if m:
        n = int(m.group(1))
        if 1 <= n <= 500:
            return n

    for k, v in SIN_NUM.items():
        if k in t:
            return v

    return None


DISABLED_INTENTS = {"GO_TO_TOPIC", "GO_BACK_HISTORY", "GO_BACK_TO_ANSWER", "STOP"}

INTENT_TO_ENGINE_CMD = {
    "NEXT": "next_section",
    "PREV": "prev_section",
    "READ": "read",
    "REPEAT": "read",
    "SECTIONS": "sections",

    "SUMMARIZE_SHORT": "summarize small",
    "SUMMARIZE_MEDIUM": "summarize medium",
    "SUMMARIZE_LONG": "summarize long",

    "SUMMARIZE_DOC_SHORT": "summarize_doc small",
    "SUMMARIZE_DOC_MEDIUM": "summarize_doc medium",
    "SUMMARIZE_DOC_LONG": "summarize_doc long",

    "ANSWER_SHORT": "answer small : {q}",
    "ANSWER_MEDIUM": "answer medium : {q}",
    "ANSWER_LONG": "answer long : {q}",

    "ANSWER_CHUNK_SHORT": "answer_chunk small : {q}",
    "ANSWER_CHUNK_MEDIUM": "answer_chunk medium : {q}",
    "ANSWER_CHUNK_LONG": "answer_chunk long : {q}",

    "ANSWER_DOC_SHORT": "answer_doc small : {q}",
    "ANSWER_DOC_MEDIUM": "answer_doc medium : {q}",
    "ANSWER_DOC_LONG": "answer_doc long : {q}",
}


def _build_engine_cmd(intent_str: str, transcript: str) -> str | None:
    if intent_str in DISABLED_INTENTS:
        return None

    t = (transcript or "").strip()
    if not t:
        return None

    t_lower = t.lower()

    if "කොටස්" in t or "sections" in t_lower:
        return "sections"

    if intent_str == "WHERE":
        return "where"

    if intent_str == "JUMP_SECTION":
        n = extract_section_number(t)
        if n is None:
            return None
        internal_idx = _get_internal_section_index_from_user_number(n)
        if internal_idx is None:
            return None
        return f"jump_section {internal_idx}"

    if intent_str == "READ_SECTION":
        n = extract_section_number(t)
        if n is None:
            return "read_section"
        internal_idx = _get_internal_section_index_from_user_number(n)
        if internal_idx is None:
            return None
        return f"read_section {internal_idx}"

    if intent_str == "SEARCH":
        q = _clean_search_query(t)
        if len(q) < 2:
            return None
        return f"search {q}"

    if intent_str.startswith("ANSWER"):
        tmpl = INTENT_TO_ENGINE_CMD.get(intent_str)
        if not tmpl:
            return None
        return tmpl.format(q=t)

    return INTENT_TO_ENGINE_CMD.get(intent_str)


def _unknown_response(text: str, extra: str | None = None):
    msg = "❌ මට ඒ විධානය තේරුණේ නැහැ. 'ඊළඟ', 'පෙර', 'කියවන්න', 'සාරාංශය', 'හොයන්න', 'කොහෙද', 'කොටස් කියන්න', 'නවතන්න' කියන්න."
    if extra:
        msg = f"{msg}\n{extra}"
    return jsonify({
        "ok": False,
        "text": text,
        "intent": "UNKNOWN",
        "cmd": "",
        "output": msg,
        "pos": NAV.info() if NAV else ""
    }), 200


def _handle_rule_based_shortcuts(text: str):
    global NAV

    t = text.strip()
    t_lower = t.lower()

    if "කොටස්" in t or "sections" in t_lower or "කොටස් කියන්න" in t or "කොටස් ලැයිස්තුව" in t:
        final_cmd = "sections"
        output = _run_nav_command(final_cmd)
        pos = NAV.info() if NAV else ""
        return {
            "ok": True,
            "text": text,
            "intent": "SECTIONS_RULE",
            "confidence": 1.0,
            "cmd": final_cmd,
            "output": output,
            "pos": pos
        }

    if "කොහෙද" in t or "where" in t_lower:
        final_cmd = "where"
        output = _run_nav_command(final_cmd)
        pos = NAV.info() if NAV else ""
        return {
            "ok": True,
            "text": text,
            "intent": "WHERE_RULE",
            "confidence": 1.0,
            "cmd": final_cmd,
            "output": output,
            "pos": pos
        }

    if any(x in t_lower for x in ["stop", "pause"]) or any(x in t for x in ["නවතන්න", "නවත්වන්න", "අතහරින්න"]):
        pos = NAV.info() if NAV else ""
        return {
            "ok": True,
            "text": text,
            "intent": "STOP",
            "confidence": 1.0,
            "cmd": "",
            "output": "🛑 Stopped.",
            "pos": pos
        }

    if "සාරාංශ" in t or "සාරංශ" in t or "summary" in t_lower:
        if "පොඩි" in t or "කෙටි" in t or "short" in t_lower:
            final_cmd = "summarize small"
            intent_name = "SUMMARIZE_SHORT_RULE"
        elif "මැදි" in t or "මධ්‍යම" in t or "medium" in t_lower:
            final_cmd = "summarize medium"
            intent_name = "SUMMARIZE_MEDIUM_RULE"
        elif "දිග" in t or "long" in t_lower:
            final_cmd = "summarize long"
            intent_name = "SUMMARIZE_LONG_RULE"
        elif "මුළු" in t or "සම්පූර්ණ" in t or "ඔක්කොම" in t or "document" in t_lower or "doc" in t_lower:
            final_cmd = "summarize_doc medium"
            intent_name = "SUMMARIZE_DOC_RULE"
        else:
            final_cmd = "summarize medium"
            intent_name = "SUMMARIZE_MEDIUM_RULE"

        output = _run_nav_command(final_cmd)
        pos = NAV.info() if NAV else ""
        return {
            "ok": True,
            "text": text,
            "intent": intent_name,
            "confidence": 1.0,
            "cmd": final_cmd,
            "output": output,
            "pos": pos
        }

    if "ඊළඟ" in t or "next" in t_lower:
        final_cmd = "next_section"
        output = _run_nav_command(final_cmd)
        pos = NAV.info() if NAV else ""
        return {
            "ok": True,
            "text": text,
            "intent": "NEXT_RULE",
            "confidence": 1.0,
            "cmd": final_cmd,
            "output": output,
            "pos": pos
        }

    if "පෙර" in t or "previous" in t_lower or "prev" in t_lower:
        final_cmd = "prev_section"
        output = _run_nav_command(final_cmd)
        pos = NAV.info() if NAV else ""
        return {
            "ok": True,
            "text": text,
            "intent": "PREV_RULE",
            "confidence": 1.0,
            "cmd": final_cmd,
            "output": output,
            "pos": pos
        }

    if "කියවන්න" in t or "read" in t_lower or "මේක කියවන්න" in t:
        n = extract_section_number(t)
        if n is not None and ("කොටස" in t or "section" in t_lower):
            internal_idx = _get_internal_section_index_from_user_number(n)
            if internal_idx is None:
                return {
                    "ok": False,
                    "text": text,
                    "intent": "READ_SECTION_RULE",
                    "confidence": 1.0,
                    "cmd": "",
                    "output": "❌ එම කොටස් අංකය නොමැත.",
                    "pos": NAV.info() if NAV else ""
                }
            final_cmd = f"read_section {internal_idx}"
            intent_name = "READ_SECTION_RULE"
        else:
            final_cmd = "read"
            intent_name = "READ_RULE"

        output = _run_nav_command(final_cmd)
        pos = NAV.info() if NAV else ""
        return {
            "ok": True,
            "text": text,
            "intent": intent_name,
            "confidence": 1.0,
            "cmd": final_cmd,
            "output": output,
            "pos": pos
        }

    if (("කොටස" in t or "section" in t_lower) and any(x in t for x in ["යන්න", "ගෙනියන්න", "ගෙන යන්න"])) or "jump" in t_lower:
        n = extract_section_number(t)
        if n is not None:
            internal_idx = _get_internal_section_index_from_user_number(n)
            if internal_idx is None:
                return {
                    "ok": False,
                    "text": text,
                    "intent": "JUMP_SECTION_RULE",
                    "confidence": 1.0,
                    "cmd": "",
                    "output": "❌ එම කොටස් අංකය නොමැත.",
                    "pos": NAV.info() if NAV else ""
                }
            final_cmd = f"jump_section {internal_idx}"
            output = _run_nav_command(final_cmd)
            pos = NAV.info() if NAV else ""
            return {
                "ok": True,
                "text": text,
                "intent": "JUMP_SECTION_RULE",
                "confidence": 1.0,
                "cmd": final_cmd,
                "output": output,
                "pos": pos
            }

    # search heading shortcuts
    if "හැදින්වීම" in t or "හැඳින්වීම" in t:
        final_cmd = "search හැදින්වීම"
        output = _run_nav_command(final_cmd)
        pos = NAV.info() if NAV else ""
        return {
            "ok": True,
            "text": text,
            "intent": "SEARCH_RULE",
            "confidence": 1.0,
            "cmd": final_cmd,
            "output": output,
            "pos": pos
        }

    if "නිගමනය" in t:
        final_cmd = "search නිගමනය"
        output = _run_nav_command(final_cmd)
        pos = NAV.info() if NAV else ""
        return {
            "ok": True,
            "text": text,
            "intent": "SEARCH_RULE",
            "confidence": 1.0,
            "cmd": final_cmd,
            "output": output,
            "pos": pos
        }

    if "අරමුණ" in t:
        final_cmd = "search අරමුණ"
        output = _run_nav_command(final_cmd)
        pos = NAV.info() if NAV else ""
        return {
            "ok": True,
            "text": text,
            "intent": "SEARCH_RULE",
            "confidence": 1.0,
            "cmd": final_cmd,
            "output": output,
            "pos": pos
        }

    return None


def _handle_text_intent_flow(text_raw: str) -> tuple[dict, int]:
    text = _normalize_asr_text((text_raw or "").strip())
    if not text:
        return {"ok": False, "error": "Missing text"}, 400

    if _looks_like_paragraph(text):
        j, _ = _unknown_response(text, extra="(instruction-like transcript blocked)")
        return j.get_json(), 200

    if len(text.strip()) < MIN_TEXT_LEN:
        j, _ = _unknown_response(text, extra="(too short / unclear)")
        return j.get_json(), 200

    rule_payload = _handle_rule_based_shortcuts(text)
    if rule_payload is not None:
        return rule_payload, 200

    intent_str, conf = _predict_intent_with_confidence(text)

    if conf < CONF_THRESH:
        j, _ = _unknown_response(text, extra=f"(low confidence: {conf:.2f})")
        return j.get_json(), 200

    intent_str = _apply_search_safety_guard(intent_str, text)

    if intent_str.startswith("ANSWER") and not any(h in text for h in QUESTION_HINTS):
        j, _ = _unknown_response(text, extra="(answer needs a question)")
        return j.get_json(), 200

    if intent_str == "STOP":
        return {
            "ok": True,
            "text": text,
            "intent": "STOP",
            "confidence": conf,
            "cmd": "",
            "output": "🛑 Stopped.",
            "pos": NAV.info() if NAV else ""
        }, 200

    final_cmd = _build_engine_cmd(intent_str, text)
    if not final_cmd:
        j, _ = _unknown_response(text, extra="(section may not exist or headings not detected)")
        return j.get_json(), 200

    print("TEXT:", text)
    print("INTENT:", intent_str)
    print("FINAL CMD:", final_cmd)

    output = _run_nav_command(final_cmd)
    pos = NAV.info() if NAV else ""
    return {
        "ok": True,
        "text": text,
        "intent": intent_str,
        "confidence": conf,
        "cmd": final_cmd,
        "output": output,
        "pos": pos
    }, 200


@app.post("/load_pdf")
def load_pdf():
    global NAV, CURRENT_DOC_PATH

    if "file" not in request.files:
        return jsonify({"ok": False, "error": "No file field. Use form-data key 'file'."}), 400

    pdf_file = request.files["file"]
    if not pdf_file.filename.lower().endswith(".pdf"):
        return jsonify({"ok": False, "error": "Only .pdf allowed"}), 400

    max_chars = request.form.get("max_chars", "250")
    try:
        max_chars = int(max_chars)
    except Exception:
        max_chars = 250

    uploads_dir = PROJECT_ROOT / "vector_store" / "uploads"
    uploads_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = uploads_dir / secure_filename(pdf_file.filename)
    pdf_file.save(str(pdf_path))

    _safe_clear_temp_index()

    out_dir = PROJECT_ROOT / "vector_store" / "temp_pdf"
    info = build_temp_index_from_pdf(
        pdf_path=str(pdf_path),
        out_dir=str(out_dir),
        max_chars=max_chars,
    )

    NAV = VoiceNavigator(
        index_path=str(out_dir / "faiss_index.bin"),
        meta_path=str(out_dir / "metadata.pkl"),
    )

    CURRENT_DOC_PATH = str(pdf_path.relative_to(PROJECT_ROOT))

    sections = []
    for i, sec in enumerate(NAV.section_order):
        label = sec if sec not in ("SECTION_START", "(TXT Start)") else "(No Heading Section)"
        sections.append({"i": i, "title": label, "start_chunk": NAV.section_start_idx.get(sec, 0)})

    return jsonify({
        "ok": True,
        "info": info,
        "sections": sections,
        "sections_preview_text": _build_sections_preview_text(limit=8),
        "loaded_path": CURRENT_DOC_PATH,
        "filename": pdf_path.name,
    })


@app.post("/load_txt")
def load_txt():
    data = request.get_json(silent=True) or {}
    rel_path = (data.get("path") or "data/docs/doc.txt").strip()

    max_chars = data.get("max_chars", 800)
    try:
        max_chars = int(max_chars)
    except Exception:
        max_chars = 800

    txt_path = PROJECT_ROOT / rel_path
    payload, status = _load_txt_into_nav(txt_path=txt_path, max_chars=max_chars)
    return jsonify(payload), status


@app.post("/upload_ocr")
def upload_ocr():
    if "file" not in request.files:
        return jsonify({"ok": False, "error": "No file field. Use form-data key 'file'."}), 400

    txt_file = request.files["file"]
    if not txt_file.filename:
        return jsonify({"ok": False, "error": "Empty filename"}), 400

    filename = secure_filename(txt_file.filename)
    if not filename.lower().endswith(".txt"):
        return jsonify({"ok": False, "error": "Only .txt files are allowed"}), 400

    max_chars = request.form.get("max_chars", "800")
    try:
        max_chars = int(max_chars)
    except Exception:
        max_chars = 800

    save_path = DOCS_DIR / filename
    txt_file.save(str(save_path))

    payload, status = _load_txt_into_nav(txt_path=save_path, max_chars=max_chars)
    if status == 200:
        payload["message"] = (
            "OCR TXT uploaded and loaded successfully"
            if payload.get("has_real_sections")
            else "OCR TXT uploaded, but no real sections were detected"
        )
    return jsonify(payload), status


@app.post("/transcribe")
def transcribe():
    if "file" not in request.files:
        return jsonify({"ok": False, "error": "No audio file. Use form-data key 'file'."}), 400

    audio_file = request.files["file"]
    suffix = Path(audio_file.filename).suffix or ".webm"

    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        audio_path = tmp.name
        audio_file.save(audio_path)

    try:
        with open(audio_path, "rb") as f:
            tr = client.audio.transcriptions.create(
                model="gpt-4o-mini-transcribe",
                file=f,
                prompt="සිංහල හඬ විධාන පමණක්."
            )
        text = _normalize_asr_text((tr.text or "").strip())
        return jsonify({"ok": True, "text": text})
    except Exception as e:
        return jsonify({"ok": False, "error": str(e)}), 500
    finally:
        try:
            os.remove(audio_path)
        except Exception:
            pass


@app.post("/predict_intent")
def predict_intent():
    data = request.get_json(silent=True) or {}
    text = (data.get("text") or "").strip()
    if not text:
        return jsonify({"ok": False, "error": "Missing text"}), 400
    try:
        intent, conf = _predict_intent_with_confidence(_normalize_asr_text(text))
        return jsonify({"ok": True, "intent": intent, "confidence": conf})
    except Exception as e:
        return jsonify({"ok": False, "error": str(e)}), 500


@app.post("/run_voice")
def run_voice():
    if "file" not in request.files:
        return jsonify({"ok": False, "error": "No audio file. Use form-data key 'file'."}), 400

    audio_file = request.files["file"]
    suffix = Path(audio_file.filename).suffix or ".webm"

    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        audio_path = tmp.name
        audio_file.save(audio_path)

    try:
        with open(audio_path, "rb") as f:
            tr = client.audio.transcriptions.create(
                model="gpt-4o-mini-transcribe",
                file=f,
                prompt="සිංහල හඬ විධාන පමණක්."
            )

        payload, status = _handle_text_intent_flow(tr.text or "")
        return jsonify(payload), status

    except Exception as e:
        return jsonify({"ok": False, "error": str(e)}), 500

    finally:
        try:
            os.remove(audio_path)
        except Exception:
            pass


@app.post("/manual_intent")
def manual_intent():
    data = request.get_json(silent=True) or {}
    text = (data.get("text") or "").strip()
    payload, status = _handle_text_intent_flow(text)
    return jsonify(payload), status


@app.post("/command")
def command():
    data = request.get_json(silent=True) or {}
    cmd = (data.get("cmd") or "").strip()
    if not cmd:
        return jsonify({"ok": False, "error": "Missing cmd"}), 400

    output = _run_nav_command(cmd)
    pos = NAV.info() if NAV else ""

    response = {"ok": True, "output": output, "pos": pos}

    if cmd.strip().lower() == "sections":
        response["sections_text"] = _build_sections_full_text()

    return jsonify(response)


@app.post("/tts_mp3")
def tts_mp3():
    data = request.get_json(silent=True) or {}
    text = (data.get("text") or "").strip()
    if not text:
        return jsonify({"ok": False, "error": "Missing text"}), 400

    voice = (data.get("voice") or "alloy").strip()

    try:
        speech = client.audio.speech.create(
            model="gpt-4o-mini-tts",
            voice=voice,
            input=text,
            response_format="mp3",
        )

        audio_bytes = _speech_to_bytes(speech)
        audio_id = f"{uuid.uuid4().hex}.mp3"
        out_path = AUDIO_DIR / audio_id
        with open(out_path, "wb") as f:
            f.write(audio_bytes)
        _cleanup_audio_dir()

        return jsonify({"ok": True, "audio_url": f"/audio/{audio_id}"})
    except Exception as e:
        return jsonify({"ok": False, "error": str(e)}), 500


@app.get("/audio/<audio_id>")
def get_audio(audio_id: str):
    path = AUDIO_DIR / audio_id
    if not path.exists():
        return jsonify({"ok": False, "error": "Audio not found"}), 404
    return send_file(str(path), mimetype="audio/mpeg", as_attachment=False)


@app.post("/command_tts")
def command_tts():
    data = request.get_json(silent=True) or {}
    cmd = (data.get("cmd") or "").strip()
    if not cmd:
        return jsonify({"ok": False, "error": "Missing cmd"}), 400

    voice = (data.get("voice") or "alloy").strip()

    output = _run_nav_command(cmd)
    pos = NAV.info() if NAV else ""

    speak_text = _get_speak_text_for_cmd(cmd, output)
    if not speak_text:
        return jsonify({"ok": True, "output": output, "pos": pos, "audio_url": None})

    try:
        speech = client.audio.speech.create(
            model="gpt-4o-mini-tts",
            voice=voice,
            input=speak_text,
            response_format="mp3",
        )
        audio_bytes = _speech_to_bytes(speech)

        audio_id = f"{uuid.uuid4().hex}.mp3"
        out_path = AUDIO_DIR / audio_id
        with open(out_path, "wb") as f:
            f.write(audio_bytes)
        _cleanup_audio_dir()

        return jsonify({
            "ok": True,
            "output": output,
            "pos": pos,
            "audio_url": f"/audio/{audio_id}"
        })
    except Exception as e:
        return jsonify({
            "ok": True,
            "output": output,
            "pos": pos,
            "audio_url": None,
            "tts_error": str(e)
        })


@app.post("/manual_intent_tts")
def manual_intent_tts():
    data = request.get_json(silent=True) or {}
    text = (data.get("text") or "").strip()
    voice = (data.get("voice") or "alloy").strip()

    payload, status = _handle_text_intent_flow(text)
    if status != 200 or not payload.get("ok"):
        payload["audio_url"] = None
        return jsonify(payload), 200

    if payload.get("intent") == "STOP":
        payload["audio_url"] = None
        return jsonify(payload), 200

    cmd = payload.get("cmd") or ""
    output = payload.get("output") or ""
    speak_text = _get_speak_text_for_cmd(cmd, output) or output

    try:
        speech = client.audio.speech.create(
            model="gpt-4o-mini-tts",
            voice=voice,
            input=speak_text,
            response_format="mp3",
        )
        audio_bytes = _speech_to_bytes(speech)

        audio_id = f"{uuid.uuid4().hex}.mp3"
        out_path = AUDIO_DIR / audio_id
        with open(out_path, "wb") as f:
            f.write(audio_bytes)
        _cleanup_audio_dir()

        payload["audio_url"] = f"/audio/{audio_id}"
        return jsonify(payload), 200
    except Exception as e:
        payload["audio_url"] = None
        payload["tts_error"] = str(e)
        return jsonify(payload), 200


@app.post("/run_voice_tts")
def run_voice_tts():
    if "file" not in request.files:
        return jsonify({"ok": False, "error": "No audio file. Use form-data key 'file'."}), 400

    audio_file = request.files["file"]
    suffix = Path(audio_file.filename).suffix or ".webm"

    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        audio_path = tmp.name
        audio_file.save(audio_path)

    try:
        with open(audio_path, "rb") as f:
            tr = client.audio.transcriptions.create(
                model="gpt-4o-mini-transcribe",
                file=f,
                prompt="සිංහල හඬ විධාන පමණක්."
            )

        payload, status = _handle_text_intent_flow(tr.text or "")

        if status != 200 or not payload.get("ok") or payload.get("intent") == "STOP":
            payload["audio_url"] = None
            return jsonify(payload), 200

        cmd = payload.get("cmd") or ""
        output = payload.get("output") or ""
        speak_text = _get_speak_text_for_cmd(cmd, output) or output

        speech = client.audio.speech.create(
            model="gpt-4o-mini-tts",
            voice="alloy",
            input=speak_text,
            response_format="mp3",
        )
        audio_bytes = _speech_to_bytes(speech)

        audio_id = f"{uuid.uuid4().hex}.mp3"
        out_path = AUDIO_DIR / audio_id
        with open(out_path, "wb") as f:
            f.write(audio_bytes)
        _cleanup_audio_dir()

        payload["audio_url"] = f"/audio/{audio_id}"
        return jsonify(payload), 200

    except Exception as e:
        return jsonify({"ok": False, "error": str(e)}), 500

    finally:
        try:
            os.remove(audio_path)
        except Exception:
            pass


@app.get("/sections_preview")
def sections_preview():
    global NAV
    if NAV is None:
        return jsonify({"ok": False, "error": "No document loaded"}), 400

    sections = _collect_sections()
    preview_text = _build_sections_preview_text(limit=8)
    full_text = _build_sections_full_text()

    return jsonify({
        "ok": True,
        "sections": sections,
        "real_sections": _collect_real_sections(),
        "has_real_sections": _has_real_sections(),
        "preview_text": preview_text,
        "full_text": full_text,
    })


@app.get("/current_doc")
def current_doc():
    return jsonify({
        "ok": True,
        "loaded": NAV is not None,
        "current_doc": CURRENT_DOC_PATH,
    })


@app.get("/health")
def health():
    return jsonify({
        "ok": True,
        "loaded": NAV is not None,
        "current_doc": CURRENT_DOC_PATH,
    })


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)