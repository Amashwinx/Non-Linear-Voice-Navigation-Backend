# =========================
# ✅ UPDATED BACKEND (Step B v2.1)
# + manual typed text -> intent prediction (NEW /manual_intent + /manual_intent_tts)
# + keeps your old /command (expert CLI) unchanged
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

# -------------------------------------------------------
# Ensure we can import your scripts/ modules
# -------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]  # .../fullproject
SCRIPTS_DIR = PROJECT_ROOT / "scripts"
sys.path.insert(0, str(SCRIPTS_DIR))

# -------------------------------------------------------
# Load env (.env is in PROJECT ROOT)
# -------------------------------------------------------
load_dotenv()

# Your modules (must exist in scripts/)
from pdf_loader import build_temp_index_from_pdf  # noqa: E402
from txt_loader import build_temp_index_from_txt  # noqa: E402
from sentence_indexer import build_sentence_index_from_txt  # noqa: E402
from voice_navigation import VoiceNavigator  # noqa: E402

app = Flask(__name__)
CORS(app)

client = OpenAI()

# -------------------------------------------------------
# TTS Audio folder
# -------------------------------------------------------
AUDIO_DIR = PROJECT_ROOT / "vector_store" / "audio"
AUDIO_DIR.mkdir(parents=True, exist_ok=True)

# -------------------------------------------------------
# ML Intent Model (PP2 novelty)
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


# Global navigator instance
NAV: VoiceNavigator | None = None

# -------------------------------------------------------
# Tuning knobs
# -------------------------------------------------------
CONF_THRESH = 0.55     # if confidence < this => UNKNOWN (tune 0.50–0.65)
MIN_TEXT_LEN = 4       # very short ASR outputs are unreliable

QUESTION_HINTS = ["?", "ද?", "මොක", "ඇයි", "කෙසේ", "කොහෙද", "කවුද", "කියන්නද", "ද කියලා"]
SUMMARY_HINTS = ["සාරාංශ", "සාරංශ", "summary"]
STOP_HINTS = ["නවතන්න", "නවත්වන්න", "අතහරින්න", "stop", "pause"]
STOPWORDS_ONLY = {"කරන්න", "යන්න", "අන්න"}

# -------------------------------------------------------
# Helpers
# -------------------------------------------------------
def _safe_clear_temp_index():
    """Delete vector_store/temp_pdf if exists (Windows safe)."""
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


def _cleanup_audio_dir(max_files: int = 50):
    """Keep only latest MP3 files."""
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
    """Fix common Sinhala ASR mistakes + normalize whitespace."""
    t = (text or "").strip()
    t = re.sub(r"\s+", " ", t)
    t = t.replace("।", ".").replace("..", ".")

    # navigation fixes
    fixes = {
        "පේරට්ටයමු": "පෙරට යමු",
        "පේරට්ට යමු": "පෙරට යමු",
        "පේරට යමු": "පෙරට යමු",
        "ඉන්ඩිරියෙට යාමු": "ඊළඟට යමු",
        "ඉන්ඩිරියට යමු": "ඊළඟට යමු",
        "ඏන්ඩීරියට යාමු": "ඊළඟට යමු",
    }
    for bad, good in fixes.items():
        if bad in t:
            t = t.replace(bad, good)

    # summary noise variants (text normalization only)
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


def _looks_like_paragraph(t: str) -> bool:
    """Block long instruction-like transcripts (prevents prompt leakage)."""
    if len(t) > 80:
        return True
    bad = ["ට්‍රාන්ස්ක්‍රයිබ්", "spaces", "නොඇසුණු", "සාමාන්‍ය විධාන"]
    return sum(x in t for x in bad) >= 2


def _run_nav_command(cmd: str) -> str:
    global NAV
    if NAV is None:
        return "❌ Document not loaded yet. Call /load_txt or /load_pdf first."
    try:
        return NAV.process_command(cmd)
    except Exception as e:
        return f"❌ Command error: {e}"


def _get_speak_text_for_cmd(cmd: str, output: str) -> str:
    """Choose what text to speak for TTS responses."""
    global NAV
    if NAV is None:
        return output

    c = (cmd or "").strip().lower()

    if c == "read":
        NAV.clamp()
        return (NAV.meta[NAV.cur].get("chunk") or "").strip()

    if c.startswith("read_section"):
        try:
            parts = c.split()
            if len(parts) == 1:
                sec_title = NAV._cur_section()
            else:
                n = int(parts[1])
                sec_title = NAV.section_order[n]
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

    if c in ("next", "prev", "next_section", "prev_section", "search", "where"):
        NAV.clamp()
        return (NAV.meta[NAV.cur].get("chunk") or "").strip()

    return output


def _apply_search_safety_guard(intent_str: str, transcript: str) -> str:
    """If SEARCH looks wrong (summary/stop/garbage), convert to UNKNOWN."""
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
    """Return (intent_str, confidence)."""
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


# ----------------------------
# Section number slot extractor
# ----------------------------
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

    # digits
    m = re.search(r"\b(\d{1,3})\b", t)
    if m:
        n = int(m.group(1))
        if 1 <= n <= 500:
            return n

    # word forms
    for k, v in SIN_NUM.items():
        if k in t:
            return v

    return None


# -------------------------------------------------------
# Intent routing (model decides intent; we route to engine)
# -------------------------------------------------------
# ✅ Defensive: STOP not executed as NAV command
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
    """Convert predicted ML label to NAV CLI command."""
    if intent_str in DISABLED_INTENTS:
        return None

    t = (transcript or "").strip()
    if not t:
        return None

    # WHERE
    if intent_str == "WHERE":
        return "where"

    # JUMP_SECTION + slot
    if intent_str == "JUMP_SECTION":
        n = extract_section_number(t)
        if n is None:
            return None
        return f"jump_section {n}"

    # READ_SECTION + slot
    if intent_str == "READ_SECTION":
        n = extract_section_number(t)
        if n is None:
            return "read_section"  # "මේ කොටස කියවන්න"
        return f"read_section {n}"

    # SEARCH uses transcript as query
    if intent_str == "SEARCH":
        if len(t) < 2:
            return None
        return f"search {t}"

    # ANSWER intents need question slot
    if intent_str.startswith("ANSWER"):
        tmpl = INTENT_TO_ENGINE_CMD.get(intent_str)
        if not tmpl:
            return None
        return tmpl.format(q=t)

    # Everything else direct map
    return INTENT_TO_ENGINE_CMD.get(intent_str)


def _unknown_response(text: str, extra: str | None = None):
    msg = "❌ මට ඒ විධානය තේරුණේ නැහැ. 'ඊළඟ', 'පෙර', 'කියවන්න', 'සාරාංශය', 'හොයන්න', 'කොහෙද', 'නවතන්න' කියන්න."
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


def _handle_text_intent_flow(text_raw: str) -> tuple[dict, int]:
    """
    Shared pipeline for:
    - manual typed Sinhala text (NEW)
    - voice transcripts (existing)
    Returns (json_dict, http_status)
    """
    text = _normalize_asr_text((text_raw or "").strip())
    if not text:
        return {"ok": False, "error": "Missing text"}, 400

    if _looks_like_paragraph(text):
        j, _ = _unknown_response(text, extra="(instruction-like transcript blocked)")
        return j.get_json(), 200

    if len(text.strip()) < MIN_TEXT_LEN:
        j, _ = _unknown_response(text, extra="(too short / unclear)")
        return j.get_json(), 200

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
        j, _ = _unknown_response(text)
        return j.get_json(), 200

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


# -------------------------------------------------------
# 1) POST /load_pdf
# -------------------------------------------------------
@app.post("/load_pdf")
def load_pdf():
    global NAV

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
    pdf_path = uploads_dir / pdf_file.filename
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

    sections = []
    for i, sec in enumerate(NAV.section_order):
        label = sec if sec != "SECTION_START" else "(No Heading Section)"
        sections.append({"i": i, "title": label, "start_chunk": NAV.section_start_idx[sec]})

    return jsonify({"ok": True, "info": info, "sections": sections})


# -------------------------------------------------------
# 1b) POST /load_txt
# -------------------------------------------------------
@app.post("/load_txt")
def load_txt():
    global NAV

    data = request.get_json(silent=True) or {}
    rel_path = (data.get("path") or "data/docs/doc.txt").strip()

    max_chars = data.get("max_chars", 800)
    try:
        max_chars = int(max_chars)
    except Exception:
        max_chars = 800

    txt_path = PROJECT_ROOT / rel_path
    if not txt_path.exists():
        return jsonify({"ok": False, "error": f"TXT not found: {txt_path}"}), 404

    temp_txt_dir = PROJECT_ROOT / "vector_store" / "temp_txt"
    if temp_txt_dir.exists():
        for p in sorted(temp_txt_dir.rglob("*"), reverse=True):
            try:
                if p.is_file():
                    p.unlink()
                else:
                    p.rmdir()
            except Exception:
                pass
        try:
            temp_txt_dir.rmdir()
        except Exception:
            pass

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
    )

    sections = []
    try:
        for i, sec in enumerate(NAV.section_order):
            label = sec if sec != "SECTION_START" else "(TXT Start)"
            sections.append({"i": i, "title": label, "start_chunk": NAV.section_start_idx[sec]})
    except Exception:
        pass

    return jsonify({"ok": True, "info": info, "sent_info": sent_info, "sections": sections})


# -------------------------------------------------------
# 2) POST /transcribe
# -------------------------------------------------------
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


# -------------------------------------------------------
# 2b) POST /predict_intent
# -------------------------------------------------------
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


# -------------------------------------------------------
# 3) POST /run_voice (NO TTS)  ✅ Voice -> intent -> cmd -> NAV
# -------------------------------------------------------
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


# -------------------------------------------------------
# ✅ NEW 3b) POST /manual_intent (typed Sinhala -> intent -> cmd -> NAV)
# body: { "text": "සාරාංශේ පොඩි" }
# -------------------------------------------------------
@app.post("/manual_intent")
def manual_intent():
    data = request.get_json(silent=True) or {}
    text = (data.get("text") or "").strip()
    payload, status = _handle_text_intent_flow(text)
    return jsonify(payload), status


# -------------------------------------------------------
# 4) POST /command (manual expert CLI)
# body: { "cmd": "jump_section 3" }
# -------------------------------------------------------
@app.post("/command")
def command():
    data = request.get_json(silent=True) or {}
    cmd = (data.get("cmd") or "").strip()
    if not cmd:
        return jsonify({"ok": False, "error": "Missing cmd"}), 400

    output = _run_nav_command(cmd)
    pos = NAV.info() if NAV else ""
    return jsonify({"ok": True, "output": output, "pos": pos})


# -------------------------------------------------------
# 5) POST /tts_mp3
# -------------------------------------------------------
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


# -------------------------------------------------------
# 6) POST /command_tts (manual expert CLI + TTS)
# body: { "cmd": "read", "voice": "alloy" }
# -------------------------------------------------------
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

        return jsonify({"ok": True, "output": output, "pos": pos, "audio_url": f"/audio/{audio_id}"})
    except Exception as e:
        return jsonify({"ok": True, "output": output, "pos": pos, "audio_url": None, "tts_error": str(e)})


# -------------------------------------------------------
# ✅ NEW 6b) POST /manual_intent_tts (typed Sinhala -> intent -> cmd -> NAV -> TTS)
# body: { "text": "කොටස තුනට යන්න", "voice": "alloy" }
# -------------------------------------------------------
@app.post("/manual_intent_tts")
def manual_intent_tts():
    data = request.get_json(silent=True) or {}
    text = (data.get("text") or "").strip()
    voice = (data.get("voice") or "alloy").strip()

    payload, status = _handle_text_intent_flow(text)
    if status != 200 or not payload.get("ok"):
        payload["audio_url"] = None
        return jsonify(payload), 200

    # for STOP: no tts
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


# -------------------------------------------------------
# 7) POST /run_voice_tts (VOICE + TTS)
# -------------------------------------------------------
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

        # if not ok or STOP -> no tts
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


@app.get("/health")
def health():
    return jsonify({"ok": True, "loaded": NAV is not None})


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)