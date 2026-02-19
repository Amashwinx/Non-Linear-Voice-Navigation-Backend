from __future__ import annotations

import io
import os
import sys
import json
import tempfile
from pathlib import Path
from contextlib import redirect_stdout

from flask import Flask, request, jsonify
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
load_dotenv()   # ✅ loads C:\fullproject\.env automatically

# Your modules (must exist in scripts/)
from pdf_loader import build_temp_index_from_pdf  # noqa: E402
from voice_navigation import VoiceNavigator        # noqa: E402


app = Flask(__name__)
CORS(app)  # allow React dev server calls

client = OpenAI()

# Global navigator instance (PP1 simple)
NAV: VoiceNavigator | None = None


# -------------------------------------------------------
# Helpers
# -------------------------------------------------------
def _safe_clear_temp_index():
    """Delete vector_store/temp_pdf if exists (Windows safe)."""
    temp_dir = PROJECT_ROOT / "vector_store" / "temp_pdf"
    if temp_dir.exists():
        # equivalent to Remove-Item -Recurse -Force
        for p in sorted(temp_dir.rglob("*"), reverse=True):
            try:
                if p.is_file():
                    p.unlink()
                else:
                    p.rmdir()
            except:
                pass
        try:
            temp_dir.rmdir()
        except:
            pass


def _run_nav_command(cmd: str) -> str:
    """
    Calls nav.process_command(cmd) and returns output.
    If you didn't add process_command yet, you'll add it in step 2 below.
    """
    global NAV
    if NAV is None:
        return "❌ PDF not loaded yet. Call /load_pdf first."

    try:
        return NAV.process_command(cmd)
    except Exception as e:
        return f"❌ Command error: {e}"


# -------------------------------------------------------
# 1) POST /load_pdf
# -------------------------------------------------------
@app.post("/load_pdf")
def load_pdf():
    """
    multipart/form-data:
      - file: PDF
      - max_chars (optional): int
    """
    global NAV

    if "file" not in request.files:
        return jsonify({"ok": False, "error": "No file field. Use form-data key 'file'."}), 400

    pdf_file = request.files["file"]
    if not pdf_file.filename.lower().endswith(".pdf"):
        return jsonify({"ok": False, "error": "Only .pdf allowed"}), 400

    max_chars = request.form.get("max_chars", "250")
    try:
        max_chars = int(max_chars)
    except:
        max_chars = 250

    # Save uploaded pdf to a temp location
    uploads_dir = PROJECT_ROOT / "vector_store" / "uploads"
    uploads_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = uploads_dir / pdf_file.filename
    pdf_file.save(str(pdf_path))

    # Clear old temp index (optional but helps avoid stale index)
    _safe_clear_temp_index()

    # Build FAISS temp index
    out_dir = PROJECT_ROOT / "vector_store" / "temp_pdf"
    info = build_temp_index_from_pdf(
        pdf_path=str(pdf_path),
        out_dir=str(out_dir),
        max_chars=max_chars,
    )

    # Create navigator instance
    NAV = VoiceNavigator(
        index_path=str(out_dir / "faiss_index.bin"),
        meta_path=str(out_dir / "metadata.pkl"),
    )

    # Return sections list for UI
    sections = []
    for i, sec in enumerate(NAV.section_order):
        label = sec if sec != "SECTION_START" else "(No Heading Section)"
        sections.append({"i": i, "title": label, "start_chunk": NAV.section_start_idx[sec]})

    return jsonify({
        "ok": True,
        "info": info,
        "sections": sections,
    })


# -------------------------------------------------------
# 2) POST /transcribe
# -------------------------------------------------------
@app.post("/transcribe")
def transcribe():
    """
    multipart/form-data:
      - file: audio (webm/wav/mp3/m4a)
    Returns: { ok, text }
    """
    if "file" not in request.files:
        return jsonify({"ok": False, "error": "No audio file. Use form-data key 'file'."}), 400

    audio_file = request.files["file"]

    # Save to temp file
    suffix = Path(audio_file.filename).suffix or ".webm"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        audio_path = tmp.name
        audio_file.save(audio_path)

    try:
        with open(audio_path, "rb") as f:
            tr = client.audio.transcriptions.create(
                model="gpt-4o-mini-transcribe",
                file=f,
                prompt="මෙය පැහැදිලි සිංහල කථනයකි. කරුණාකර නිවැරදි සිංහල වාක්‍ය ලෙසම ට්‍රාන්ස්ක්‍රයිබ් කරන්න."
            )

        text = (tr.text or "").strip()
        return jsonify({"ok": True, "text": text})

    except Exception as e:
        return jsonify({"ok": False, "error": str(e)}), 500

    finally:
        try:
            os.remove(audio_path)
        except:
            pass


# -------------------------------------------------------
# 3) POST /command
# -------------------------------------------------------
@app.post("/command")
def command():
    """
    JSON:
      { "cmd": "sections" }
    Returns: { ok, output }
    """
    data = request.get_json(silent=True) or {}
    cmd = (data.get("cmd") or "").strip()
    if not cmd:
        return jsonify({"ok": False, "error": "Missing cmd"}), 400

    output = _run_nav_command(cmd)

    # also send current position info for UI
    pos = ""
    if NAV is not None:
        pos = NAV.info()

    return jsonify({"ok": True, "output": output, "pos": pos})


@app.get("/health")
def health():
    return jsonify({"ok": True, "loaded": NAV is not None})


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)