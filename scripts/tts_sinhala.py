from gtts import gTTS
import os
import tempfile
import subprocess
from pathlib import Path
import re
from typing import List, Optional, Union

def _make_temp_mp3_path(prefix: str = "si_", part: int = 1) -> str:
    tmp_dir = Path(tempfile.gettempdir()) / "sinhala_tts"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    return str(tmp_dir / f"{prefix}{part:02d}.mp3")

def _split_sinhala_text(text: str, max_chars: int = 900) -> List[str]:
    """
    Split text into chunks gTTS can handle more reliably.
    Prefer sentence boundaries, fallback to hard split.
    """
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return []

    # Split by Sinhala/English sentence punctuation
    parts = re.split(r"(?<=[\.\!\?।])\s+", text)
    chunks = []
    cur = ""

    def flush():
        nonlocal cur
        if cur.strip():
            chunks.append(cur.strip())
        cur = ""

    for p in parts:
        if not p:
            continue
        if len(cur) + len(p) + 1 <= max_chars:
            cur = (cur + " " + p).strip()
        else:
            flush()
            if len(p) <= max_chars:
                cur = p
            else:
                # hard split very long sentence
                start = 0
                while start < len(p):
                    end = min(start + max_chars, len(p))
                    piece = p[start:end].strip()
                    if piece:
                        chunks.append(piece)
                    start = end

    flush()
    return chunks

def speak_sinhala(
    text: str,
    autoplay: bool = True,
    split_long: bool = True,
    max_chars: int = 900,
    open_folder: bool = False,
) -> Union[Optional[str], List[str]]:
    """
    Sinhala text -> speech using gTTS.

    - If split_long=True: returns list of mp3 paths (parts)
    - If split_long=False: returns single mp3 path

    Note: Without extra libraries, we cannot guarantee seamless sequential playback.
    """
    try:
        chunks = [text.strip()]
        if split_long:
            chunks = _split_sinhala_text(text, max_chars=max_chars)

        if not chunks:
            print("⚠️ Empty text. Nothing to speak.")
            return None

        prefix = next(tempfile._get_candidate_names())  # unique-ish id
        paths: List[str] = []

        for i, chunk in enumerate(chunks, start=1):
            out_path = _make_temp_mp3_path(prefix=prefix + "_", part=i)
            tts = gTTS(text=chunk, lang="si")
            tts.save(out_path)
            paths.append(out_path)

        if autoplay:
            # Open ONLY the first file (stable)
            # User can close player and open next part if needed
            subprocess.Popen(
                ["cmd", "/c", "start", "", str(Path(paths[0]))],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                shell=False
            )

            if open_folder:
                subprocess.Popen(
                    ["cmd", "/c", "start", "", str(Path(paths[0]).parent)],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    shell=False
                )

        return paths if len(paths) > 1 else paths[0]

    except Exception as e:
        print("❌ TTS Error:", e)
        return None
