from gtts import gTTS
import os
import tempfile
import subprocess
from pathlib import Path

def _make_temp_mp3_path() -> str:
    # mkstemp gives a path + file descriptor; close it immediately (Windows-safe)
    fd, path = tempfile.mkstemp(suffix=".mp3")
    os.close(fd)
    return path

def speak_sinhala(text: str, autoplay: bool = True) -> str | None:
    """
    Sinhala text -> mp3 using gTTS.
    Windows-safe temp file creation (prevents file-lock errors).
    """
    try:
        out_path = _make_temp_mp3_path()
        tts = gTTS(text=text, lang="si")
        tts.save(out_path)

        if autoplay:
            # Use cmd start with a title "" for correct quoting
            subprocess.Popen(
                ["cmd", "/c", "start", "", str(Path(out_path))],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                shell=False
            )

        return out_path

    except Exception as e:
        print("❌ TTS Error:", e)
        return None
