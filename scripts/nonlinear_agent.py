from __future__ import annotations
import sys
from pathlib import Path

# Add scripts/ directory to Python path
sys.path.append(str(Path(__file__).parent))

from pdf_loader import build_temp_index_from_pdf
from voice_navigation import VoiceNavigator



def main():
    print("\n===== Nonlinear Sinhala Smart Reader (Phase 4) =====")
    pdf_path = input("📄 Enter PDF path: ").strip().strip('"')

    if not Path(pdf_path).exists():
        print("❌ PDF not found:", pdf_path)
        return

    print("\n⚙️ Building temporary FAISS index for this PDF...")
    info = build_temp_index_from_pdf(
        pdf_path=pdf_path,
        out_dir="vector_store/temp_pdf",
        max_chars=250,
    )
    print("✅ Temp index created:", info)

    nav = VoiceNavigator(
        index_path="vector_store/temp_pdf/faiss_index.bin",
        meta_path="vector_store/temp_pdf/metadata.pkl",
    )
    nav.run()


if __name__ == "__main__":
    main()
