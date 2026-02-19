import pandas as pd
from segmentation import sinhala_segment

INPUT = "data/cleaned/cleaned_sinhala.csv"
OUTPUT = "data/cleaned/segmented_sinhala.csv"

df = pd.read_csv(INPUT)
segments = []

for text in df["text"].fillna(""):
    seg = sinhala_segment(text)

    # Convert each paragraph + sentences into simple strings
    for block in seg:
        segments.append({
            "paragraph": block["paragraph"],
            "sentences": " | ".join(block["sentences"])
        })

pd.DataFrame(segments).to_csv(OUTPUT, index=False, encoding="utf-8")
print("✔ Segmentation complete! Saved to", OUTPUT)
