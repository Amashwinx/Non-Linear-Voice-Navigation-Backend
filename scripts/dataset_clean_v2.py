import pandas as pd
from pathlib import Path

IN_PATH = Path("data/commands/sinhala_intent_commands_dataset_balanced_50_each.csv")
OUT_PATH = Path("data/commands/sinhala_intent_commands_dataset_v2.csv")

REMOVE = {"GO_TO_TOPIC", "GO_BACK_HISTORY", "GO_BACK_TO_ANSWER"}

df = pd.read_csv(IN_PATH)

# normalize column names
df.columns = [c.strip().lower() for c in df.columns]

# -----------------------------
# ✅ HANDLE label → intent
# -----------------------------
if "intent" not in df.columns:
    if "label" in df.columns:
        df = df.rename(columns={"label": "intent"})
    else:
        raise ValueError(
            f"Dataset must contain 'intent' or 'label'. Found: {df.columns}"
        )

if "text" not in df.columns:
    raise ValueError(f"'text' column missing. Found: {df.columns}")

# cleanup
df["text"] = df["text"].astype(str).str.strip()
df["intent"] = df["intent"].astype(str).str.strip()

df = df[df["text"].str.len() > 0].copy()

# remove unwanted intents
df = df[~df["intent"].isin(REMOVE)].copy()

# save
df.to_csv(OUT_PATH, index=False, encoding="utf-8-sig")

print("✅ Saved:", OUT_PATH)
print("\nIntents:")
print(sorted(df["intent"].unique()))
print("\nCounts:")
print(df["intent"].value_counts())