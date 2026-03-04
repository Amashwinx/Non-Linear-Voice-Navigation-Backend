import pandas as pd
from pathlib import Path

PATH = Path(r"data\commands\sinhala_intent_commands_dataset_v2.csv")
df = pd.read_csv(PATH)

df.columns = [c.strip().lower() for c in df.columns]
if "intent" not in df.columns and "label" in df.columns:
    df = df.rename(columns={"label": "intent"})

unknown_pack = [
    "අන්න", "කරන්න", "හ්ම්", "හරි", "ඔව්", "නෑ", "දැන්", "ම්", "ආ", "අනේ",
    "එහෙමද", "හොඳයි", "ok", "yes", "no", "hello", "හෙලෝ", "මට තේරෙන්නෑ",
    "මට අමාරුයි", "ඒ මොකක්ද", "මම දන්නෙ නෑ", "ඉතින්", "ඔයා කවුද",
    "ආයෙත්", "තව", "වෙලා", "එක", "දෙක", "තුන", "නිකං",
    "google බලන්න", "youtube දාන්න", "spotify දාන්න", "whatsapp යවන්න",
    "කෝල් එකක් දාන්න", "සංගීතය දාන්න", "කැමරා එක අරින්න", "wifi අරිනවා",
    "battery බැහැලා", "මට හොඳට ඇහෙන්නෑ", "මට බෑ", "හ්ම් හ්ම්",
    "ආ ආ", "ඇ", "මොකක්", "හරි හරි", "එහෙම නෑ", "නවතන්න දැන්ම",
]

rows = [(t, "UNKNOWN") for t in unknown_pack]
df2 = pd.DataFrame(rows, columns=["text", "intent"])
df = pd.concat([df, df2], ignore_index=True)

df["text"] = df["text"].astype(str).str.strip()
df["intent"] = df["intent"].astype(str).str.strip()
df = df.drop_duplicates(subset=["text", "intent"]).reset_index(drop=True)

df.to_csv(PATH, index=False, encoding="utf-8-sig")
print("✅ Added UNKNOWN. New counts:\n", df["intent"].value_counts())