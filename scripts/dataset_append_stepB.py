import pandas as pd
from pathlib import Path

V2_PATH = Path("data/commands/sinhala_intent_commands_dataset_v2.csv")
OUT_PATH = Path("data/commands/sinhala_intent_commands_dataset_v2.csv")  # overwrite same file

df = pd.read_csv(V2_PATH)
df.columns = [c.strip().lower() for c in df.columns]

def add(rows):
    global df
    df = pd.concat([df, pd.DataFrame(rows, columns=["text", "intent"])], ignore_index=True)

# ---------------------------
# NEW INTENTS
# ---------------------------

# WHERE (30)
add([
    ("මම කොහෙද ඉන්නේ", "WHERE"),
    ("දැනට කොහෙද", "WHERE"),
    ("මේ කොටස මොකක්ද", "WHERE"),
    ("දැනට ඉන්නේ මොන කොටසද", "WHERE"),
    ("මගේ තැන කියන්න", "WHERE"),
    ("දැනට කොටස කියන්න", "WHERE"),
    ("මේක මොන කොටසද", "WHERE"),
    ("කොහෙද කියලා කියන්න", "WHERE"),
    ("දැනට ඉන්න තැන", "WHERE"),
    ("මම දැන් කොහෙද", "WHERE"),
    ("මේ කොටස නම මොකක්ද", "WHERE"),
    ("දැනට කොටස මොකක්ද", "WHERE"),
    ("මේක මොන අංශයද", "WHERE"),
    ("මම ඉන්නේ කවුද කොටසෙද", "WHERE"),
    ("දැනට පරිච්ඡේදය මොකක්ද", "WHERE"),
    ("මේ කොටස හදුනාගන්න", "WHERE"),
    ("තැන පෙන්වන්න", "WHERE"),
    ("position කියන්න", "WHERE"),
    ("මම ඉන්නේ කොටස කොහෙද", "WHERE"),
    ("දැනට කියවන්නේ මොන කොටසද", "WHERE"),
    ("මේක title එක මොකක්ද", "WHERE"),
    ("මේ කොටසේ නම", "WHERE"),
    ("කොටස නම කියන්න", "WHERE"),
    ("දැනට කොටස එකේ නම", "WHERE"),
    ("මම කොහේද තියෙන්නේ", "WHERE"),
    ("දැනට ඉන්නෙ කොහේද", "WHERE"),
    ("මේ කොටස මොකක්ද ද", "WHERE"),
    ("කොහෙද ඉන්නේ", "WHERE"),
    ("මගේ current section එක", "WHERE"),
    ("මේක current කොටසද", "WHERE"),
])

# STOP (30)  -> frontend should stop mic / stop TTS
add([
    ("නවත්වන්න", "STOP"),
    ("නවතන්න", "STOP"),
    ("දැන් නවත්වන්න", "STOP"),
    ("නවත්වලා දාන්න", "STOP"),
    ("අතහරින්න", "STOP"),
    ("නවත්වන්න දැන්", "STOP"),
    ("stop", "STOP"),
    ("pause", "STOP"),
    ("stop කරන්න", "STOP"),
    ("pause කරන්න", "STOP"),
    ("නවතන්න දැන්", "STOP"),
    ("කතා නවත්වන්න", "STOP"),
    ("කියවීම නවත්වන්න", "STOP"),
    ("නවත්වන්න කියවීම", "STOP"),
    ("දැන් ඉවරයි", "STOP"),
    ("හරි නවත්වන්න", "STOP"),
    ("දැන් ඇති", "STOP"),
    ("අපි නවත්වමු", "STOP"),
    ("හරි stop", "STOP"),
    ("stop යමු", "STOP"),
    ("pause යමු", "STOP"),
    ("නවත්වන්න ටිකක්", "STOP"),
    ("ටිකක් නවත්තන්න", "STOP"),
    ("නවත්තන්න", "STOP"),
    ("නවත්වනවා", "STOP"),
    ("අස්සෙන් නවත්වන්න", "STOP"),
    ("නවත්වලා ඉන්න", "STOP"),
    ("stop වන්න", "STOP"),
    ("pause වන්න", "STOP"),
    ("අතහැරලා දාන්න", "STOP"),
])

# ---------------------------
# Section intents (slot later)
# ---------------------------

# JUMP_SECTION (60) (mix digits + words)
add([
    ("දෙවැනි කොටසට යන්න", "JUMP_SECTION"),
    ("තුන්වැනි කොටසට යන්න", "JUMP_SECTION"),
    ("හතරවැනි කොටසට යන්න", "JUMP_SECTION"),
    ("පස්වැනි කොටසට යන්න", "JUMP_SECTION"),
    ("කොටස 2 ට යන්න", "JUMP_SECTION"),
    ("කොටස 3 ට යන්න", "JUMP_SECTION"),
    ("කොටස 4 ට යන්න", "JUMP_SECTION"),
    ("කොටස 5 ට යන්න", "JUMP_SECTION"),
    ("අංශය 2 ට යන්න", "JUMP_SECTION"),
    ("අංශය 3 ට යන්න", "JUMP_SECTION"),
    ("පරිච්ඡේදය 2 ට යන්න", "JUMP_SECTION"),
    ("පරිච්ඡේද 3 ට යන්න", "JUMP_SECTION"),
    ("දෙවැනි අංශයට යන්න", "JUMP_SECTION"),
    ("තුන්වැනි අංශයට යමු", "JUMP_SECTION"),
    ("පස්වැනි පරිච්ඡේදයට යන්න", "JUMP_SECTION"),
    ("අංක 2 කොටසට යන්න", "JUMP_SECTION"),
    ("අංක 3 කොටසට යන්න", "JUMP_SECTION"),
    ("කොටස දෙකට යන්න", "JUMP_SECTION"),
    ("කොටස තුනට යන්න", "JUMP_SECTION"),
    ("කොටස හතරට යන්න", "JUMP_SECTION"),
    ("කොටස පහට යන්න", "JUMP_SECTION"),
    ("කොටස් දෙවැනියට යන්න", "JUMP_SECTION"),
    ("කොටස් තුන්වැනියට යන්න", "JUMP_SECTION"),
    ("section 2 ට යන්න", "JUMP_SECTION"),
    ("section 3 ට යන්න", "JUMP_SECTION"),
    ("දෙවැනි කොටසට යමු", "JUMP_SECTION"),
    ("තුන්වැනි කොටසට යමු", "JUMP_SECTION"),
    ("කොටස අටට යන්න", "JUMP_SECTION"),
    ("කොටස 8 ට යන්න", "JUMP_SECTION"),
    ("අංශය අටට යන්න", "JUMP_SECTION"),
    ("පරිච්ඡේදය අටට යන්න", "JUMP_SECTION"),
])

# READ_SECTION (60)
add([
    ("දෙවැනි කොටස කියවන්න", "READ_SECTION"),
    ("තුන්වැනි කොටස කියවන්න", "READ_SECTION"),
    ("හතරවැනි කොටස කියවන්න", "READ_SECTION"),
    ("පස්වැනි කොටස කියවන්න", "READ_SECTION"),
    ("කොටස 2 කියවන්න", "READ_SECTION"),
    ("කොටස 3 කියවන්න", "READ_SECTION"),
    ("කොටස 4 කියවන්න", "READ_SECTION"),
    ("කොටස 5 කියවන්න", "READ_SECTION"),
    ("අංශය 2 කියවන්න", "READ_SECTION"),
    ("අංශය 3 කියවන්න", "READ_SECTION"),
    ("පරිච්ඡේදය 2 කියවන්න", "READ_SECTION"),
    ("පරිච්ඡේද 3 කියවන්න", "READ_SECTION"),
    ("දෙවැනි අංශය කියවන්න", "READ_SECTION"),
    ("තුන්වැනි අංශය කියවන්න", "READ_SECTION"),
    ("පස්වැනි පරිච්ඡේදය කියවන්න", "READ_SECTION"),
    ("අංක 2 කොටස කියවන්න", "READ_SECTION"),
    ("අංක 3 කොටස කියවන්න", "READ_SECTION"),
    ("කොටස දෙක කියවන්න", "READ_SECTION"),
    ("කොටස තුන කියවන්න", "READ_SECTION"),
    ("කොටස හතර කියවන්න", "READ_SECTION"),
    ("කොටස පහ කියවන්න", "READ_SECTION"),
    ("කොටස් දෙවැනිය කියවන්න", "READ_SECTION"),
    ("කොටස් තුන්වැනිය කියවන්න", "READ_SECTION"),
    ("section 2 කියවන්න", "READ_SECTION"),
    ("section 3 කියවන්න", "READ_SECTION"),
    ("දෙවැනි කොටස කියවපන්", "READ_SECTION"),
    ("තුන්වැනි කොටස කියවපන්", "READ_SECTION"),
    ("කොටස 8 කියවන්න", "READ_SECTION"),
    ("කොටස අට කියවන්න", "READ_SECTION"),
    ("අංශය අට කියවන්න", "READ_SECTION"),
    ("පරිච්ඡේදය අට කියවන්න", "READ_SECTION"),
])

# ---------------------------
# Noisy ASR variants (add based on your logs)
# ---------------------------
add([
    ("සාවාන්ෂය", "SUMMARIZE_DOC_LONG"),
    ("සරාන්ෂය", "SUMMARIZE_DOC_LONG"),
    ("සරංච", "SUMMARIZE_DOC_LONG"),
    ("ඉඩාරියේට යන්න", "NEXT"),
    ("චිද්‍රියට", "NEXT"),
    ("පසුපාසයන්න", "PREV"),
    ("නවතන්න", "STOP"),
])

# ---------------------------
# UNKNOWN (120-ish)
# ---------------------------
add([
    ("හ්ම්", "UNKNOWN"),
    ("අන්න", "UNKNOWN"),
    ("කරන්න", "UNKNOWN"),
    ("හරි", "UNKNOWN"),
    ("ඔව්", "UNKNOWN"),
    ("දැන්", "UNKNOWN"),
    ("ඇ", "UNKNOWN"),
    ("ම්", "UNKNOWN"),
    ("නෑ", "UNKNOWN"),
    ("ආ", "UNKNOWN"),
    ("කියන්න", "UNKNOWN"),
    ("හෙලෝ", "UNKNOWN"),
    ("hello", "UNKNOWN"),
    ("මට තේරෙන්නෑ", "UNKNOWN"),
    ("ඒ මොකක්ද", "UNKNOWN"),
    ("ඉතින්", "UNKNOWN"),
    ("හොඳයි", "UNKNOWN"),
    ("ගූගල් එකේ බලන්න", "UNKNOWN"),
    ("spotify ඇරලා දෙන්න", "UNKNOWN"),
    ("whatsapp message එකක් යවන්න", "UNKNOWN"),
    ("මට කෝල් එකක් දාන්න", "UNKNOWN"),
    ("සංගීතය දාන්න", "UNKNOWN"),
    ("ටිකක් ඉන්න", "UNKNOWN"),
    ("අපි බලමු", "UNKNOWN"),
    ("අනේ", "UNKNOWN"),
    ("එහෙමද", "UNKNOWN"),
    ("හරි නේ", "UNKNOWN"),
    ("ok", "UNKNOWN"),
    ("yes", "UNKNOWN"),
    ("no", "UNKNOWN"),
])

# final cleanup
df["text"] = df["text"].astype(str).str.strip()
df["intent"] = df["intent"].astype(str).str.strip()
df = df[df["text"].str.len() > 0].copy()
df = df.drop_duplicates(subset=["text", "intent"]).reset_index(drop=True)

df.to_csv(OUT_PATH, index=False, encoding="utf-8-sig")
print("✅ Updated:", OUT_PATH)
print("Rows:", len(df))
print("Counts:\n", df["intent"].value_counts())