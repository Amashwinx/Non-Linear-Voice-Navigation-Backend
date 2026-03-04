# ============================================
# ✅ v4 Training Script (Option A)
# - Loads your existing dataset:
#     data/commands/sinhala_intent_commands_dataset_v2.csv
# - Appends MANY summarization variations (SHORT/MED/LONG + DOC)
# - Applies SAME normalization style as backend
# - Trains TF-IDF with char n-grams (char_wb 3–5) ✅ best for Sinhala + short text + ASR noise
# - Uses LinearSVC(class_weight="balanced") + CalibratedClassifierCV for confidence
# - Saves:
#     data/commands/sinhala_intent_commands_dataset_v2_plus_summarize_v4.csv
#     models/intent_svm_v4.pkl
#     models/tfidf_vectorizer_v4.pkl
# - Prints class counts + report + quick confidence check
# ============================================

import re
import joblib
import pandas as pd
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import classification_report


# =========================
# CONFIG
# =========================
PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATASET_IN = PROJECT_ROOT / "data" / "commands" / "sinhala_intent_commands_dataset_v2.csv"
DATASET_OUT = PROJECT_ROOT / "data" / "commands" / "sinhala_intent_commands_dataset_v2_plus_summarize_v4.csv"

MODEL_OUT = PROJECT_ROOT / "models" / "intent_svm_v4.pkl"
VEC_OUT = PROJECT_ROOT / "models" / "tfidf_vectorizer_v4.pkl"


# =========================
# Normalization (match backend style)
# =========================
def normalize_asr_text(text: str) -> str:
    t = (text or "").strip()
    t = re.sub(r"\s+", " ", t)
    t = t.replace("।", ".").replace("..", ".")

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


# =========================
# Summarize augmentation (reduced overlap / clearer signals)
# =========================
def make_summarize_rows():
    sum_words = ["සාරාංශය", "සාරාංශ", "සාරංශ", "summary"]
    give_words = ["දෙන්න", "කරන්න", "කියන්න", "ලබාදෙන්න", "කරලා දෙන්න", "දෙනවද"]
    doc_words = ["මුළු ලිපියම", "සම්පූර්ණ ලිපිය", "මුළු ලේඛනයම", "දොකුමන්ට් එකම", "ලිපිය එකම"]

    # IMPORTANT: keep markers more label-specific (less cross-label overlap)
    short_markers = ["පොඩි", "කෙටි", "කෙටියෙන්", "ඉතා කෙටි"]
    med_markers = ["මධ්‍යම", "සාමාන්‍ය", "මැද", "සාමාන්‍ය ප්‍රමාණයෙන්"]
    long_markers = ["දිග", "විස්තරාත්මක", "සම්පූර්ණ", "ගොඩක් විස්තර", "විස්තර එක්ක"]

    rows = []

    def add(label, txt):
        txt = normalize_asr_text(txt)
        if txt:
            rows.append({"text": txt, "label": label})

    # ---------- SHORT ----------
    # single-word + short utterances
    for s in sum_words:
        add("SUMMARIZE_SHORT", s)
        add("SUMMARIZE_SHORT", f"{s} {give_words[0]}")
        add("SUMMARIZE_SHORT", f"{s} {give_words[1]}")
        add("SUMMARIZE_SHORT", f"{s} {give_words[2]}")

        for m in short_markers:
            add("SUMMARIZE_SHORT", f"{s} {m}")
            add("SUMMARIZE_SHORT", f"{s} {m} {give_words[0]}")
            add("SUMMARIZE_SHORT", f"{m} {s}")
            add("SUMMARIZE_SHORT", f"{m} {s} {give_words[0]}")

    # common Sinhala phrasing
    add("SUMMARIZE_SHORT", "සාරාංශේ පොඩි")
    add("SUMMARIZE_SHORT", "සාරාංශය පොඩ්ඩක්")
    add("SUMMARIZE_SHORT", "කෙටි සාරාංශයක් දෙන්න")
    add("SUMMARIZE_SHORT", "සාරාංශය කෙටියෙන් දෙන්න")
    add("SUMMARIZE_SHORT", "මේක කෙටියෙන් සාරාංශ කරන්න")
    add("SUMMARIZE_SHORT", "කෙටි කරලා කියන්න")
    add("SUMMARIZE_SHORT", "කෙටියෙන් කියන්න")

    # ---------- MEDIUM ----------
    for s in sum_words:
        for m in med_markers:
            add("SUMMARIZE_MEDIUM", f"{m} {s}")
            add("SUMMARIZE_MEDIUM", f"{s} {m}")
            add("SUMMARIZE_MEDIUM", f"{m} {s} {give_words[0]}")
            add("SUMMARIZE_MEDIUM", f"{s} {m} {give_words[0]}")

    add("SUMMARIZE_MEDIUM", "මධ්‍යම සාරාංශයක් දෙන්න")
    add("SUMMARIZE_MEDIUM", "සාමාන්‍ය සාරාංශය දෙන්න")
    add("SUMMARIZE_MEDIUM", "සාරාංශය මධ්‍යමට දෙන්න")
    add("SUMMARIZE_MEDIUM", "මැද ප්‍රමාණයෙන් සාරාංශයක්")

    # ---------- LONG ----------
    for s in sum_words:
        for m in long_markers:
            add("SUMMARIZE_LONG", f"{m} {s}")
            add("SUMMARIZE_LONG", f"{s} {m}")
            add("SUMMARIZE_LONG", f"{m} {s} {give_words[0]}")
            add("SUMMARIZE_LONG", f"{s} {m} {give_words[0]}")

    add("SUMMARIZE_LONG", "විස්තරාත්මක සාරාංශයක් දෙන්න")
    add("SUMMARIZE_LONG", "සම්පූර්ණ සාරාංශය දෙන්න")
    add("SUMMARIZE_LONG", "ගොඩක් විස්තර එක්ක සාරාංශ කරන්න")
    add("SUMMARIZE_LONG", "විස්තර දාලා කියන්න")

    # ---------- DOC LEVEL ----------
    for d in doc_words:
        add("SUMMARIZE_DOC_SHORT", f"{d} කෙටියෙන් සාරාංශ කරන්න")
        add("SUMMARIZE_DOC_SHORT", f"{d} සාරාංශය පොඩි")
        add("SUMMARIZE_DOC_SHORT", f"{d} කෙටි සාරාංශයක්")

        add("SUMMARIZE_DOC_MEDIUM", f"{d} මධ්‍යම සාරාංශයක් දෙන්න")
        add("SUMMARIZE_DOC_MEDIUM", f"{d} සාමාන්‍ය සාරාංශයක්")

        add("SUMMARIZE_DOC_LONG", f"{d} විස්තරාත්මක සාරාංශයක් දෙන්න")
        add("SUMMARIZE_DOC_LONG", f"{d} දිග සාරාංශයක්")
        add("SUMMARIZE_DOC_LONG", f"{d} සම්පූර්ණ සාරාංශය")

    # ---------- ASR-ish noisy variants ----------
    add("SUMMARIZE_SHORT", "සරාංශ")
    add("SUMMARIZE_SHORT", "සරාන්ශය")
    add("SUMMARIZE_SHORT", "සාවාන්ෂය")

    return pd.DataFrame(rows)


def find_text_label_columns(df: pd.DataFrame) -> tuple[str, str]:
    cols = {c.lower().strip(): c for c in df.columns}

    text_candidates = ["text", "command", "utterance", "sentence", "transcript"]
    label_candidates = ["label", "intent", "class", "y"]

    text_col = next((cols[c] for c in text_candidates if c in cols), None)
    label_col = next((cols[c] for c in label_candidates if c in cols), None)

    if not text_col or not label_col:
        raise ValueError(
            f"Could not detect text/label columns. Found columns: {list(df.columns)}\n"
            "Rename columns to text,label or adjust candidates."
        )
    return text_col, label_col


def main():
    if not DATASET_IN.exists():
        raise FileNotFoundError(f"Dataset not found: {DATASET_IN}")

    df = pd.read_csv(DATASET_IN, encoding="utf-8")
    text_col, label_col = find_text_label_columns(df)

    base = df[[text_col, label_col]].copy()
    base.columns = ["text", "label"]

    base["text"] = base["text"].astype(str).map(normalize_asr_text)
    base["label"] = base["label"].astype(str).str.strip()

    # augment
    aug = make_summarize_rows()

    df_all = pd.concat([base, aug], ignore_index=True)
    df_all["text"] = df_all["text"].astype(str).map(normalize_asr_text)
    df_all["label"] = df_all["label"].astype(str).str.strip()

    df_all = df_all[df_all["text"].str.len() > 0].copy()
    df_all = df_all.drop_duplicates(subset=["text", "label"]).reset_index(drop=True)

    print("\n✅ After augmentation: class counts")
    print(df_all["label"].value_counts())

    # save augmented dataset
    DATASET_OUT.parent.mkdir(parents=True, exist_ok=True)
    df_all.to_csv(DATASET_OUT, index=False, encoding="utf-8")
    print(f"\n✅ Saved augmented dataset: {DATASET_OUT}")

    # train
    X = df_all["text"].values
    y = df_all["label"].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # ✅ Option A: Char n-grams (best for Sinhala short/noisy inputs)
    vectorizer = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(3, 5),
        min_df=1,
        sublinear_tf=True,
    )

    # ✅ balanced helps minority classes and reduces bias
    base_svm = LinearSVC(class_weight="balanced")
    clf = CalibratedClassifierCV(base_svm, method="sigmoid", cv=5)

    Xtr = vectorizer.fit_transform(X_train)
    clf.fit(Xtr, y_train)

    Xte = vectorizer.transform(X_test)
    pred = clf.predict(Xte)

    print("\n✅ Report:")
    print(classification_report(y_test, pred))

    # save model
    PROJECT_ROOT.joinpath("models").mkdir(exist_ok=True)
    joblib.dump(clf, MODEL_OUT)
    joblib.dump(vectorizer, VEC_OUT)
    print(f"\n✅ Saved model: {MODEL_OUT}")
    print(f"✅ Saved vectorizer: {VEC_OUT}")

    # quick confidence checks
    tests = [
        "සාරාංශය",
        "සාරාංශේ පොඩි",
        "සාරාංශය දෙන්න",
        "විස්තරාත්මක සාරාංශය",
        "කොහෙද ඉන්නේ",
        "නවතන්න",
        "කොටස තුනට යන්න",
    ]
    Xt = vectorizer.transform([normalize_asr_text(t) for t in tests])
    proba = clf.predict_proba(Xt)
    classes = list(clf.classes_)

    print("\n✅ Quick confidence check:")
    for i, t in enumerate(tests):
        best = int(proba[i].argmax())
        print(f"- {t} -> {classes[best]} (conf={proba[i][best]:.2f})")


if __name__ == "__main__":
    main()