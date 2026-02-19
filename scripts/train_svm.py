import re
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.metrics import classification_report, confusion_matrix
import joblib
from pathlib import Path

# -----------------------------
# Paths
# -----------------------------
BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "data" / "commands" / "sinhala_intent_commands_dataset_balanced_50_each.csv"

MODEL_PATH = BASE_DIR / "models" / "intent_svm.pkl"
VEC_PATH = BASE_DIR / "models" / "tfidf_vectorizer.pkl"
# -----------------------------
# Text normalization (Sinhala-friendly)
# -----------------------------
def normalize_text(t: str) -> str:
    t = (t or "").strip()
    t = re.sub(r"\s+", " ", t)
    return t

def main():
    df = pd.read_csv(DATA_PATH)
    df["text"] = df["text"].astype(str).apply(normalize_text)
    df["label"] = df["label"].astype(str)

    # Train/Test split (stratified to keep label balance)
    X_train, X_test, y_train, y_test = train_test_split(
        df["text"], df["label"],
        test_size=0.2,
        random_state=42,
        stratify=df["label"]
    )

    # TF-IDF char n-grams (best for Sinhala variations)
    vectorizer = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(3, 5),
        min_df=1
    )

    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    # Linear SVM
    clf = LinearSVC()
    clf.fit(X_train_vec, y_train)

    # Evaluate
    y_pred = clf.predict(X_test_vec)

    print("\n✅ Classification Report:\n")
    print(classification_report(y_test, y_pred, digits=4))

    print("\n✅ Confusion Matrix:\n")
    print(confusion_matrix(y_test, y_pred))

    # Save
    joblib.dump(clf, MODEL_PATH)
    joblib.dump(vectorizer, VEC_PATH)

    print(f"\n💾 Saved model to: {MODEL_PATH}")
    print(f"💾 Saved vectorizer to: {VEC_PATH}")

if __name__ == "__main__":
    main()
