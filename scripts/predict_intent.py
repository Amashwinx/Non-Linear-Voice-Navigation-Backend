import re
import joblib
from pathlib import Path

# Always resolve absolute path from script location
BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = BASE_DIR / "models" / "intent_svm.pkl"
VEC_PATH   = BASE_DIR / "models" / "tfidf_vectorizer.pkl"

# Load ONCE (not inside loop)
clf = joblib.load(MODEL_PATH)
vec = joblib.load(VEC_PATH)

def normalize_text(t):
    t = (t or "").strip()
    t = re.sub(r"\s+", " ", t)
    return t

def predict(text):
    x = vec.transform([normalize_text(text)])
    return clf.predict(x)[0]

# Interactive test loop
while True:
    text = input("\n🎙 Sinhala command (type 'exit' to quit): ").strip()

    if text.lower() == "exit":
        break

    intent = predict(text)
    print("➡ Predicted intent:", intent)
