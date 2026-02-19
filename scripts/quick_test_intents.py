import joblib, re
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
clf = joblib.load(BASE_DIR / "models" / "intent_svm.pkl")
vec = joblib.load(BASE_DIR / "models" / "tfidf_vectorizer.pkl")

def norm(t):
    return re.sub(r"\s+", " ", (t or "").strip())

tests = [
    ("අපි ඉස්සරහට යමු නේ", "NEXT"),
    ("ආපහු කලින් එකට යන්නකෝ", "PREV"),
    ("මේක ටිකක් ආයෙත් කියවන්න", "REPEAT"),
    ("මම කලින් හිටපු තැනටම යමු", "GO_BACK_HISTORY"),
    ("ඔයා උත්තර දුන්න කොටසට ආපහු යන්න", "GO_BACK_TO_ANSWER"),
    ("නිගමනය ගැන තියන තැනට යන්න", "GO_TO_TOPIC"),
    ("මෙම ලේඛනය කෙටියෙන් සාරාංශ කරන්න", "SUMMARIZE_DOC_SHORT"),
    ("මේ කොටස ටිකක් විස්තරෙන් සාරාංශ කරන්න", "SUMMARIZE_MEDIUM"),
    ("මාතෘකා ටික පෙන්වන්න", "SECTIONS"),
    ("AI හොයන්න", "SEARCH"),
]

print("\n---- Manual Unseen Tests ----")
for text, expected in tests:
    pred = clf.predict(vec.transform([norm(text)]))[0]
    ok = "✅" if pred == expected else "❌"
    print(f"{ok}  '{text}'  ->  {pred} (expected {expected})")
