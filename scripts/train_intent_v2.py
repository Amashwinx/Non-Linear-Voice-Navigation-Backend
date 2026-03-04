import pandas as pd
import joblib
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import classification_report

DATA = Path(r"data\commands\sinhala_intent_commands_dataset_v2.csv")
OUT_MODEL = Path(r"models\intent_svm_v2.pkl")
OUT_VEC = Path(r"models\tfidf_vectorizer_v2.pkl")

df = pd.read_csv(DATA)
df.columns = [c.strip().lower() for c in df.columns]

# ensure intent col
if "intent" not in df.columns and "label" in df.columns:
    df = df.rename(columns={"label": "intent"})

df["text"] = df["text"].astype(str).str.strip()
df["intent"] = df["intent"].astype(str).str.strip()
df = df[df["text"].str.len() > 0].copy()

X = df["text"].tolist()
y = df["intent"].tolist()

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5))

base = LinearSVC()
clf = CalibratedClassifierCV(base, method="sigmoid", cv=3)  # predict_proba available

pipe = Pipeline([("vec", vec), ("clf", clf)])
pipe.fit(X_train, y_train)

pred = pipe.predict(X_test)
print(classification_report(y_test, pred, digits=3))

joblib.dump(pipe.named_steps["clf"], OUT_MODEL)
joblib.dump(pipe.named_steps["vec"], OUT_VEC)

print("✅ Saved:", OUT_MODEL)
print("✅ Saved:", OUT_VEC)
print("Classes:", pipe.named_steps["clf"].classes_)