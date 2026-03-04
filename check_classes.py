import joblib
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_ROOT / "models" / "intent_svm_v2.pkl"

clf = joblib.load(MODEL_PATH)
print("✅ CLASSES:", list(clf.classes_))