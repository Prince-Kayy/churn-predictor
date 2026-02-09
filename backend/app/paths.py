from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ARTIFACT_DIR = ROOT / "artifacts"
DATA_DIR = ROOT / "data"

MODEL_PATH = ARTIFACT_DIR / "churn_model.joblib"
METRICS_PATH = ARTIFACT_DIR / "metrics.json"
THRESHOLD_PATH = ARTIFACT_DIR / "threshold.json"
METADATA_PATH = ARTIFACT_DIR / "metadata.json"
REFERENCE_PROFILE_PATH = ARTIFACT_DIR / "reference_profile.json"

DATA_PATH = DATA_DIR / "WA_Fn-UseC_-Telco-Customer-Churn.csv"

BUNDLE_DIR = ARTIFACT_DIR / "model_bundle"
BUNDLE_ZIP_PATH = ARTIFACT_DIR / "model_bundle.zip"
