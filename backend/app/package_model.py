import json
import shutil
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from .paths import (
    BUNDLE_DIR,
    BUNDLE_ZIP_PATH,
    METADATA_PATH,
    METRICS_PATH,
    MODEL_PATH,
    REFERENCE_PROFILE_PATH,
    THRESHOLD_PATH,
)
from .train import build_metadata, build_reference_profile, load_dataset, preprocess


def ensure_artifacts_exist() -> None:
    required = [MODEL_PATH, METRICS_PATH, THRESHOLD_PATH]
    missing = [path for path in required if not path.exists()]
    if missing:
        missing_list = "\n".join(str(path) for path in missing)
        raise FileNotFoundError(
            "Missing artifacts. Run `python -m app.train` first.\n"
            f"Missing:\n{missing_list}"
        )
    if not METADATA_PATH.exists():
        METADATA_PATH.write_text(json.dumps(build_metadata(), indent=2), encoding="utf-8")
    if not REFERENCE_PROFILE_PATH.exists():
        df = load_dataset()
        x, _ = preprocess(df)
        REFERENCE_PROFILE_PATH.write_text(
            json.dumps(build_reference_profile(x), indent=2), encoding="utf-8"
        )


def build_bundle() -> None:
    ensure_artifacts_exist()

    if BUNDLE_DIR.exists():
        shutil.rmtree(BUNDLE_DIR)
    BUNDLE_DIR.mkdir(parents=True, exist_ok=True)

    for src in [MODEL_PATH, METRICS_PATH, THRESHOLD_PATH, METADATA_PATH, REFERENCE_PROFILE_PATH]:
        shutil.copy2(src, BUNDLE_DIR / src.name)

    # Keep bundle index lightweight for consumers.
    metadata = json.loads((BUNDLE_DIR / "metadata.json").read_text(encoding="utf-8"))
    index = {
        "model_name": metadata.get("model_name"),
        "model_version": metadata.get("model_version"),
        "feature_columns": metadata.get("feature_columns", []),
        "files": [
            "churn_model.joblib",
            "metrics.json",
            "threshold.json",
            "metadata.json",
            "reference_profile.json",
        ],
    }
    (BUNDLE_DIR / "bundle_index.json").write_text(json.dumps(index, indent=2), encoding="utf-8")

    if BUNDLE_ZIP_PATH.exists():
        BUNDLE_ZIP_PATH.unlink()

    with ZipFile(BUNDLE_ZIP_PATH, "w", compression=ZIP_DEFLATED) as zf:
        for path in BUNDLE_DIR.iterdir():
            zf.write(path, arcname=path.name)


def main() -> None:
    build_bundle()
    print(f"Model bundle directory: {BUNDLE_DIR}")
    print(f"Model bundle zip: {BUNDLE_ZIP_PATH}")


if __name__ == "__main__":
    main()
