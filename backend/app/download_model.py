import shutil

from huggingface_hub import hf_hub_download

from .config import get_optional_env, get_required_env
from .paths import ARTIFACT_DIR

FILES = [
    "churn_model.joblib",
    "metrics.json",
    "threshold.json",
    "metadata.json",
    "reference_profile.json",
    "bundle_index.json",
]


def download(repo_id: str, revision: str | None = None, token: str | None = None) -> None:
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    for filename in FILES:
        try:
            src = hf_hub_download(
                repo_id=repo_id,
                filename=filename,
                repo_type="model",
                revision=revision,
                token=token,
            )
            dst = ARTIFACT_DIR / filename
            shutil.copy2(src, dst)
            print(f"Downloaded {filename} -> {dst}")
        except Exception as exc:
            print(f"Skipped {filename}: {exc}")


def main() -> None:
    repo_id = get_required_env("HF_REPO_ID")
    revision = get_optional_env("HF_MODEL_REVISION")
    token = get_optional_env("HF_TOKEN")
    download(repo_id=repo_id, revision=revision, token=token)


if __name__ == "__main__":
    main()
