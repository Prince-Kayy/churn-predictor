from huggingface_hub import HfApi

from .config import get_bool_env, get_optional_env, get_required_env
from .package_model import build_bundle
from .paths import BUNDLE_DIR


def publish(repo_id: str, token: str, private: bool, commit_message: str) -> None:
    build_bundle()
    if not BUNDLE_DIR.exists():
        raise FileNotFoundError(f"Bundle directory missing: {BUNDLE_DIR}")

    api = HfApi(token=token)
    api.create_repo(repo_id=repo_id, private=private, exist_ok=True, repo_type="model")
    api.upload_folder(
        folder_path=str(BUNDLE_DIR),
        repo_id=repo_id,
        repo_type="model",
        path_in_repo=".",
        commit_message=commit_message,
    )


def main() -> None:
    repo_id = get_required_env("HF_REPO_ID")
    token = get_required_env("HF_TOKEN")
    private = get_bool_env("HF_REPO_PRIVATE", default=False)
    commit_message = get_optional_env("HF_COMMIT_MESSAGE", default="Upload churn model bundle")
    publish(repo_id=repo_id, token=token, private=private, commit_message=commit_message or "")
    print(f"Uploaded bundle to https://huggingface.co/{repo_id}")


if __name__ == "__main__":
    main()
