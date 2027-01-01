"""Publish the local-mode demo to a Hugging Face Space.

Needs a Hugging Face token with write access in HF_TOKEN, and the Space id in HF_SPACE
(for example "your-user/rag-azure-demo"). The Space is created if it does not exist.

    HF_TOKEN=... HF_SPACE=your-user/rag-azure-demo python scripts/publish_space.py

It uploads only what the demo image needs: demo/space/Dockerfile and README.md at the
Space root, plus pyproject.toml, rag_azure/ and sample_docs/.
"""

from __future__ import annotations

import os
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SPACE_FILES = ROOT / "demo" / "space"


def stage(target: Path) -> None:
    shutil.copy(SPACE_FILES / "Dockerfile", target / "Dockerfile")
    shutil.copy(SPACE_FILES / "README.md", target / "README.md")
    shutil.copy(ROOT / "pyproject.toml", target / "pyproject.toml")
    ignore = shutil.ignore_patterns("__pycache__", "*.pyc")
    shutil.copytree(ROOT / "rag_azure", target / "rag_azure", ignore=ignore)
    shutil.copytree(ROOT / "sample_docs", target / "sample_docs", ignore=ignore)


def main() -> int:
    token = os.environ.get("HF_TOKEN", "").strip()
    space = os.environ.get("HF_SPACE", "").strip()
    if not token or not space:
        print("Set HF_TOKEN and HF_SPACE (for example your-user/rag-azure-demo).", file=sys.stderr)
        return 2
    from huggingface_hub import HfApi

    api = HfApi(token=token)
    api.create_repo(space, repo_type="space", space_sdk="docker", exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        stage(Path(tmp))
        api.upload_folder(
            folder_path=tmp,
            repo_id=space,
            repo_type="space",
            commit_message="Publish the rag-azure local-mode demo",
            delete_patterns=["rag_azure/**", "sample_docs/**"],
        )
    print(f"Published. The Space builds in a few minutes: https://huggingface.co/spaces/{space}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
