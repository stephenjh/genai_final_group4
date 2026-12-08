"""Publish the Streamlit app to a Hugging Face Space (Docker SDK, free CPU tier).

Needs in .env (or the environment):
    HF_TOKEN=hf_...        a Hugging Face token with write access
    GROQ_API_KEY=gsk_...   stored as a Space secret, never uploaded as a file

Run after `python -m mmrag.index`:
    python deploy/push_space.py                    # creates/updates <your-user>/multimodal-shopping-assistant
    python deploy/push_space.py --space org/name

The Space gets the code, the reports, and data/embeddings (catalog + text/image vectors, ~55 MB).
It rebuilds Chroma from those at image build time and shows photos from their original Amazon URLs,
so the 700 MB of downloaded images and the Chroma files are not uploaded.
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
FILES = ["app.py", "requirements.txt"]
DIRS = ["mmrag", "reports"]
EMBEDDINGS = ["catalog.parquet", "text.npy", "image.npy"]
DEFAULT_NAME = "multimodal-shopping-assistant"


def stage(dst: Path) -> None:
    for f in FILES:
        shutil.copy2(REPO / f, dst / f)
    for d in DIRS:
        shutil.copytree(REPO / d, dst / d, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    emb = dst / "data" / "embeddings"
    emb.mkdir(parents=True)
    for f in EMBEDDINGS:
        src = REPO / "data" / "embeddings" / f
        if not src.exists():
            sys.exit(f"missing {src}; run `python -m mmrag.index` first")
        shutil.copy2(src, emb / f)
    for f in ("Dockerfile", "README.md"):
        shutil.copy2(REPO / "deploy" / "hf_space" / f, dst / f)


def main() -> None:
    from dotenv import load_dotenv
    from huggingface_hub import HfApi

    load_dotenv(REPO / ".env")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--space", help="owner/name (default: <token owner>/" + DEFAULT_NAME + ")")
    ap.add_argument("--private", action="store_true")
    args = ap.parse_args()

    token, groq = os.getenv("HF_TOKEN"), os.getenv("GROQ_API_KEY")
    if not token or not groq:
        sys.exit("set HF_TOKEN and GROQ_API_KEY in .env")
    api = HfApi(token=token)
    space = args.space or f"{api.whoami()['name']}/{DEFAULT_NAME}"

    api.create_repo(space, repo_type="space", space_sdk="docker", private=args.private, exist_ok=True)
    api.add_space_secret(space, "GROQ_API_KEY", groq)
    with tempfile.TemporaryDirectory() as tmp:
        stage(Path(tmp))
        api.upload_folder(repo_id=space, repo_type="space", folder_path=tmp,
                          commit_message="Deploy from genai_final_group4",
                          delete_patterns=["*"])  # mirror the staged files exactly
    print(f"Pushed. Build logs and app: https://huggingface.co/spaces/{space}")


if __name__ == "__main__":
    main()
