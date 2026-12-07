"""Paths and model settings shared by every pipeline stage."""

import os
from pathlib import Path

from dotenv import load_dotenv

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
IMAGE_DIR = DATA_DIR / "images"
EMBED_DIR = DATA_DIR / "embeddings"
CHROMA_DIR = DATA_DIR / "chroma"
REPORTS_DIR = REPO_ROOT / "reports"

KAGGLE_DATASET = "promptcloud/amazon-product-dataset-2020"
RAW_CSV_NAME = "marketing_sample_for_amazon_com-ecommerce__20200101_20200131__10k_data.csv"

PRODUCTS_PARQUET = PROCESSED_DIR / "products.parquet"
IMAGE_MANIFEST = PROCESSED_DIR / "image_manifest.parquet"

CLIP_MODEL = "openai/clip-vit-base-patch32"

# Images reused by more than this many products are banners/placeholders, not product photos.
MAX_PRODUCTS_PER_IMAGE = 3
# Images downloaded per product: index 0 is the indexed photo, index 1 is a held-out view for eval.
IMAGES_PER_PRODUCT = 2

# --- LLM (stage 5) ---
# Any OpenAI-compatible chat endpoint works. Defaults target a local Ollama server running Llama 3.1;
# override in a repo-root .env (see .env.example) to use Groq or another host.
load_dotenv(REPO_ROOT / ".env")
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "http://localhost:11434/v1")
LLM_MODEL = os.getenv("LLM_MODEL", "llama3.1:8b")
LLM_API_KEY = os.getenv("LLM_API_KEY", "ollama")  # Ollama ignores the key but the client requires one
LLM_TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0.2"))
LLM_MAX_TOKENS = int(os.getenv("LLM_MAX_TOKENS", "400"))
