"""Paths and model settings shared by every pipeline stage."""

from pathlib import Path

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

# Public Hugging Face dataset holding data/embeddings (catalog + CLIP vectors). A fresh clone or the
# hosted demo downloads it on first start instead of re-running stages 1-3.
INDEX_DATASET = "stephenjh/genai-final-group4-index"

# Images reused by more than this many products are banners/placeholders, not product photos.
MAX_PRODUCTS_PER_IMAGE = 3
# Images downloaded per product: index 0 is the indexed photo, index 1 is a held-out view for eval.
IMAGES_PER_PRODUCT = 2

# --- LLM stage (mmrag.chat) ---
# Any OpenAI-compatible endpoint works. Defaults to Groq; for local Ollama set
# LLM_BASE_URL=http://localhost:11434/v1 and LLM_MODEL=llama3.1:8b (no key needed).
LLM_BASE_URL = "https://api.groq.com/openai/v1"
LLM_MODEL = "openai/gpt-oss-20b"
LLM_TEMPERATURE = 0.2
# Retrieved products passed to the LLM, and characters of each product's doc_text kept in the prompt
# (keeps prompts inside free-tier token limits).
CHAT_TOP_K = 4
MAX_DOC_CHARS = 900
# Cosine similarity of the best catalog match below which we treat the request as "not in our catalog".
# Text: query text vs the CLIP text index. Image: uploaded photo vs the image index.
# Placeholders until calibrated on the real index:  python -m mmrag.chat --calibrate
TEXT_MATCH_THRESHOLD = 0.7
IMAGE_MATCH_THRESHOLD = 0.658
IMAGE_CONFIDENT_THRESHOLD = 0.88
