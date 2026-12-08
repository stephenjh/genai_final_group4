"""Stage 3: embed every product with CLIP and load the vectors into ChromaDB.

Run:  python -m mmrag.index               # embed everything and build Chroma
      python -m mmrag.index --from-saved  # rebuild Chroma from data/embeddings only
      python -m mmrag.index --publish     # upload data/embeddings to the Hugging Face dataset
Writes data/embeddings/*.npy (used by the evaluation) and a persistent Chroma DB in data/chroma/
with two collections that share product ids:
  - product_text:  CLIP text embedding of `clip_text`; document = full `doc_text` for the LLM
  - product_image: CLIP image embedding of the product's primary photo
"""

from __future__ import annotations

import sys

import chromadb
import numpy as np
import pandas as pd

from mmrag import config
from mmrag.data import load_products
from mmrag.embed import get_encoder

TEXT_COLLECTION = "product_text"
IMAGE_COLLECTION = "product_image"
SAVED_FILES = ("catalog.parquet", "text.npy", "image.npy")  # what the app needs; also in config.INDEX_DATASET


def resolve_images(products: pd.DataFrame) -> pd.DataFrame:
    """Per product: first downloaded image is indexed; the next one (if any) is held out for eval."""
    manifest = pd.read_parquet(config.IMAGE_MANIFEST)
    ok = manifest[manifest["ok"]].sort_values(["product_id", "image_idx"])
    paths = ok.groupby("product_id")["path"].agg(list)
    urls = ok.groupby("product_id")["url"].first()
    out = products.copy()
    out["image_path"] = out["product_id"].map(lambda p: paths.get(p, [None])[0])
    out["image_url"] = out["product_id"].map(urls)
    out["heldout_image_path"] = out["product_id"].map(lambda p: (paths.get(p, []) + [None, None])[1])
    return out[out["image_path"].notna()].reset_index(drop=True)


def embed_catalog(products: pd.DataFrame) -> dict[str, np.ndarray]:
    enc = get_encoder()
    held = products["heldout_image_path"].notna().to_numpy()
    return {
        "text": enc.encode_text(products["clip_text"].tolist(), progress=True),
        "image": enc.encode_images(products["image_path"].tolist(), progress=True),
        "heldout_image": enc.encode_images(products.loc[held, "heldout_image_path"].tolist(), progress=True),
        "heldout_mask": held,
    }


def metadata(row: dict) -> dict:
    return {
        "name": row["name"],
        "main_category": row["main_category"],
        "leaf_category": row["leaf_category"],
        "price": float(row["price"]) if pd.notna(row["price"]) else -1.0,
        "image_path": row["image_path"],
        # the app falls back to the original Amazon URL where the photo isn't on disk (hosted demo)
        "image_url": row.get("image_url") or "",
        "product_url": row["product_url"],
    }


def get_client() -> chromadb.ClientAPI:
    return chromadb.PersistentClient(path=str(config.CHROMA_DIR))


def build_chroma(products: pd.DataFrame, emb: dict[str, np.ndarray], batch: int = 2000) -> None:
    client = get_client()
    for name in (TEXT_COLLECTION, IMAGE_COLLECTION):
        if name in [c.name for c in client.list_collections()]:
            client.delete_collection(name)
    space = {"hnsw:space": "cosine"}
    text_col = client.create_collection(TEXT_COLLECTION, metadata=space)
    image_col = client.create_collection(IMAGE_COLLECTION, metadata=space)
    ids = products["product_id"].tolist()
    metas = [metadata(r) for r in products.to_dict("records")]
    docs = products["doc_text"].tolist()
    for i in range(0, len(ids), batch):
        s = slice(i, i + batch)
        text_col.add(ids=ids[s], embeddings=emb["text"][s], documents=docs[s], metadatas=metas[s])
        image_col.add(ids=ids[s], embeddings=emb["image"][s], metadatas=metas[s])


def load_catalog() -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """Indexed products (row order matches the embedding arrays) plus the saved embeddings."""
    products = pd.read_parquet(config.EMBED_DIR / "catalog.parquet")
    emb = {k: np.load(config.EMBED_DIR / f"{k}.npy") for k in ("text", "image", "heldout_image", "heldout_mask")}
    return products, emb


def build_from_saved() -> None:
    """Rebuild only the Chroma DB from catalog.parquet + saved embeddings (no CLIP, no images).
    Used by the hosted demo, which downloads the embeddings instead of the 700 MB of photos."""
    products = pd.read_parquet(config.EMBED_DIR / "catalog.parquet")
    emb = {k: np.load(config.EMBED_DIR / f"{k}.npy") for k in ("text", "image")}
    build_chroma(products, emb)
    print(f"Rebuilt {config.CHROMA_DIR} for {len(products):,} products from saved embeddings")


def ensure_index() -> None:
    """Make sure the Chroma collections exist. On a fresh clone or the hosted demo, download the
    saved embeddings from config.INDEX_DATASET and build Chroma from them (~1 min, once)."""
    if {TEXT_COLLECTION, IMAGE_COLLECTION} <= {c.name for c in get_client().list_collections()}:
        return
    missing = [f for f in SAVED_FILES if not (config.EMBED_DIR / f).exists()]
    if missing:
        from huggingface_hub import hf_hub_download
        for f in missing:
            hf_hub_download(config.INDEX_DATASET, f, repo_type="dataset", local_dir=config.EMBED_DIR)
    build_from_saved()


def publish_index() -> None:
    """Upload data/embeddings to config.INDEX_DATASET (needs HF_TOKEN with write access)."""
    from dotenv import load_dotenv
    from huggingface_hub import HfApi

    load_dotenv(config.REPO_ROOT / ".env")
    api = HfApi()  # reads HF_TOKEN from the environment
    api.create_repo(config.INDEX_DATASET, repo_type="dataset", exist_ok=True)
    for f in SAVED_FILES:
        api.upload_file(path_or_fileobj=config.EMBED_DIR / f, path_in_repo=f,
                        repo_id=config.INDEX_DATASET, repo_type="dataset")
    print(f"Published {', '.join(SAVED_FILES)} to https://huggingface.co/datasets/{config.INDEX_DATASET}")


def main() -> None:
    if "--from-saved" in sys.argv[1:]:
        build_from_saved()
        return
    if "--publish" in sys.argv[1:]:
        publish_index()
        return
    products = resolve_images(load_products())
    print(f"Embedding {len(products):,} products with {config.CLIP_MODEL}")
    emb = embed_catalog(products)
    config.EMBED_DIR.mkdir(parents=True, exist_ok=True)
    products.to_parquet(config.EMBED_DIR / "catalog.parquet", index=False)
    for k, v in emb.items():
        np.save(config.EMBED_DIR / f"{k}.npy", v)
    build_chroma(products, emb)
    print(f"Indexed {len(products):,} products into {config.CHROMA_DIR} "
          f"({int(emb['heldout_mask'].sum()):,} have a held-out second image for eval)")


if __name__ == "__main__":
    main()
