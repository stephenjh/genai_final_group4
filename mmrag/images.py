"""Stage 2: download product images to a local cache.

Run:  python -m mmrag.images
Writes data/images/<product_id>_<idx>.jpg and data/processed/image_manifest.parquet.
Re-running skips files already on disk.
"""

from __future__ import annotations

import io
import threading
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import requests
from PIL import Image
from tqdm import tqdm

from mmrag import config
from mmrag.data import load_products

MAX_SIDE = 512  # CLIP sees 224px; keep a little headroom for display in the UI.
HEADERS = {"User-Agent": "Mozilla/5.0 (course project image fetcher)"}
_local = threading.local()


def session() -> requests.Session:
    # One keep-alive session per worker thread; a fresh TLS handshake per image is the bottleneck otherwise.
    if not hasattr(_local, "session"):
        _local.session = requests.Session()
        _local.session.headers.update(HEADERS)
    return _local.session


def image_path(product_id: str, idx: int):
    return config.IMAGE_DIR / f"{product_id}_{idx}.jpg"


def fetch(job: tuple[str, int, str]) -> dict:
    product_id, idx, url = job
    path = image_path(product_id, idx)
    result = {"product_id": product_id, "image_idx": idx, "url": url, "path": str(path), "ok": True, "error": ""}
    if path.exists():
        return result
    try:
        resp = session().get(url, timeout=20)
        resp.raise_for_status()
        img = Image.open(io.BytesIO(resp.content)).convert("RGB")
        img.thumbnail((MAX_SIDE, MAX_SIDE))
        tmp = path.with_suffix(".part")
        img.save(tmp, "JPEG", quality=90)
        tmp.replace(path)  # atomic, so an interrupted run never leaves a truncated .jpg behind
    except Exception as exc:  # network errors and corrupt files both just mark the image unusable
        result.update(ok=False, error=f"{type(exc).__name__}: {exc}"[:200])
    return result


def main(workers: int = 32) -> None:
    products = load_products()
    config.IMAGE_DIR.mkdir(parents=True, exist_ok=True)
    jobs = [
        (pid, idx, url)
        for pid, urls in zip(products["product_id"], products["image_urls"])
        for idx, url in enumerate(urls[: config.IMAGES_PER_PRODUCT])
    ]
    with ThreadPoolExecutor(workers) as pool:
        rows = list(tqdm(pool.map(fetch, jobs), total=len(jobs), desc="images"))
    manifest = pd.DataFrame(rows)
    manifest.to_parquet(config.IMAGE_MANIFEST, index=False)
    failed = manifest[~manifest["ok"]]
    print(f"{manifest['ok'].sum():,}/{len(manifest):,} images available; {len(failed):,} failed")
    if len(failed):
        print(failed["error"].str.split(":").str[0].value_counts().to_string())


if __name__ == "__main__":
    main()
