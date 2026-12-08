"""Query-time retrieval over the Chroma collections built by mmrag.index.

The LLM and Streamlit stages should only need `Retriever.search(...)`.

    python -m mmrag.retrieve "lego star wars set"
    python -m mmrag.retrieve --image path/to/photo.jpg
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

from PIL import Image

from mmrag import config
from mmrag.embed import get_encoder
from mmrag.index import IMAGE_COLLECTION, TEXT_COLLECTION, get_client

RRF_K = 60  # standard reciprocal-rank-fusion constant


@dataclass
class Hit:
    product_id: str
    score: float
    name: str
    main_category: str
    leaf_category: str
    price: float | None
    image_path: str
    product_url: str
    doc_text: str
    image_url: str = ""


def rrf(rankings: list[list[str]], k: int = RRF_K) -> dict[str, float]:
    """Fuse ranked id lists. Cosine scores from text-vs-image and image-vs-image search live on
    different scales, so we fuse by rank instead of by raw similarity."""
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, pid in enumerate(ranking):
            scores[pid] = scores.get(pid, 0.0) + 1.0 / (k + rank + 1)
    return scores


class Retriever:
    def __init__(self):
        client = get_client()
        self.text_col = client.get_collection(TEXT_COLLECTION)
        self.image_col = client.get_collection(IMAGE_COLLECTION)
        self.encoder = get_encoder()

    def search(
        self, text: str | None = None, image: Image.Image | str | None = None, k: int = 5, pool: int = 50
    ) -> list[Hit]:
        """Search with text, an image, or both. Every query embedding is searched against both the
        text and image collections and the rankings are fused with RRF."""
        queries = []
        if text:
            queries.append(self.encoder.encode_text([text])[0])
        if image is not None:
            queries.append(self.encoder.encode_images([image])[0])
        if not queries:
            raise ValueError("search() needs text, image, or both")

        rankings = []
        for q in queries:
            for col in (self.text_col, self.image_col):
                res = col.query(query_embeddings=[q.tolist()], n_results=pool, include=[])
                rankings.append(res["ids"][0])
        fused = sorted(rrf(rankings).items(), key=lambda kv: -kv[1])[:k]
        ids = [pid for pid, _ in fused]
        got = self.text_col.get(ids=ids, include=["documents", "metadatas"])
        by_id = {pid: (doc, meta) for pid, doc, meta in zip(got["ids"], got["documents"], got["metadatas"])}
        hits = []
        for pid, score in fused:
            doc, meta = by_id[pid]
            hits.append(Hit(
                product_id=pid,
                score=score,
                name=meta["name"],
                main_category=meta["main_category"],
                leaf_category=meta["leaf_category"],
                price=meta["price"] if meta["price"] >= 0 else None,
                # paths are stored absolute at index time; re-anchor them so a moved or copied repo works
                image_path=str(config.IMAGE_DIR / Path(meta["image_path"]).name) if meta["image_path"] else "",
                product_url=meta["product_url"],
                doc_text=doc,
                image_url=meta.get("image_url", ""),
            ))
        return hits


def main() -> None:
    ap = argparse.ArgumentParser(description="Search the product index with text and/or an image.")
    ap.add_argument("text", nargs="?", help="text query")
    ap.add_argument("--image", help="path to a query image")
    ap.add_argument("-k", type=int, default=5)
    args = ap.parse_args()
    for i, h in enumerate(Retriever().search(text=args.text, image=args.image, k=args.k), 1):
        price = f"${h.price:.2f}" if h.price is not None else "n/a"
        print(f"{i}. {h.name}  [{h.leaf_category or h.main_category or 'uncategorized'}, {price}]  rrf={h.score:.4f}")


if __name__ == "__main__":
    main()
