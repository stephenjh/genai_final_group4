"""Stage 4: retrieval evaluation (Recall@1/5/10, MRR, category accuracy).

Run:  python -m mmrag.evaluate
Writes reports/retrieval_eval.md and reports/retrieval_eval.json.

Every query has exactly one correct product (the product it was derived from), so Recall@k is the
fraction of queries whose product appears in the top k. Search here is exact (brute-force cosine over
the saved embeddings); a final check confirms the Chroma HNSW index returns the same neighbours.
"""

from __future__ import annotations

import json

import numpy as np

from mmrag import config
from mmrag.data import CLIP_TEXT_VARIANTS, DEFAULT_CLIP_TEXT_VARIANT
from mmrag.embed import get_encoder
from mmrag.index import IMAGE_COLLECTION, get_client, load_catalog
from mmrag.retrieve import rrf

KS = (1, 5, 10)
SEED = 0


def ranks_of_truth(queries: np.ndarray, index: np.ndarray, truth: np.ndarray) -> np.ndarray:
    """0-based rank of each query's true item among all index items (embeddings are L2-normalized)."""
    sims = queries @ index.T
    true_sim = sims[np.arange(len(truth)), truth]
    return (sims > true_sim[:, None]).sum(axis=1)


def fused_ranks(score_mats: list[np.ndarray], truth: np.ndarray, pool: int = 50) -> np.ndarray:
    """Rank of the truth after RRF over several (query x index) similarity matrices, mirroring Retriever.
    Products outside every top-`pool` list get rank `pool * len(score_mats)` (i.e. a miss)."""
    out = np.empty(len(truth), dtype=int)
    for i, t in enumerate(truth):
        rankings = [list(np.argsort(-s[i])[:pool]) for s in score_mats]
        order = [pid for pid, _ in sorted(rrf(rankings).items(), key=lambda kv: -kv[1])]
        out[i] = order.index(t) if t in order else pool * len(score_mats)
    return out


def metrics(ranks: np.ndarray) -> dict:
    row = {f"R@{k}": float((ranks < k).mean()) for k in KS}
    row["MRR"] = float((1.0 / (ranks + 1)).mean())
    row["n"] = int(len(ranks))
    return row


def first_feature(features) -> str:
    return next((f for f in features if len(f) > 20), "")


def run() -> dict:
    products, emb = load_catalog()
    enc = get_encoder()
    rng = np.random.default_rng(SEED)
    all_ids = np.arange(len(products))
    held_ids = all_ids[emb["heldout_mask"]]
    cats = products["leaf_category"].fillna("").to_numpy()

    title_q = enc.encode_text(products["name"].tolist(), progress=True)
    feat_text = products["features"].map(first_feature)
    feat_ids = all_ids[(feat_text != "").to_numpy()]
    feat_q = enc.encode_text(feat_text.iloc[feat_ids].tolist(), progress=True)

    results: dict[str, dict] = {}

    def evaluate(name, q, index, truth):
        sims = q @ index.T
        row = metrics(ranks_of_truth(q, index, truth))
        top1 = sims.argmax(axis=1)
        known = (cats[top1] != "") & (cats[truth] != "")
        row["Cat@1"] = float((cats[top1][known] == cats[truth][known]).mean())
        results[name] = row

    # Cross-modal: what CLIP's shared space buys us
    evaluate("Title -> image index", title_q, emb["image"], all_ids)
    evaluate("Product photo -> text index", emb["image"], emb["text"], all_ids)
    evaluate("Feature sentence -> image index", feat_q, emb["image"], feat_ids)
    # Same-modal
    evaluate("Feature sentence -> text index", feat_q, emb["text"], feat_ids)
    evaluate("Unseen 2nd photo -> image index", emb["heldout_image"], emb["image"], held_ids)
    evaluate("Unseen 2nd photo -> text index", emb["heldout_image"], emb["text"], held_ids)

    # Hybrid: the Retriever's RRF over both collections (sampled; the per-query fusion loop is slow)
    for name, q, ids in [("Unseen 2nd photo", emb["heldout_image"], held_ids), ("Feature sentence", feat_q, feat_ids)]:
        pick = rng.choice(len(ids), size=min(2000, len(ids)), replace=False)
        r = fused_ranks([q[pick] @ emb["image"].T, q[pick] @ emb["text"].T], ids[pick])
        results[f"{name} -> RRF(image, text)"] = metrics(r)

    # Ablation: which product attributes should the text index embed?
    # Query = unseen 2nd photo (a realistic user upload); index = CLIP text of each attribute combination.
    recs = products.to_dict("records")
    ablation = {}
    for variant, build in CLIP_TEXT_VARIANTS.items():
        index = enc.encode_text([build(r) for r in recs], progress=True)
        ablation[variant] = metrics(ranks_of_truth(emb["heldout_image"], index, held_ids))

    # Sanity check: Chroma's approximate HNSW index agrees with exact search
    col = get_client().get_collection(IMAGE_COLLECTION)
    pid = products["product_id"].to_numpy()
    chk = rng.choice(len(held_ids), size=min(200, len(held_ids)), replace=False)
    q = emb["heldout_image"][chk]
    exact = np.argsort(-(q @ emb["image"].T), axis=1)[:, :10]
    approx = col.query(query_embeddings=q.tolist(), n_results=10, include=[])["ids"]
    overlap = float(np.mean([len(set(pid[e]) & set(a)) / 10 for e, a in zip(exact, approx)]))

    return {
        "model": config.CLIP_MODEL,
        "catalog_size": len(products),
        "default_text_variant": DEFAULT_CLIP_TEXT_VARIANT,
        "tasks": results,
        "text_variant_ablation": ablation,
        "chroma_vs_exact_overlap@10": overlap,
    }


def fmt_table(rows: dict[str, dict], cols: list[str]) -> list[str]:
    out = ["| Query -> Index | " + " | ".join(cols) + " |", "|---|" + "---|" * len(cols)]
    for name, row in rows.items():
        cells = [f"{row[c]:.3f}" if isinstance(row.get(c), float) else str(row.get(c, "–")) for c in cols]
        out.append(f"| {name} | " + " | ".join(cells) + " |")
    return out


def write_report(res: dict) -> None:
    lines = [
        "# Retrieval evaluation",
        "",
        "Generated by `python -m mmrag.evaluate`.",
        "",
        f"- Encoder: `{res['model']}`; catalog: {res['catalog_size']:,} products; "
        f"text index variant: `{res['default_text_variant']}`",
        "- Each query has one correct product, so Recall@k = share of queries whose product is in the top k.",
        "- Cat@1 = share of top-1 results in the same leaf category as the query product "
        "(a softer \"was it at least the right kind of thing\" measure).",
        "- \"Unseen 2nd photo\" queries use a product image that is **not** in the index, simulating a user upload.",
        "- \"Feature sentence\" queries use the product's first feature bullet, i.e. a description without the name.",
        "",
        "## Retrieval tasks",
        "",
        *fmt_table(res["tasks"], ["R@1", "R@5", "R@10", "MRR", "Cat@1", "n"]),
        "",
        "## Which attributes to embed? (text-index ablation)",
        "",
        "Query: unseen 2nd photo -> text index built from each attribute combination.",
        "",
        *fmt_table(res["text_variant_ablation"], ["R@1", "R@5", "R@10", "MRR"]),
        "",
        f"Chroma HNSW vs exact search, top-10 overlap on 200 queries: {res['chroma_vs_exact_overlap@10']:.3f}",
        "",
    ]
    (config.REPORTS_DIR / "retrieval_eval.md").write_text("\n".join(lines))
    (config.REPORTS_DIR / "retrieval_eval.json").write_text(json.dumps(res, indent=2))


def main() -> None:
    res = run()
    write_report(res)
    print((config.REPORTS_DIR / "retrieval_eval.md").read_text())


if __name__ == "__main__":
    main()
