# Multimodal Conversational AI for E-commerce (GenAI Final Project, Group 4)

A chatbot that answers product questions from text **and** images, built on the
[Amazon Product Dataset 2020](https://www.kaggle.com/datasets/promptcloud/amazon-product-dataset-2020),
CLIP embeddings, a vector database, an LLM, and a Streamlit UI.

## Status

| Component (from the project spec) | Status |
|---|---|
| 1. Understanding multimodal data: cleaning, attribute selection | **Done** (`mmrag/data.py`, [data report](reports/data_report.md)) |
| 2. Vision-language RAG: CLIP embeddings, vector store, Recall@1/5/10 | **Done** (`mmrag/embed.py`, `index.py`, `retrieve.py`, `evaluate.py`, [eval report](reports/retrieval_eval.md)) |
| 3. LLM integration: zero/few-shot prompts over retrieved context | To do |
| 4. Streamlit UI: text + image upload | To do |
| Report, documentation, response-relevance evaluation | To do |

## Setup

Python 3.11+.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

The dataset is public on Kaggle and downloads without credentials through `kagglehub`.

## Run the pipeline

Run each stage from the repo root. Everything is written to `data/` (git-ignored) and `reports/`.

```bash
python -m mmrag.data       # ~10 s  download CSV, clean, write data/processed/products.parquet
python -m mmrag.images     # ~1 min download 2 photos per product into data/images/ (resumable)
python -m mmrag.index      # ~2 min CLIP-embed text + photos, build Chroma DB in data/chroma/
python -m mmrag.evaluate   # ~2 min Recall@1/5/10 report in reports/retrieval_eval.md
pytest                     # unit tests for cleaning, ranking, fusion
```

Try a search:

```bash
python -m mmrag.retrieve "wooden train set for toddlers"
python -m mmrag.retrieve --image data/images/<some_product_id>_1.jpg
```

From Python (this is the interface the LLM and UI stages should build on):

```python
from mmrag.retrieve import Retriever
hits = Retriever().search(text="star wars lego", image=None, k=5)
hits[0].name, hits[0].doc_text, hits[0].image_path
```

## Code layout

```
mmrag/
  config.py     paths, model name, thresholds
  data.py       stage 1: raw CSV -> cleaned product records + data report
  images.py     stage 2: download/resize product photos
  embed.py      CLIP encoder (text + image -> shared 512-d, L2-normalized space)
  index.py      stage 3: embed catalog, persist .npy + ChromaDB collections
  retrieve.py   query-time Retriever (text and/or image, RRF fusion)
  evaluate.py   stage 4: Recall@k / MRR / category accuracy + attribute ablation
tests/          pytest unit tests
reports/        generated data and evaluation reports (committed)
```

## Design decisions

### Data (component 1)

See [reports/data_report.md](reports/data_report.md) for the numbers.

- **13 of 28 columns are entirely empty** in this dataset, including `Brand Name`, `Asin`,
  `Color`, and `Product Description`. Brand only shows up inside the product title.
- `Technical Details` is mostly Amazon return-policy and shipping boilerplate, with the real
  product description after a `show up to 2 reviews by default` marker. We strip the boilerplate
  and keep the description.
- `About Product` gives the feature bullets once the "Make sure this fits..." line is dropped.
- `Product Specification` has keys with inconsistent spacing (`ProductDimensions:` vs
  `Product Dimensions:`). We normalize them and keep model number, dimensions, weight,
  recommended age, manufacturer, and batteries.
- `Selling Price` includes ranges (`$8.25 - $31.95`), duplicated strings (`$14.99 $ 14 . 99`)
  and non-prices (`Total price:`). We keep the lowest dollar amount.
- Images: about 9.8k `transparent-pixel.jpg` placeholders, plus 177 banner images reused across
  more than 3 products, are removed. Rows with no real photo and duplicate titles are dropped.
- Each product gets two text fields:
  - `clip_text` is short and gets embedded by CLIP. CLIP's text encoder truncates at 77 tokens,
    so it leads with the title.
  - `doc_text` is the full structured description that is passed to the LLM as context.

### Retrieval (component 2)

- **Encoder:** `openai/clip-vit-base-patch32` via Hugging Face `transformers`. Runs on CUDA, MPS
  (Apple Silicon), or CPU.
- **Vector store:** ChromaDB, persisted locally, with two collections keyed by the same product id:
  - `product_text` holds the CLIP text embedding, with `doc_text` stored as the document.
  - `product_image` holds the CLIP image embedding of the primary photo.

  The spec suggests Google Vertex AI Vector Search. We use Chroma so the project runs locally
  for free. `Retriever` is the only code that touches the store, so swapping it out later is
  a contained change.
- **Query:** every query embedding (text, image, or both) is searched against both collections.
  The rankings are merged with **reciprocal rank fusion** because text-to-image and image-to-image
  cosine scores are on different scales.
- **Evaluation:** each query has one correct product, so Recall@k is the share of queries whose
  product shows up in the top k. The "unseen 2nd photo" queries use a product photo that is not
  in the index, which simulates a user upload. The ablation compares which product attributes
  to embed for the text index.

## Baseline results

Results for CLIP ViT-B/32 on 9,893 products. Full table: [reports/retrieval_eval.md](reports/retrieval_eval.md).

| Query -> Index | R@1 | R@5 | R@10 |
|---|---|---|---|
| Product title -> photos | 0.350 | 0.588 | 0.681 |
| Product photo -> text | 0.393 | 0.638 | 0.725 |
| Unseen photo (user upload) -> photos | 0.432 | 0.556 | 0.603 |
| Unseen photo -> RRF(photos, text) | 0.392 | 0.602 | 0.690 |
| Feature sentence, no product name -> RRF(photos, text) | 0.214 | 0.359 | 0.414 |

What the numbers say:

- **Attributes to embed:** title + leaf category is the best text representation. Adding feature
  bullets or the description makes things *worse*, because CLIP truncates at 77 tokens and
  marketing copy pushes out the identifying words. The full detail still reaches the LLM through
  `doc_text`.
- **Fusion:** searching both collections with RRF raises R@5 and R@10 for photo queries. It
  slightly lowers R@1 compared with photo-only search. A weighted RRF is worth trying.
- **Hard case:** describing a product without naming it is difficult for CLIP. This is where LLM
  query rewriting or re-ranking could help.
- **Near-duplicates hold recall down:** the catalog is about two-thirds toys, with many near-identical
  variants. Cat@1 (top-1 is the right *kind* of product) is 0.54-0.57 for the cross-modal tasks.

**Catalog coverage caveat for the demo:** the products in the spec's sample dialogues (Galaxy S21,
Echo Dot, KitchenAid mixer, Fitbit, AirPods) **are not in this dataset**. It is a 10k sample:
66% Toys & Games, then Home & Kitchen, Clothing, and Sports. Demo queries should use products we
actually have, such as LEGO (73), Funko (192), Barbie (58), Hot Wheels (42), and Nerf (22). The LLM
prompt should also say "not in our catalog" rather than answer from its own knowledge.

## Roadmap / next steps

1. **LLM stage** (`mmrag/chat.py`): format the top-k `doc_text` into zero-shot and few-shot prompt
   templates. Use an open-source LLM as the spec asks (Llama-3.1-8B-Instruct or Mixtral through
   Ollama, Groq, or HF Inference). Handle the three interaction types in the spec: text Q&A,
   "identify this image", and "show me a picture of X".
2. **Streamlit app** (`app.py`): chat input, image uploader, and answers rendered with product
   photos and links.
3. **Response evaluation:** a small labeled question set, with LLM-as-judge or human ratings for
   relevance and faithfulness to the retrieved context.
4. **Retrieval improvements to try:** `clip-vit-large-patch14`, indexing all photos per product,
   re-ranking the top-k with the LLM.
