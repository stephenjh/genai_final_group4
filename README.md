# Multimodal Conversational AI for E-commerce (GenAI Final Project, Group 4)

A chatbot that answers product questions from text **and** images, built on the
[Amazon Product Dataset 2020](https://www.kaggle.com/datasets/promptcloud/amazon-product-dataset-2020),
CLIP embeddings, a vector database, an LLM, and a Streamlit UI.

## Status

| Component (from the project spec) | Status |
|---|---|
| 1. Understanding multimodal data: cleaning, attribute selection | **Done** (`mmrag/data.py`, [data report](reports/data_report.md)) |
| 2. Vision-language RAG: CLIP embeddings, vector store, Recall@1/5/10 | **Done** (`mmrag/embed.py`, `index.py`, `retrieve.py`, `evaluate.py`, [eval report](reports/retrieval_eval.md)) |
| 3. LLM integration: zero/few/multi-shot prompts over retrieved context | **Done** (`mmrag/chat.py`) |
| 4. Streamlit UI: text + image upload | **Done** (`app.py`) |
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
python -m pytest           # unit tests for cleaning, ranking, fusion, chat logic
```

### Chat (LLM stage)

Put an API key in `.env` (git-ignored). The default is Groq's free tier running Llama 3.1 8B:

```bash
echo 'GROQ_API_KEY=gsk_...' > .env
python -m mmrag.chat --calibrate          # once: suggests the "not in catalog" thresholds for config.py
python -m mmrag.chat "What comes in the LEGO Millennium Falcon set?"
python -m mmrag.chat "show me a picture of a hot wheels track"
python -m mmrag.chat --image data/images/<product_id>_1.jpg
python -m mmrag.chat --style zero_shot -v "Compare the Barbie Dreamhouse with the LEGO Friends house"
python -m mmrag.chat                      # interactive, multi-turn
```

### Web app

```bash
python -m streamlit run app.py
```

The app has three tabs:
- **Chat:** text and photo questions (the + in the chat box) with history, badges for request type
  and catalog match, product cards with price and link, a spotlight photo for "show me a picture of
  ..." requests, and an optional "How I found this" trace showing search queries, similarity vs
  threshold and the exact LLM context.
- **Prompt lab:** the same question answered with zero-, few- and multi-shot prompts side by side.
- **How it works:** the pipeline, catalog composition and the Recall@k results.

To run Llama locally with Ollama instead, set `LLM_BASE_URL=http://localhost:11434/v1` and
`LLM_MODEL=llama3.1:8b` in `.env`.

```python
from mmrag.chat import ProductChatbot
bot = ProductChatbot(prompt_style="few_shot")      # zero_shot | few_shot | multi_shot
r = bot.ask("how much is it?", image=None, history=[...])
r.answer, r.products, r.show_images, r.in_catalog
```

Each turn goes through four steps:
1. **Route:** an uploaded photo is treated as *identify*, "show me a picture of X" as *show_image*, and
   everything else as *qa*.
2. **Plan:** the LLM rewrites the message, using the chat history, into 1-3 short search queries. A
   comparison becomes one query per product, and follow-ups like "how much is it?" are resolved to the
   product being discussed.
3. **Retrieve:** a CLIP search runs for each query. The raw cosine similarity of the best match marks it
   as a strong or weak match. RRF scores can't do this, because they only rank items against each other.
4. **Answer:** the LLM answers only from the retrieved entries. Weak matches are presented as "not in
   our catalog" plus alternatives, never as the requested product.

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
  chat.py       stage 5: query planning, not-in-catalog gate, zero/few/multi-shot answers (LLM)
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

1. ~~LLM stage~~ done: `mmrag/chat.py`.
2. ~~Streamlit app~~ done: `app.py`.
3. **Response evaluation:** a small labeled question set, with LLM-as-judge or human ratings for
   relevance and faithfulness to the retrieved context.
4. **Retrieval improvements to try:** `clip-vit-large-patch14`, indexing all photos per product,
   re-ranking the top-k with the LLM.
