# Multimodal Conversational AI for E-commerce

A chatbot that answers product questions from text **and** images, built on the
[Amazon Product Dataset 2020](https://www.kaggle.com/datasets/promptcloud/amazon-product-dataset-2020),
CLIP embeddings, a vector database, an LLM, and a Streamlit UI.

**Live demo: <https://genaifinalgroup4-cpsyxytkxhkeyevqcqegse.streamlit.app/>** (Streamlit Community
Cloud; see [Deployment](#deployment)). No setup needed. The catalog is mostly toys, so try LEGO, Funko, Barbie or Hot Wheels, or attach a product photo with the
**+** in the chat box.

## Pipeline

Each stage reads the previous stage's output. Data files go to `data/` (git-ignored); reports are committed.

```mermaid
flowchart LR
    A[Amazon CSV] --> B[1 Clean] --> C[2 Photos] --> D[3 CLIP index]
    D --> E[4 Retrieval eval]
    D --> F[5 Chat: plan, retrieve, answer]
    F --> G[6 Chat eval]
    F --> H[Streamlit app]
```

| # | Stage | Code | Output | Report |
|---|---|---|---|---|
| 1 | Clean the raw CSV and choose product attributes | [`mmrag/data.py`](mmrag/data.py) | `data/processed/products.parquet` | [data_report.md](reports/data_report.md) |
| 2 | Download two photos per product | [`mmrag/images.py`](mmrag/images.py) | `data/images/`, `image_manifest.parquet` | |
| 3 | Embed text and photos with CLIP; build ChromaDB | [`mmrag/embed.py`](mmrag/embed.py), [`mmrag/index.py`](mmrag/index.py) | `data/embeddings/`, `data/chroma/` | |
| 4 | Search (text and/or photo, RRF fusion) and Recall@1/5/10 | [`mmrag/retrieve.py`](mmrag/retrieve.py), [`mmrag/evaluate.py`](mmrag/evaluate.py) | | [retrieval_eval.md](reports/retrieval_eval.md) |
| 5 | LLM chat: query planning, not-in-catalog gate, zero/few/multi-shot prompts | [`mmrag/chat.py`](mmrag/chat.py) | | |
| 6 | Answer evaluation per prompt style (automatic checks + LLM judge) | [`mmrag/eval_chat.py`](mmrag/eval_chat.py) | `reports/chat_eval_runs.jsonl` | [chat_eval.md](reports/chat_eval.md) |
| UI | Streamlit app: Chat, Prompt lab, How it works | [`app.py`](app.py) | | |
| Deploy | Streamlit Community Cloud; index downloaded from a Hugging Face dataset | [`mmrag/index.py`](mmrag/index.py) `ensure_index` | | |

Shared settings (paths, model names, thresholds) are in [`mmrag/config.py`](mmrag/config.py). Unit tests
are in [`tests/`](tests/). The research report is shared separately.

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

### Search only (no LLM)


```bash
python -m mmrag.retrieve "wooden train set for toddlers"
python -m mmrag.retrieve --image data/images/<some_product_id>_1.jpg
```

From Python, this is the interface the chat stage builds on:

```python
from mmrag.retrieve import Retriever
hits = Retriever().search(text="star wars lego", image=None, k=5)
hits[0].name, hits[0].doc_text, hits[0].image_path
```

### Chat (LLM stage)

The answering model is **gpt-oss-20b**, an open-weight model (Apache 2.0), served through Groq's
OpenAI-compatible API. Put your key in `.env` (git-ignored; `.env.example` lists every option):

```bash
echo 'GROQ_API_KEY=gsk_...' > .env
python -m mmrag.chat --calibrate          # optional: re-derives the thresholds in config.py from your index
python -m mmrag.chat "What comes in the LEGO Millennium Falcon set?"
python -m mmrag.chat "show me a picture of a hot wheels track"
python -m mmrag.chat --image data/images/<product_id>_1.jpg
python -m mmrag.chat --style zero_shot -v "Compare the Barbie Dreamhouse with the LEGO Friends house"
python -m mmrag.chat                      # interactive, multi-turn
```

### Response evaluation

```bash
python -m mmrag.eval_chat                          # 31 cases x 3 prompt styles; cached answers are reused
python -m mmrag.eval_chat --styles few_shot --n 1  # quick smoke run: 1 case per question type
python -m mmrag.eval_chat --report-only            # rebuild the report from cached answers
```

The 31 test cases in `reports/chat_eval_cases.json` were generated once from real catalog products, so the
expected product and price are known.
The case types are product details, price, a follow-up ("how much is it?"), a comparison, "show me a
picture", an unseen product photo, and out-of-catalog products. Each case is scored in two ways:
- **Automatic checks:** retrieval hit, exact price, the right picture shown, photo top-1, and
  confident-but-wrong photo claims.
- **LLM judge:** `gpt-oss-120b`, a different and larger model than the one answering. It scores
  relevance and faithfulness to the retrieved listings (1-5) and whether the bot declined.

Results go to `reports/chat_eval.md`, `.json` and `.png`. The chart also appears in the app's
How it works tab. Answers are cached in `reports/chat_eval_runs.jsonl`, tagged with a hash of the prompts
and thresholds: a rerun skips answers made with the same prompts, so a run stopped by Groq's daily token
limit resumes where it stopped, and changing a prompt re-runs everything. Query planning is shared
across prompt styles, so retrieval is identical and only the answer prompt differs.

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

**Switching models:** any OpenAI-compatible endpoint works; set `LLM_MODEL` / `LLM_BASE_URL` in `.env`.
For Llama 3.1 8B locally with Ollama: `LLM_BASE_URL=http://localhost:11434/v1`, `LLM_MODEL=llama3.1:8b`.
Groq retired its Llama chat models on our account, which is why the default is gpt-oss-20b.

**Rate limits:** Groq's free tier allows about 200k tokens per model over a rolling 24 hours. A full
evaluation run (93 answers) uses roughly that much, so on a free key it can't share a day with a live
demo; point `.env` at a second key or at Ollama, or use a paid key (our demo key is on Groq's Dev tier,
where the whole run costs a few cents).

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
   our catalog" plus alternatives, never as the requested product. The threshold is deliberately loose,
   so the LLM is the second check: if its answer declines ("we don't carry ..."), the app shows "Not in
   our catalog" even when the threshold passed. For picture requests the LLM must name an entry of the
   same brand and kind of item; the app shows that entry's photo, or none.

## Deployment

The live demo runs on Streamlit Community Cloud (free) straight from this repo's `main` branch, and
redeploys on every push.

- **Index:** `data/` is git-ignored, so the saved CLIP embeddings and catalog (about 55 MB) live in a
  public Hugging Face dataset, [`stephenjh/genai-final-group4-index`](https://huggingface.co/datasets/stephenjh/genai-final-group4-index).
  On first start the app downloads them and builds Chroma (`mmrag.index.ensure_index`, about 20 s).
  This also means a fresh clone can run `streamlit run app.py` without stages 1-3.
- **Photos:** where a photo isn't on disk, the app shows the product's original Amazon image URL, so the
  700 MB of downloaded photos are never uploaded.
- **Torch:** `requirements.txt` pins the CPU-only torch build on Linux; the default wheel pulls in about
  3 GB of CUDA libraries the host can't use.
- **Groq key:** set as `GROQ_API_KEY` in the app's Secrets on Streamlit Cloud. Everyone using the demo
  shares that key's limits. Ours is on Groq's paid Dev tier (about $0.001 per chat turn), because the
  free tier's ~200k tokens per rolling 24 hours ran out during evaluation.

After re-running `python -m mmrag.index`, publish the new index (needs `HF_TOKEN` with write access in `.env`):

```bash
python -m mmrag.index --publish
```

To set up the app from scratch: on [share.streamlit.io](https://share.streamlit.io), create an app from
`stephenjh/genai_final_group4`, branch `main`, main file `app.py`; under Advanced settings pick Python
3.12 and paste `GROQ_API_KEY = "gsk_..."` into Secrets.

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

Results for CLIP ViT-B/32 on 9,892 products. Full table: [reports/retrieval_eval.md](reports/retrieval_eval.md).

| Query -> Index | R@1 | R@5 | R@10 |
|---|---|---|---|
| Product title -> photos | 0.350 | 0.588 | 0.681 |
| Product photo -> text | 0.393 | 0.638 | 0.725 |
| Unseen photo (user upload) -> photos | 0.432 | 0.556 | 0.603 |
| Unseen photo -> RRF(photos, text) | 0.391 | 0.606 | 0.691 |
| Feature sentence, no product name -> RRF(photos, text) | 0.211 | 0.350 | 0.410 |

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

## Not-in-catalog and photo-confidence thresholds

Calibrated with `python -m mmrag.chat --calibrate` and set in `mmrag/config.py`:

| Setting | Value | Why |
|---|---|---|
| `TEXT_MATCH_THRESHOLD` | 0.70 | In- and out-of-catalog text queries overlap between ~0.70 and 0.78; the best cut-off (0.732) separates them 85% of the time. Set slightly lower so real products are rarely refused; the LLM is told to decline mismatched listings. |
| `IMAGE_MATCH_THRESHOLD` | 0.658 | Keeps 95% of real uploads (unseen photos of catalog products). |
| `IMAGE_CONFIDENT_THRESHOLD` | 0.88 | An unseen photo's top match is right 44% of the time overall but 80% above 0.88. Between the two photo thresholds the bot says "this could be..." instead of naming the product. |

## Response evaluation results

`python -m mmrag.eval_chat`: 31 generated questions per prompting technique, judged by gpt-oss-120b.
Full tables and failures: [reports/chat_eval.md](reports/chat_eval.md).

| Metric | Zero-shot | Few-shot | Multi-shot |
|---|---|---|---|
| Relevance (1-5) | 4.48 | **4.84** | 4.42 |
| Faithfulness (1-5) | 4.65 | **5.00** | 4.61 |
| Right product reached the LLM | 64% | 64% | 64% |
| Exact price in the answer | 88% | 88% | 88% |
| Picture request showed the right photo | 2 of 4 | 2 of 4 | 2 of 4 |
| Uploaded photo matched first try | 2 of 5 | 2 of 5 | 2 of 5 |
| Correct decline (not in catalog) | 6 of 6 | 6 of 6 | 6 of 6 |
| Wrong decline (in catalog, text questions) | 10% | **5%** | 20% |
| Avg seconds per question | 10.1 | 9.8 | n/a* |

\* Multi-shot's last 12 answers ran after we moved the key to Groq's faster paid tier (about 0.4 s
each instead of about 10 s), so its timing isn't comparable.

- **Few-shot is the best default:** higher relevance and faithfulness than zero-shot, and half the wrong
  declines. Its two worked examples (an answer and a polite decline) are enough to set the format.
- **More examples made it worse:** multi-shot's five examples scored no better than zero-shot and
  wrongly said "we don't carry it" for 4 of 20 in-catalog questions (few-shot: 1). Comparisons
  suffered most (3.0 relevance vs 4.2): when one of two products was a weak match, it declined the whole
  question instead of answering for the product it found. Its extra decline and missing-detail
  examples seem to tip the model toward refusing.
- **Retrieval sets the ceiling:** the right product reached the LLM for 64% of questions, identically
  across prompt styles. The misses are near-duplicate listings (a costume in two variants) and
  shortened product names; keyword search on titles is the obvious next step.
- **Changes since the first evaluation run** (which scored 25% on pictures and 83% on declines):
  pictures now show the listing the answer names instead of the top search result; the LLM must match
  brand and kind of item before showing a picture ("Michelin car tires" no longer shows a toy tire
  pile); answers no longer claim items are "in stock"; and the judge is told that a correct "we don't
  carry it" is a complete answer and that the app, not the text, shows the picture.
- **Remaining failure worth knowing:** an unseen photo of a Rurisen figure is confidently matched to a
  different anime figure (photo top-1 is 2 of 5). The LLM can't see the photo, so it can't catch this.

## Roadmap / next steps

1. **Vision-language verification** for photo uploads (e.g. Qwen2.5-VL describes the photo; the
   description becomes a second search and the model checks the top match).
2. **Stronger encoder:** `clip-vit-large-patch14`, re-evaluated with `mmrag.evaluate`.
3. **Index all photos per product**, not just the first.
4. **Hybrid search:** BM25 over titles and model numbers fused with CLIP by RRF.
5. **Re-rank** the top 10 with the LLM or a cross-encoder.
6. **Bigger evaluation** with human ratings and out-of-catalog photos.
