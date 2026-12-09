"""Stage 5: conversational answers over retrieved products (the "G" in RAG).

    python -m mmrag.chat "What comes in the LEGO Millennium Falcon set?"
    python -m mmrag.chat --image data/images/<product_id>_1.jpg "What is this and how do I use it?"
    python -m mmrag.chat "show me a picture of a hot wheels track"
    python -m mmrag.chat                      # interactive multi-turn session
    python -m mmrag.chat --style zero_shot    # zero_shot | few_shot | multi_shot
    python -m mmrag.chat --calibrate          # pick the not-in-catalog similarity thresholds

The Streamlit app should only need:

    bot = ProductChatbot(prompt_style="few_shot")
    resp = bot.ask("compare these two", image=None, history=[{"role": "user", "content": ...}, ...])
    resp.answer, resp.products, resp.show_images, resp.in_catalog

Flow for one turn:
  1. route    - uploaded image -> "identify"; "show me a picture of X" -> "show_image"; else "qa"
  2. plan     - LLM rewrites the message (plus chat history) into 1-3 short catalog search queries, one
                per product mentioned, so follow-ups ("how much is it?") and comparisons retrieve well
  3. retrieve - CLIP search per query; the best raw cosine similarity decides strong vs weak match
  4. answer   - LLM answers only from the retrieved catalog entries, with a zero/few/multi-shot prompt
"""

from __future__ import annotations

import argparse
import json
import os
import re
from dataclasses import dataclass, field
from typing import Any, Protocol

from mmrag import config

PROMPT_STYLES = ("zero_shot", "few_shot", "multi_shot")
INTENTS = ("qa", "identify", "show_image")
HISTORY_TURNS = 3  # past user/assistant exchanges kept in the prompts

_SHOW_IMAGE_RE = re.compile(
    r"\b(show|see|display|send|give|find)\b.{0,40}\b(picture|photo|image|pic|pics|photos|images|pictures)\b"
    r"|\bwhat does\b.{0,60}\blook like\b",
    re.IGNORECASE,
)


# --------------------------------------------------------------------------------------------------
# Interfaces (real implementations below; tests swap in fakes)
# --------------------------------------------------------------------------------------------------

class SearchBackend(Protocol):
    def search(self, text: str | None, image: Any, k: int) -> list: ...
    def best_similarity(self, text: str | None, image: Any) -> float: ...


class ChatModel(Protocol):
    def complete(self, messages: list[dict], max_tokens: int = 400, json_mode: bool = False) -> str: ...


class CatalogSearch:
    """Wraps mmrag.retrieve.Retriever and adds the raw cosine similarity of the best match.
    RRF scores only say how items rank against each other, so they can't tell us whether the product
    exists at all; the raw cosine to the nearest catalog item can."""

    def __init__(self, retriever=None):
        if retriever is None:
            from mmrag.retrieve import Retriever  # heavy imports (torch, chromadb) only when needed
            retriever = Retriever()
        self.retriever = retriever

    def search(self, text, image, k):
        return self.retriever.search(text=text, image=image, k=k)

    def best_match(self, text, image) -> tuple[str, float]:
        """(product id, cosine similarity) of the nearest catalog item."""
        r = self.retriever
        if image is not None:
            q, col = r.encoder.encode_images([image])[0], r.image_col
        else:
            q, col = r.encoder.encode_text([text])[0], r.text_col
        res = col.query(query_embeddings=[q.tolist()], n_results=1, include=["distances"])
        return res["ids"][0][0], 1.0 - float(res["distances"][0][0])  # Chroma cosine distance = 1 - cos

    def best_similarity(self, text, image) -> float:
        return self.best_match(text, image)[1]


class OpenAICompatibleLLM:
    """Any OpenAI-compatible chat endpoint: Groq (default), Ollama, Together, vLLM, ..."""

    def __init__(self, model: str | None = None, base_url: str | None = None, api_key: str | None = None,
                 temperature: float = config.LLM_TEMPERATURE):
        try:
            from dotenv import load_dotenv
            load_dotenv(config.REPO_ROOT / ".env")
        except ImportError:
            pass
        from openai import OpenAI

        self.model = model or os.getenv("LLM_MODEL", config.LLM_MODEL)
        base_url = base_url or os.getenv("LLM_BASE_URL", config.LLM_BASE_URL)
        api_key = api_key or os.getenv("GROQ_API_KEY") or os.getenv("LLM_API_KEY") or "not-needed"
        self.client = OpenAI(base_url=base_url, api_key=api_key)
        self.temperature = temperature

    def complete(self, messages, max_tokens=400, json_mode=False) -> str:
        kwargs = {"response_format": {"type": "json_object"}} if json_mode else {}
        if "gpt-oss" in self.model:
            # Reasoning model: its hidden reasoning counts against max_tokens, so keep reasoning short
            # and leave room for it, otherwise the visible answer can come back empty.
            kwargs["reasoning_effort"] = os.getenv("LLM_REASONING_EFFORT", "low")
            max_tokens += 1000
        out = self.client.chat.completions.create(
            model=self.model, messages=messages, temperature=self.temperature, max_tokens=max_tokens, **kwargs
        )
        return (out.choices[0].message.content or "").strip()


# --------------------------------------------------------------------------------------------------
# Step 1: routing
# --------------------------------------------------------------------------------------------------

def detect_intent(question: str | None, has_image: bool) -> str:
    if has_image:
        return "identify"
    if question and _SHOW_IMAGE_RE.search(question):
        return "show_image"
    return "qa"


# --------------------------------------------------------------------------------------------------
# Step 2: query planning
# --------------------------------------------------------------------------------------------------

PLANNER_SYSTEM = """You turn a shopper's message into product search queries for an online store's catalog.

Return JSON: {"queries": ["...", ...]}
- One short query (2-8 words: brand, product name, product type) per distinct product the shopper asks about.
- A comparison of two products gives two queries. At most 3 queries.
- Resolve references like "it", "that one", "the second one" using the conversation so far.
- Drop filler such as "can you show me a picture of", "tell me about", "what are the features of".
- If the message names no product and the conversation gives none either, use the message's key words."""


def format_history(history: list[dict] | None, turns: int = HISTORY_TURNS) -> list[dict]:
    """Last `turns` user/assistant exchanges, as plain chat messages."""
    msgs = [m for m in (history or []) if m.get("role") in ("user", "assistant") and m.get("content")]
    return [{"role": m["role"], "content": str(m["content"])} for m in msgs[-2 * turns:]]


def parse_queries(raw: str, fallback: str) -> list[str]:
    """Pull the query list out of the planner's reply; fall back to the raw message on any problem."""
    match = re.search(r"\{.*\}", raw or "", re.DOTALL)
    try:
        queries = json.loads(match.group(0))["queries"] if match else []
    except (json.JSONDecodeError, KeyError, TypeError):
        queries = []
    if not isinstance(queries, list):
        queries = []
    queries = [q.strip() for q in queries if isinstance(q, str) and q.strip()]
    seen, unique = set(), []
    for q in queries:
        if q.lower() not in seen:
            seen.add(q.lower())
            unique.append(q)
    return unique[:3] or [fallback]


def plan_queries(llm: ChatModel, question: str, history: list[dict] | None) -> list[str]:
    convo = "\n".join(f"{m['role']}: {m['content'][:300]}" for m in format_history(history))
    user = (f"Conversation so far:\n{convo}\n\n" if convo else "") + f"Shopper's new message: {question}"
    try:
        raw = llm.complete(
            [{"role": "system", "content": PLANNER_SYSTEM}, {"role": "user", "content": user}],
            max_tokens=120, json_mode=True,
        )
    except Exception:  # planner is an optimisation; never fail the turn because of it
        raw = ""
    return parse_queries(raw, fallback=question)


# --------------------------------------------------------------------------------------------------
# Step 4: answer prompts (zero-shot / few-shot / multi-shot)
# --------------------------------------------------------------------------------------------------

ANSWER_SYSTEM = """You are the customer-support assistant of an online store.

Rules:
- Answer ONLY from the catalog entries in CONTEXT. Never use outside knowledge about products.
- If the product the shopper asks about is not in CONTEXT, say plainly that we don't carry it in our
  catalog. You may then suggest up to two related items from CONTEXT, clearly labelled as alternatives.
- Entries marked "weak match" are only the closest things we found and are probably NOT the requested
  product. Treat them as alternatives, never as the product itself.
- Entries marked "possible match" may or may not be the product. Say so ("this could be ..."), never
  state it as certain, and mention the other candidates.
- If a detail (battery life, size, age range, ...) is not in the entry, say the listing doesn't mention it.
- Use exact product names and prices from CONTEXT. Do not invent specifications.
- The listings have no stock or shipping information. Never say an item is "in stock" or "available now";
  say only that we carry it.
- Be concise: 2-5 sentences, or short bullets for comparisons."""

INTENT_NOTES = {
    "qa": "",
    "identify": (
        "The shopper uploaded a photo. You cannot see it; the entries are the catalog products whose photos "
        "look most like it, best first, and photo search is often wrong. With a strong match, say it is "
        "product [1]. With a possible match, say it could be [1] (or one of the others) and invite the shopper "
        "to confirm. With a weak match, say we couldn't find this item in our catalog. Answer the shopper's "
        "actual question (availability, price, use, ...). Describe use only as far as the listing supports; "
        "don't invent step-by-step instructions."
    ),
    "show_image": (
        "The shopper asked to see a picture. The store's app displays a product photo next to your "
        "reply: the photo of the entry you name. First find the entry that really is what the shopper named: "
        "the same brand and the same kind of item, not just a shared word (a toy tire is not a car tire). If "
        "there is one, start with \"Here is a picture of <its exact product name>:\" and add 1-2 sentences on "
        "its key features. If none is, or the match is weak, say we don't carry that product and that no "
        "picture is shown; you may suggest one alternative."
    ),
}

# Worked examples use made-up products in the same format as our real doc_text.
_EX_TRAIN = (
    "[1] (strong match for \"wooden train set\")\nProduct: Maple Junction Wooden Train Set, 52 Pieces\n"
    "Category: Toys & Games > Play Vehicles > Train Sets\nPrice: $39.99\nFeatures:\n"
    "- 52 pieces including bridge, tunnel and 3 magnetic train cars\n- Compatible with major wooden track brands\n"
    "- Recommended for ages 3 and up"
)
_EX_PUZZLE = (
    "[1] (weak match for \"Sony WH-1000XM4 headphones\")\nProduct: Rainbow Animals Floor Puzzle, 24 Pieces\n"
    "Category: Toys & Games > Puzzles\nPrice: $12.50"
)
_EX_BLOCKS = (
    "[1] (strong match for \"magnetic tiles\")\nProduct: GlowBuild Magnetic Tiles, 60 Pieces\n"
    "Category: Toys & Games > Building Toys\nPrice: $49.99\nFeatures:\n- 60 translucent magnetic tiles\n"
    "- Ages 3+\n\n[2] (strong match for \"foam blocks\")\nProduct: SoftStack Foam Building Blocks, 40 Pieces\n"
    "Category: Toys & Games > Building Toys\nPrice: $24.95\nFeatures:\n- Lightweight EVA foam\n- Ages 18 months+"
)
_EX_KITE = (
    "[1] (strong match for the uploaded photo)\nProduct: SkyDart Delta Kite with 200 ft Line\n"
    "Category: Sports & Outdoors > Kites\nPrice: $18.99\nFeatures:\n- Easy to fly in light wind (5-15 mph)\n"
    "- Includes winder handle and 200 ft line"
)
_EX_CAR = (
    "[1] (strong match for \"RC monster truck\")\nProduct: Thunder Hauler RC Monster Truck 1:18\n"
    "Category: Toys & Games > Remote Control Vehicles\nPrice: $34.99\nFeatures:\n- 2.4 GHz remote, 2WD\n"
    "- Rechargeable battery included"
)

FEW_SHOT_EXAMPLES = [
    (_EX_TRAIN, "qa", "What comes with the wooden train set?",
     "The Maple Junction Wooden Train Set ($39.99) has 52 pieces, including a bridge, a tunnel and 3 magnetic "
     "train cars. It works with the major wooden track brands and is recommended for ages 3 and up."),
    (_EX_PUZZLE, "qa", "Do you have the Sony WH-1000XM4 headphones?",
     "Sorry, we don't carry the Sony WH-1000XM4 headphones in our catalog. I couldn't find a close alternative "
     "either. Is there something else I can help you find?"),
]
MULTI_SHOT_EXAMPLES = FEW_SHOT_EXAMPLES + [
    (_EX_BLOCKS, "qa", "Compare the magnetic tiles with the foam blocks.",
     "- GlowBuild Magnetic Tiles ($49.99): 60 translucent magnetic tiles, ages 3+.\n"
     "- SoftStack Foam Building Blocks ($24.95): 40 lightweight EVA foam blocks, ages 18 months+.\n"
     "The foam blocks are cheaper and suit toddlers; the magnetic tiles suit older kids who want to build "
     "bigger structures."),
    (_EX_KITE, "identify", "What is this and how do I use it?",
     "This looks like the SkyDart Delta Kite with 200 ft Line ($18.99). It's a kite built to fly in light wind "
     "(5-15 mph): unwind some line from the included winder handle, let the wind lift it, and let out more "
     "line as it climbs."),
    (_EX_CAR, "qa", "How long does the battery last on the monster truck?",
     "The Thunder Hauler RC Monster Truck 1:18 ($34.99) comes with a rechargeable battery, but the listing "
     "doesn't mention how long a charge lasts."),
]
EXAMPLES_BY_STYLE = {"zero_shot": [], "few_shot": FEW_SHOT_EXAMPLES, "multi_shot": MULTI_SHOT_EXAMPLES}


def user_turn(context: str, intent: str, question: str) -> str:
    note = INTENT_NOTES[intent]
    return f"CONTEXT:\n{context}\n\n" + (f"NOTE: {note}\n\n" if note else "") + f"QUESTION: {question}"


def build_answer_messages(style: str, context: str, intent: str, question: str,
                          history: list[dict] | None = None) -> list[dict]:
    if style not in EXAMPLES_BY_STYLE:
        raise ValueError(f"prompt style must be one of {PROMPT_STYLES}, got {style!r}")
    msgs = [{"role": "system", "content": ANSWER_SYSTEM}]
    for ex_context, ex_intent, ex_q, ex_a in EXAMPLES_BY_STYLE[style]:
        msgs.append({"role": "user", "content": user_turn(ex_context, ex_intent, ex_q)})
        msgs.append({"role": "assistant", "content": ex_a})
    msgs.extend(format_history(history))
    msgs.append({"role": "user", "content": user_turn(context, intent, question)})
    return msgs


def format_context(groups: list[tuple[str, str | bool, list]], max_chars: int = config.MAX_DOC_CHARS) -> str:
    """groups: (query label, match level, hits). Match level is "strong" / "possible" / "weak" (a bool is
    read as strong/weak). Numbered entries, deduplicated across groups."""
    blocks, seen = [], set()
    for label, level, hits in groups:
        tag = level if isinstance(level, str) else ("strong" if level else "weak")
        for h in hits:
            if h.product_id in seen:
                continue
            seen.add(h.product_id)
            doc = h.doc_text if len(h.doc_text) <= max_chars else h.doc_text[:max_chars].rsplit("\n", 1)[0] + "\n..."
            blocks.append(f"[{len(seen)}] ({tag} match for {label})\n{doc}\nURL: {h.product_url}")
    return "\n\n".join(blocks) if blocks else "(no catalog entries found)"


# --------------------------------------------------------------------------------------------------
# The chatbot
# --------------------------------------------------------------------------------------------------

# How the answer prompts tell the LLM to decline ("we don't carry it in our catalog", "we couldn't find this
# item in our catalog", "no picture is shown"). Kept narrow: "doesn't mention" / "don't have details" are
# normal answers about a product we do carry.
_DECLINE_RE = re.compile(
    r"\b(?:don['’]?t|do not|doesn['’]?t|does not)\s+(?:currently\s+)?(?:carry|stock|sell)\b"
    r"|\bnot (?:in|part of) our catalog\b|\bcouldn['’]?t find\b|\bcould not find\b|\bno picture is shown\b",
    re.IGNORECASE,
)


def is_decline(answer: str) -> bool:
    return bool(_DECLINE_RE.search(answer))


_PICTURE_RE = re.compile(r"here is a picture of\s*(.+?)\s*(?::|\n|$)", re.IGNORECASE)


def _norm(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def pictured_product(answer: str, products: list):
    """The retrieved product the answer says it is showing ("Here is a picture of <name>:"), or None.
    The LLM may pick any entry, not only [1], so the app must show that entry's photo."""
    m = _PICTURE_RE.search(answer.lstrip(" *\"'"))
    if not m:
        return None
    named = _norm(m.group(1))
    if not named:
        return None
    exact = [h for h in products if _norm(h.name) == named]
    if exact:
        return exact[0]
    # names get shortened or truncated; take the longest product name that contains / is contained in it
    partial = [h for h in products if (n := _norm(h.name)) and (named in n or n in named)]
    return max(partial, key=lambda h: len(_norm(h.name))) if partial else None


@dataclass
class ChatResponse:
    answer: str
    intent: str
    products: list            # retrieved Hits, in the order given to the LLM
    show_images: bool         # UI should display products[0] (the product the answer names) prominently
    in_catalog: bool          # every requested product cleared the threshold AND the LLM didn't decline
    search_queries: list[str]
    similarities: list[float]
    prompt_style: str
    debug: dict = field(default_factory=dict)
    match_level: str = "strong"  # weakest across queries: "strong" | "possible" (photos only) | "weak"


class ProductChatbot:
    def __init__(self, search: SearchBackend | None = None, llm: ChatModel | None = None,
                 prompt_style: str = "few_shot", k: int = config.CHAT_TOP_K,
                 text_threshold: float = config.TEXT_MATCH_THRESHOLD,
                 image_threshold: float = config.IMAGE_MATCH_THRESHOLD,
                 image_confident_threshold: float = config.IMAGE_CONFIDENT_THRESHOLD):
        if prompt_style not in PROMPT_STYLES:
            raise ValueError(f"prompt_style must be one of {PROMPT_STYLES}")
        self.search = search or CatalogSearch()
        self.llm = llm or OpenAICompatibleLLM()
        self.prompt_style = prompt_style
        self.k = k
        self.text_threshold = text_threshold
        self.image_threshold = image_threshold
        self.image_confident_threshold = image_confident_threshold

    def ask(self, question: str | None = None, image=None, history: list[dict] | None = None,
            prompt_style: str | None = None) -> ChatResponse:
        style = prompt_style or self.prompt_style
        question = (question or "").strip()
        if not question and image is None:
            raise ValueError("ask() needs a question, an image, or both")
        intent = detect_intent(question, has_image=image is not None)
        if intent == "identify" and not question:
            question = "What is this product and how do I use it?"

        # Retrieve: one image search, or one text search per planned query.
        if intent == "identify":
            queries = ["the uploaded photo"]
            sims = [self.search.best_similarity(None, image)]
            levels = ["strong" if sims[0] >= self.image_confident_threshold
                      else "possible" if sims[0] >= self.image_threshold else "weak"]
            hit_lists = [self.search.search(None, image, self.k)]
        else:
            queries = plan_queries(self.llm, question, history)
            per_query = max(2, self.k // len(queries))
            sims = [self.search.best_similarity(q, None) for q in queries]
            levels = ["strong" if s >= self.text_threshold else "weak" for s in sims]
            hit_lists = [self.search.search(q, None, per_query) for q in queries]

        labels = [q if q == "the uploaded photo" else f'"{q}"' for q in queries]
        groups = list(zip(labels, levels, hit_lists))
        context = format_context(groups)
        messages = build_answer_messages(style, context, intent, question, history)
        answer = self.llm.complete(messages, max_tokens=400)

        products, seen = [], set()
        for hits in hit_lists:
            for h in hits:
                if h.product_id not in seen:
                    seen.add(h.product_id)
                    products.append(h)
        pictured = pictured_product(answer, products) if intent == "show_image" else None
        if pictured is not None:  # the spotlight shows products[0], so put the named product first
            products.remove(pictured)
            products.insert(0, pictured)
        # The similarity gate is set low so real products are rarely refused; lookalikes that slip through
        # ("Samsung Galaxy S21" -> a toy phone) are caught by the LLM, which is told to decline them.
        gate_in_catalog = "weak" not in levels
        declined = is_decline(answer)
        in_catalog = gate_in_catalog and not declined
        match_level = ("weak" if not in_catalog else "possible" if "possible" in levels else "strong")
        return ChatResponse(
            answer=answer,
            intent=intent,
            products=products,
            # Two checks: the similarity gate, and the LLM naming a retrieved product after "Here is a
            # picture of" (it is told to only when one matches). The gate alone lets some lookalikes through.
            show_images=intent == "show_image" and in_catalog and pictured is not None,
            in_catalog=in_catalog,
            search_queries=queries,
            similarities=sims,
            prompt_style=style,
            debug={"context": context, "messages": messages, "gate_in_catalog": gate_in_catalog,
                   "llm_declined": declined},
            match_level=match_level,
        )


# --------------------------------------------------------------------------------------------------
# Threshold calibration
# --------------------------------------------------------------------------------------------------

# Popular products that are NOT in this 10k sample (it is ~2/3 toys). Edit if a run shows one is present.
OUT_OF_CATALOG_QUERIES = [
    "Samsung Galaxy S21", "Apple AirPods Pro", "Amazon Echo Dot", "Google Nest Mini",
    "KitchenAid Artisan Stand Mixer", "Fitbit Charge 4", "iPhone 12 Pro Max", "Dyson V11 vacuum",
    "Sony WH-1000XM4 headphones", "Instant Pot Duo 7-in-1", "MacBook Air M1", "Kindle Paperwhite",
    "Ninja air fryer", "Nespresso Vertuo coffee maker", "Roomba robot vacuum", "Canon EOS Rebel camera",
    "Samsung 55 inch QLED TV", "Bose SoundLink speaker", "Garmin Forerunner watch", "Vitamix blender",
    "Michelin car tires", "Dell XPS 13 laptop", "Ring video doorbell", "Philips Sonicare toothbrush",
    "HP LaserJet printer", "Weber gas grill", "Keurig K-Classic", "Logitech MX Master mouse",
    "Nikon Z50 mirrorless camera", "GoPro Hero 9",
]


def best_threshold(pos: list[float], neg: list[float]) -> tuple[float, float]:
    """Cut-off maximizing balanced accuracy (pos >= t counts as in-catalog)."""
    best_t, best_acc = 0.0, -1.0
    for t in sorted(set(pos) | set(neg)):
        acc = 0.5 * (sum(p >= t for p in pos) / len(pos) + sum(n < t for n in neg) / len(neg))
        if acc > best_acc:
            best_t, best_acc = t, acc
    return best_t, best_acc


def calibrate(n: int = 150, seed: int = 0) -> None:
    """In-catalog text queries = the first 5 words of random product titles (how shoppers type);
    out-of-catalog = OUT_OF_CATALOG_QUERIES. Image: held-out 2nd photos of indexed products."""
    import numpy as np
    import pandas as pd

    search = CatalogSearch()
    catalog = pd.read_parquet(config.EMBED_DIR / "catalog.parquet")
    rng = np.random.default_rng(seed)
    sample = catalog.iloc[rng.choice(len(catalog), size=min(n, len(catalog)), replace=False)]
    pos = [search.best_similarity(" ".join(name.split()[:5]), None) for name in sample["name"]]
    neg = [search.best_similarity(q, None) for q in OUT_OF_CATALOG_QUERIES]
    t, acc = best_threshold(pos, neg)
    pct = lambda xs, p: float(np.percentile(xs, p))
    print("Text query -> text index, best-match cosine similarity")
    print(f"  in-catalog     (n={len(pos)}): p5={pct(pos, 5):.3f}  median={pct(pos, 50):.3f}")
    print(f"  out-of-catalog (n={len(neg)}): median={pct(neg, 50):.3f}  p95={pct(neg, 95):.3f}")
    print(f"  suggested TEXT_MATCH_THRESHOLD = {t:.3f}  (balanced accuracy {acc:.2f})")

    held = catalog[catalog["heldout_image_path"].notna()]
    held = held.iloc[rng.choice(len(held), size=min(n, len(held)), replace=False)]
    matches = [search.best_match(None, p) for p in held["heldout_image_path"]]
    img = [s for _, s in matches]
    correct = [pid == true for (pid, _), true in zip(matches, held["product_id"])]
    print("\nUnseen photo of an in-catalog product -> image index")
    print(f"  p5={pct(img, 5):.3f}  p10={pct(img, 10):.3f}  median={pct(img, 50):.3f}  "
          f"top-1 correct: {np.mean(correct):.0%}")
    print("  How often the top-1 photo match is the right product, by similarity:")
    confident = None
    for t in (0.70, 0.75, 0.80, 0.85, 0.88, 0.90, 0.92, 0.95):
        sel = [c for s, c in zip(img, correct) if s >= t]
        if sel:
            prec = float(np.mean(sel))
            print(f"    sim >= {t:.2f}: {prec:.0%} correct  ({len(sel)}/{len(img)} photos)")
            if confident is None and prec >= 0.8 and len(sel) >= 10:
                confident = t
    if confident is not None:
        print(f"  suggested IMAGE_CONFIDENT_THRESHOLD = {confident:.2f} (top-1 right >= 80% of the time above it)")
    print(f"  suggested IMAGE_MATCH_THRESHOLD ~= {pct(img, 5):.3f} (keeps 95% of real uploads). There is no "
          "out-of-catalog photo set, so the LLM's own check is the second line of defence here.")
    print("\nPut the values in mmrag/config.py.")


# --------------------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------------------

def print_response(r: ChatResponse, verbose: bool) -> None:
    print(f"\nBot: {r.answer}\n")
    sims = ", ".join(f"{q} -> {s:.3f}" for q, s in zip(r.search_queries, r.similarities))
    print(f"  [intent={r.intent}  style={r.prompt_style}  match={r.match_level}  sim: {sims}]")
    if r.show_images and r.products:
        print(f"  [image: {r.products[0].image_path}]")
    for i, h in enumerate(r.products, 1):
        print(f"  {i}. {h.name}")
    if verbose:
        print("\n--- prompt context ---\n" + r.debug["context"])


def main() -> None:
    ap = argparse.ArgumentParser(description="Ask the product chatbot a question.")
    ap.add_argument("question", nargs="?", help="question; omit for an interactive session")
    ap.add_argument("--image", help="path to a product photo")
    ap.add_argument("--style", choices=PROMPT_STYLES, default="few_shot")
    ap.add_argument("-v", "--verbose", action="store_true", help="print the retrieved context")
    ap.add_argument("--calibrate", action="store_true", help="suggest not-in-catalog thresholds")
    args = ap.parse_args()

    if args.calibrate:
        calibrate()
        return
    bot = ProductChatbot(prompt_style=args.style)
    if args.question or args.image:
        print_response(bot.ask(args.question, image=args.image), args.verbose)
        return

    print("Interactive mode. Type a question; prefix with 'img:<path> ' to attach a photo; 'quit' to exit.")
    history: list[dict] = []
    while True:
        try:
            line = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if line.lower() in ("quit", "exit", "q"):
            break
        image = None
        if line.startswith("img:"):
            path, _, line = line[4:].partition(" ")
            image = path
        if not line and image is None:
            continue
        resp = bot.ask(line, image=image, history=history)
        print_response(resp, args.verbose)
        history += [{"role": "user", "content": line or "(uploaded a photo)"},
                    {"role": "assistant", "content": resp.answer}]


if __name__ == "__main__":
    main()
