"""Prompt templates: zero-shot, few-shot and multi-shot answer prompts plus the search-query rewriter.

Examples go inside the system prompt as clearly labeled text rather than as fake user/assistant turns,
so a small model doesn't mistake example products for the real conversation.
The example products are invented so they can't leak catalog facts into answers.
"""

from __future__ import annotations

from dataclasses import dataclass

from mmrag.llm import Message

MAX_DOC_CHARS = 1200  # per retrieved product; keeps 4 results well inside an 8k context window

SYSTEM_RULES = """You are ShopBot, a customer-support assistant for an online store. You answer questions \
about products in the store's catalog.

Rules:
1. Base product facts (names, features, prices, specs, sizes, ages) only on the catalog results in the \
customer's message. Never use outside knowledge about a specific product.
2. If the product the customer asks about is not in the catalog results, say you could not find it in our \
catalog, then mention up to two of the closest results if they are relevant.
3. Use product names exactly as listed and give the price when it is listed.
4. When the customer uploads a photo, the catalog results are visual matches, closest first. Identify the \
product as result [1] and call it the closest match in our catalog, unless the listing clearly contradicts \
the question.
5. You may add brief, general usage advice that follows from the product type (for example, that a puzzle \
is assembled on a flat surface), but never invent product-specific features, dimensions or compatibility.
6. Keep answers to 2-5 sentences, or a short bullet list for comparisons. No headings."""


@dataclass(frozen=True)
class Example:
    context: str
    question: str
    answer: str


EXAMPLES = [
    Example(
        context="""[1] Product: Brightline Kids 12-Piece Wooden Railway Starter Set
Category: Toys & Games > Train Sets
Price: $24.99
Features:
- 12 pieces: 8 curved tracks, 2 straight tracks, 1 engine, 1 cargo car
- Made from sustainably sourced beech wood
- Recommended for ages 3 and up""",
        question="What comes in the Brightline wooden railway set?",
        answer="The Brightline Kids 12-Piece Wooden Railway Starter Set ($24.99) includes 8 curved tracks, "
        "2 straight tracks, an engine and a cargo car. It's made from sustainably sourced beech wood and is "
        "recommended for ages 3 and up.",
    ),
    Example(
        context="""The customer uploaded a photo. Visual search matched these catalog products, closest first:
[1] Product: Cascade Rocket Stomp Launcher with 6 Foam Rockets
Category: Toys & Games > Sports & Outdoor Play
Price: $19.99
Features:
- Stomp on the air pad to launch foam rockets up to 100 feet
- Includes launcher stand, air pad and 6 foam rockets
[2] Product: Cascade Rocket Refill Pack, 12 Foam Rockets
Category: Toys & Games > Sports & Outdoor Play
Price: $9.99""",
        question="What is this and how do I use it?",
        answer="The closest match in our catalog is the Cascade Rocket Stomp Launcher with 6 Foam Rockets "
        "($19.99). Set up the launcher stand outdoors, put a foam rocket on it, and stomp on the air pad to "
        "launch it up to 100 feet. If you need more rockets, we also carry the Cascade Rocket Refill Pack "
        "($9.99).",
    ),
    Example(
        context="""[1] Product: Puzzlewood 1000-Piece Jigsaw Puzzle - Mountain Lake
Category: Toys & Games > Jigsaw Puzzles
Price: $14.99
[2] Product: Glowmate Kids Night Light Projector
Category: Baby Products > Nursery Lighting
Price: $22.50""",
        question="What are the features of the Samsung Galaxy S21?",
        answer="I couldn't find the Samsung Galaxy S21 in our catalog, and none of the closest results are "
        "phones. Is there anything else I can help you find?",
    ),
    Example(
        context="""[1] Product: Hexbright Glow-in-the-Dark Yo-Yo
Category: Toys & Games > Yo-Yos
Price: $6.99
Features:
- Ball-bearing axle for long spins
- Glows for up to 30 minutes after light exposure
[2] Product: Hexbright Pro Metal Yo-Yo
Category: Toys & Games > Yo-Yos
Price: $18.49
Features:
- Aluminum body with ball-bearing axle
- Includes 5 replacement strings""",
        question="Compare the two Hexbright yo-yos.",
        answer="- Hexbright Glow-in-the-Dark Yo-Yo ($6.99): ball-bearing axle, glows for up to 30 minutes.\n"
        "- Hexbright Pro Metal Yo-Yo ($18.49): aluminum body, ball-bearing axle, 5 replacement strings.\n"
        "The glow yo-yo is the budget, just-for-fun pick; the metal one is more durable and comes with spare "
        "strings.",
    ),
    Example(
        context="""The app is displaying the photo of result [1] next to your answer.
[1] Product: Sunny Days Inflatable Flamingo Pool Float
Category: Sports & Outdoors > Pool Toys
Price: $15.99
Features:
- 60 inches wide, holds up to 200 lbs""",
        question="Can you show me a picture of the flamingo pool float?",
        answer="Sure, here is the Sunny Days Inflatable Flamingo Pool Float ($15.99). It's 60 inches wide "
        "and holds up to 200 lbs.",
    ),
]

# How many examples each prompt style includes (the spec asks for zero-, few- and multiple-shot).
STYLES = {"zero_shot": 0, "few_shot": 2, "multi_shot": len(EXAMPLES)}


def system_prompt(style: str) -> str:
    if style not in STYLES:
        raise ValueError(f"unknown prompt style {style!r}; choose from {list(STYLES)}")
    examples = EXAMPLES[: STYLES[style]]
    if not examples:
        return SYSTEM_RULES
    shown = "\n\n".join(
        f"### Example {i}\nCatalog results:\n{ex.context}\n\nCustomer: {ex.question}\nShopBot: {ex.answer}"
        for i, ex in enumerate(examples, 1)
    )
    return f"{SYSTEM_RULES}\n\nThe examples below use made-up products to show the expected style.\n\n{shown}"


def format_context(docs: list[str], mode: str) -> str:
    """mode: 'text' (text search), 'image' (visual matches), or 'show_image' (app displays result [1])."""
    header = {
        "text": "",
        "image": "The customer uploaded a photo. Visual search matched these catalog products, closest first:\n",
        "show_image": "The app is displaying the photo of result [1] next to your answer.\n",
    }[mode]
    if not docs:
        return header + "(no catalog results)"
    return header + "\n".join(f"[{i}] {d[:MAX_DOC_CHARS]}" for i, d in enumerate(docs, 1))


def answer_messages(
    question: str, docs: list[str], mode: str, style: str, history: list[Message] | None = None
) -> list[Message]:
    user = f"Catalog results:\n{format_context(docs, mode)}\n\nCustomer: {question}"
    return [{"role": "system", "content": system_prompt(style)}, *(history or []), {"role": "user", "content": user}]


REWRITE_SYSTEM = """Rewrite the customer's latest message as a short product search query for a store \
catalog: product names, brands, product types and key attributes only. Drop conversational filler such as \
"do you have", "can you tell me" or "show me a picture of". Use the conversation so far to replace words like \
"it", "that one" or "the second one" with the product name they refer to. Output only the query."""


def rewrite_messages(history: list[Message], last_products: list[str], question: str) -> list[Message]:
    transcript = "\n".join(f"{m['role'].capitalize()}: {m['content']}" for m in history) or "(start of conversation)"
    shown = "\n".join(f"[{i}] {name}" for i, name in enumerate(last_products, 1)) or "(none)"
    user = f"Conversation:\n{transcript}\n\nProducts shown in the last answer:\n{shown}\n\nLatest message: {question}"
    return [{"role": "system", "content": REWRITE_SYSTEM}, {"role": "user", "content": user}]
