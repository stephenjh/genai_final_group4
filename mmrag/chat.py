"""Stage 5: conversational RAG over the product index.

Per turn:
  1. detect intent: "identify" (photo uploaded), "show_image" ("show me a picture of X"), or "qa"
  2. for text turns, have the LLM rewrite the message into a standalone search query: drops filler
     ("do you have ...") that hurts CLIP, and resolves follow-ups ("how much is it?") using the history
  3. retrieve with CLIP (photo turns search by the photo alone; the question text is too generic to help)
  4. answer with a zero-, few- or multi-shot prompt grounded in the retrieved `doc_text`

    python -m mmrag.chat                         # interactive; needs an LLM backend (see .env.example)
    python -m mmrag.chat --dry-run               # no LLM: prints the prompts that would be sent
    python -m mmrag.chat "what lego sets do you have?" --style multi_shot
    python -m mmrag.chat "what is this?" --image path/to/photo.jpg
"""

from __future__ import annotations

import argparse
import re
from dataclasses import dataclass, field

from PIL import Image

from mmrag import config
from mmrag.llm import LLM, DryRunLLM, Message, OpenAICompatibleLLM
from mmrag.prompts import REWRITE_SYSTEM, STYLES, answer_messages, rewrite_messages
from mmrag.retrieve import Hit

SHOW_IMAGE_RE = re.compile(
    r"\b(?:show|see|view|display|send)\b.{0,30}?\b(?:picture|photo|image|pic)s?\b(?:\s+of)?\s*(?P<subject>.*)",
    re.IGNORECASE,
)
LOOKS_LIKE_RE = re.compile(r"\bwhat does (?P<subject>.+?) look like\b", re.IGNORECASE)


def detect_intent(text: str, has_image: bool) -> tuple[str, str]:
    """Returns (intent, search_text). For show-image requests, search_text is just the product phrase."""
    if has_image:
        return "identify", text
    for pattern in (SHOW_IMAGE_RE, LOOKS_LIKE_RE):
        m = pattern.search(text)
        if m:
            subject = re.sub(r"^(?:the|a|an)\s+", "", m.group("subject").strip(" ?.!"), flags=re.IGNORECASE)
            return "show_image", subject or text
    return "qa", text


def clean_query(raw: str, fallback: str) -> str:
    """Small models sometimes wrap the rewritten query in quotes or add a preamble line."""
    lines = [ln.strip().strip('"\'') for ln in raw.strip().splitlines() if ln.strip()]
    query = lines[-1] if lines else ""
    return query if 0 < len(query) <= 200 else fallback


@dataclass
class ChatResponse:
    answer: str
    intent: str
    search_query: str | None  # text used for retrieval; None when the search used only the photo
    hits: list[Hit]
    images_to_show: list[str]  # catalog photo paths the UI should display with the answer
    messages: list[Message] = field(repr=False)  # the exact prompt sent, for debugging and the report


class ProductChatbot:
    def __init__(self, retriever=None, llm: LLM | None = None, style: str = "few_shot", k: int = 4,
                 history_turns: int = 3, rewrite_queries: bool = True):
        if style not in STYLES:
            raise ValueError(f"unknown prompt style {style!r}; choose from {list(STYLES)}")
        if retriever is None:
            from mmrag.retrieve import Retriever  # loads CLIP + Chroma; deferred so tests can inject fakes

            retriever = Retriever()
        self.retriever = retriever
        self.llm = llm or OpenAICompatibleLLM()
        self.style, self.k, self.history_turns = style, k, history_turns
        self.rewrite_queries = rewrite_queries
        self.reset()

    def reset(self) -> None:
        self.history: list[Message] = []
        self.last_products: list[str] = []

    def ask(self, text: str = "", image: Image.Image | str | None = None) -> ChatResponse:
        text = (text or "").strip()
        if not text and image is None:
            raise ValueError("ask() needs a message, a photo, or both")
        intent, search_text = detect_intent(text, image is not None)

        if intent == "identify":
            query = None
            hits = self.retriever.search(image=image, k=self.k)
            question = text or "What is this product?"
            mode = "image"
        else:
            query = self._rewrite(text) if self.rewrite_queries else search_text
            if intent == "show_image":  # the rewrite may keep "picture of ..."; search for the product only
                query = detect_intent(query, has_image=False)[1]
            hits = self.retriever.search(text=query, k=self.k)
            question = text
            mode = "show_image" if intent == "show_image" else "text"

        messages = answer_messages(question, [h.doc_text for h in hits], mode, self.style, self.history)
        answer = self.llm.chat(messages)

        shown_text = f"[uploaded a photo] {question}" if intent == "identify" else question
        self.history = (self.history + [{"role": "user", "content": shown_text},
                                        {"role": "assistant", "content": answer}])[-2 * self.history_turns:]
        self.last_products = [h.name for h in hits]
        images = [hits[0].image_path] if hits and intent in ("identify", "show_image") else []
        return ChatResponse(answer, intent, query, hits, images, messages)

    def _rewrite(self, text: str) -> str:
        raw = self.llm.chat(rewrite_messages(self.history, self.last_products, text), max_tokens=40)
        return clean_query(raw, fallback=text)


def _dry_run_reply(messages: list[Message]) -> str:
    if messages[0]["content"] == REWRITE_SYSTEM:  # no model to rewrite queries: search with the raw message
        return messages[-1]["content"].rsplit("Latest message: ", 1)[-1]
    return "[dry run: no LLM called]"


def print_response(resp: ChatResponse, show_prompt: bool) -> None:
    if show_prompt:
        for m in resp.messages:
            print(f"\n----- {m['role']} -----\n{m['content']}")
        print("\n----- end of prompt -----")
    print(f"\n[intent={resp.intent}  search={resp.search_query!r}]")
    for i, h in enumerate(resp.hits, 1):
        print(f"  [{i}] {h.name}")
    for path in resp.images_to_show:
        print(f"  (image) {path}")
    print(f"\nShopBot: {resp.answer}\n")


def main() -> None:
    ap = argparse.ArgumentParser(description="Chat with the product catalog.")
    ap.add_argument("question", nargs="?", help="ask one question and exit (omit for interactive mode)")
    ap.add_argument("--image", help="photo to attach to the question")
    ap.add_argument("--style", default="few_shot", choices=list(STYLES))
    ap.add_argument("-k", type=int, default=4, help="products retrieved per turn")
    ap.add_argument("--dry-run", action="store_true", help="don't call an LLM; print the prompts instead")
    ap.add_argument("--show-prompt", action="store_true", help="print the full prompt for each turn")
    args = ap.parse_args()

    llm = DryRunLLM(reply=_dry_run_reply) if args.dry_run else OpenAICompatibleLLM()
    bot = ProductChatbot(llm=llm, style=args.style, k=args.k)
    show_prompt = args.show_prompt or args.dry_run

    if args.question or args.image:
        print_response(bot.ask(args.question or "", image=args.image), show_prompt)
        return

    print("Ask about a product. Commands: /image <path> [question], /style <name>, /reset, /quit")
    while True:
        try:
            line = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not line:
            continue
        if line in ("/quit", "/exit"):
            break
        if line == "/reset":
            bot.reset()
            print("(conversation cleared)")
            continue
        if line.startswith("/style"):
            style = line.split(maxsplit=1)[-1]
            if style in STYLES:
                bot.style = style
                print(f"(prompt style: {style})")
            else:
                print(f"(styles: {', '.join(STYLES)})")
            continue
        image = None
        if line.startswith("/image "):
            _, image, *rest = line.split(maxsplit=2)
            line = rest[0] if rest else ""
        try:
            print_response(bot.ask(line, image=image), show_prompt)
        except Exception as exc:  # keep the REPL alive on backend errors (e.g. Ollama not running)
            print(f"(error: {type(exc).__name__}: {exc})")
            if "Connection" in type(exc).__name__:
                print(f"(no LLM reachable at {config.LLM_BASE_URL}: start Ollama or set a backend in .env; "
                      "--dry-run works without one)")


if __name__ == "__main__":
    main()
