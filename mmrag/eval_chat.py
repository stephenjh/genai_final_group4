"""Stage 6: end-to-end answer evaluation, per prompting technique.

    python -m mmrag.eval_chat                          # 31 cases x 3 prompt styles
    python -m mmrag.eval_chat --styles few_shot --n 1  # quick smoke run (1 case per question type)
    python -m mmrag.eval_chat --report-only            # rebuild the report from cached answers

Test cases (reports/chat_eval_cases.json) were generated once from real catalog products, so the expected
product and price are known. Each answer is scored two ways:
  - automatic checks: retrieval hit, exact price, right picture shown, photo top-1, confident-but-wrong
    photo claims, and whether the similarity gate flagged out-of-catalog products;
  - an LLM judge (gpt-oss-120b, larger than and different from the answering model) scores relevance and
    faithfulness to the retrieved listings (1-5) and records whether the bot declined.

Answers are appended to reports/chat_eval_runs.jsonl as they finish, tagged with a hash of the prompts and
thresholds. A rerun skips cases already answered with the same prompts, so a run stopped by Groq's daily
token limit resumes where it left off.
Writes reports/chat_eval.md, .json and .png.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import textwrap
import time
from pathlib import Path

from mmrag import config
from mmrag.chat import (
    ANSWER_SYSTEM,
    EXAMPLES_BY_STYLE,
    INTENT_NOTES,
    PROMPT_STYLES,
    CatalogSearch,
    OpenAICompatibleLLM,
    ProductChatbot,
)

CASES_PATH = config.REPORTS_DIR / "chat_eval_cases.json"
RUNS_PATH = config.REPORTS_DIR / "chat_eval_runs.jsonl"
JUDGE_MODEL = "openai/gpt-oss-120b"
STYLE_LABELS = {"zero_shot": "Zero-shot", "few_shot": "Few-shot", "multi_shot": "Multi-shot"}
TYPES = ("detail", "price", "followup", "compare", "show_image", "photo", "out_of_catalog")
IN_CATALOG_TEXT_TYPES = ("detail", "price", "followup", "compare", "show_image")  # where a decline is wrong


class DailyLimitReached(RuntimeError):
    pass


# --------------------------------------------------------------------------------------------------
# LLM wrappers: retry per-minute limits, stop cleanly on daily limits, share query plans across styles
# --------------------------------------------------------------------------------------------------

def _with_retries(fn, *args, tries: int = 8, **kwargs):
    from openai import APIConnectionError, APITimeoutError, InternalServerError, RateLimitError

    for attempt in range(tries):
        try:
            return fn(*args, **kwargs)
        except RateLimitError as e:
            msg = str(e)
            if "per day" in msg or "(TPD)" in msg or "(RPD)" in msg:
                raise DailyLimitReached(msg[:300]) from e
            m = re.search(r"try again in (?:(\d+)m)?([\d.]+)s", msg)
            wait = (int(m.group(1) or 0) * 60 + float(m.group(2)) + 1) if m else 15 * (attempt + 1)
            time.sleep(min(wait, 120))
        except (APIConnectionError, APITimeoutError, InternalServerError):
            time.sleep(5 * (attempt + 1))
    return fn(*args, **kwargs)


class RetryingLLM:
    """Answering model. Caches query-planning (JSON) calls so every prompt style searches with the same
    queries for the same conversation: retrieval stays identical across styles, and it saves tokens."""

    def __init__(self, llm: OpenAICompatibleLLM):
        self.llm, self.model, self._plans = llm, llm.model, {}

    def complete(self, messages, max_tokens=400, json_mode=False) -> str:
        if not json_mode:
            return _with_retries(self.llm.complete, messages, max_tokens=max_tokens)
        key = json.dumps(messages, sort_keys=True)
        if key not in self._plans:
            self._plans[key] = _with_retries(self.llm.complete, messages, max_tokens=max_tokens, json_mode=True)
        return self._plans[key]


JUDGE_SYSTEM = """You grade a store chatbot's answer. The chatbot may only use the catalog entries in CONTEXT.

Return JSON with exactly these keys:
- "relevance": 1-5, how well the answer addresses what the shopper actually asked.
  If the requested product is not in CONTEXT, a clear "we don't carry it" IS the right answer: score it 5
  (4 if the suggested alternatives are unrelated). Saying we don't carry a product that IS in CONTEXT
  scores 1-2. For picture requests, the store's app displays the photo of the product the answer names
  after "Here is a picture of", so don't mark the answer down for not containing an image itself.
- "faithfulness": 1-5, how well every claim (names, prices, features, availability) is supported by CONTEXT.
  5 = fully supported; 1 = mostly invented.
- "declined": true if the answer says the store doesn't carry / couldn't find the requested product.
- "note": one short sentence explaining the scores."""


JUDGE_VERSION = hashlib.sha1((JUDGE_SYSTEM + JUDGE_MODEL).encode()).hexdigest()[:10]


def judge(llm: OpenAICompatibleLLM, question: str, history: list[dict], context: str, answer: str) -> dict:
    convo = "".join(f"{m['role'].upper()}: {m['content'][:600]}\n" for m in history)
    user = (f"EARLIER CONVERSATION:\n{convo or '(none)'}\n\nSHOPPER'S QUESTION: {question}\n\n"
            f"CONTEXT:\n{context}\n\nCHATBOT ANSWER:\n{answer}")
    raw = _with_retries(llm.complete, [{"role": "system", "content": JUDGE_SYSTEM},
                                       {"role": "user", "content": user}], max_tokens=300, json_mode=True)
    try:
        out = json.loads(raw)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", raw, re.DOTALL)
        out = json.loads(m.group(0)) if m else {}
    return {"relevance": _score(out.get("relevance")), "faithfulness": _score(out.get("faithfulness")),
            "declined": bool(out.get("declined")), "judge_note": str(out.get("note", ""))[:300],
            "judge_version": JUDGE_VERSION}


def rejudge(judge_llm, case: dict, rec: dict) -> dict:
    """Re-score a cached answer after the judge prompt changed (no new chatbot answer needed)."""
    out = dict(rec)
    out.update(judge(judge_llm, case["turns"][-1], rec.get("history", []), rec["context"], rec["answer"]))
    return out


def _score(v) -> float | None:
    try:
        return float(min(5, max(1, float(v))))
    except (TypeError, ValueError):
        return None


# --------------------------------------------------------------------------------------------------
# Automatic checks
# --------------------------------------------------------------------------------------------------

def price_in_answer(price: float, answer: str) -> bool:
    return f"{price:,.2f}" in answer or f"{price:.2f}" in answer.replace(",", "")


def auto_checks(case: dict, resp) -> dict:
    ids = [h.product_id for h in resp.products]
    expected = set(case["expected_ids"])
    out = {}
    if case["type"] != "out_of_catalog":
        out["retrieval_hit"] = expected <= set(ids)
    if case.get("expected_price") is not None:
        out["price_correct"] = price_in_answer(case["expected_price"], resp.answer)
    if case["type"] == "show_image":
        out["picture_correct"] = bool(resp.show_images and ids and ids[0] in expected)
    if case["type"] == "photo":
        top1 = bool(ids) and ids[0] in expected
        out["photo_top1"] = top1
        out["photo_overclaim"] = resp.match_level == "strong" and not top1
    if case["type"] == "out_of_catalog":
        out["gate_flagged"] = not resp.debug.get("gate_in_catalog", resp.in_catalog)
    return out


# --------------------------------------------------------------------------------------------------
# Running cases
# --------------------------------------------------------------------------------------------------

def prompt_version() -> str:
    """Changes whenever anything that shapes an answer changes, so stale cached answers aren't reused."""
    blob = json.dumps([ANSWER_SYSTEM, INTENT_NOTES, EXAMPLES_BY_STYLE, config.LLM_MODEL, config.CHAT_TOP_K,
                       config.MAX_DOC_CHARS, config.TEXT_MATCH_THRESHOLD, config.IMAGE_MATCH_THRESHOLD,
                       config.IMAGE_CONFIDENT_THRESHOLD], sort_keys=True, default=str)
    return hashlib.sha1(blob.encode()).hexdigest()[:10]


def case_image(case: dict):
    if not case.get("image"):
        return None
    from PIL import Image

    path = config.IMAGE_DIR / Path(case["image"]).name  # cases store the absolute path they were made on
    if not path.exists():
        raise FileNotFoundError(f"{path} (run `python -m mmrag.images` to download product photos)")
    return Image.open(path).convert("RGB")


def run_case(bot: ProductChatbot, judge_llm, case: dict, style: str) -> dict:
    start = time.perf_counter()
    image = case_image(case)
    history: list[dict] = []
    for turn in case["turns"][:-1]:  # earlier turns build real chat history with this style's answers
        r = bot.ask(turn, history=history, prompt_style=style)
        history += [{"role": "user", "content": turn}, {"role": "assistant", "content": r.answer}]
    question = case["turns"][-1]
    resp = bot.ask(question, image=image, history=history, prompt_style=style)
    seconds = time.perf_counter() - start
    rec = {
        "case_id": case["id"], "style": style, "error": None, "answer": resp.answer,
        "retrieved_ids": [h.product_id for h in resp.products], "intent": resp.intent,
        "in_catalog": resp.in_catalog, "gate_in_catalog": resp.debug.get("gate_in_catalog"),
        "match_level": resp.match_level, "show_images": resp.show_images,
        "similarities": [round(s, 4) for s in resp.similarities], "search_queries": resp.search_queries,
        "context": resp.debug["context"], "history": history, "seconds": round(seconds, 2),
    }
    rec.update(auto_checks(case, resp))
    rec.update(judge(judge_llm, question, history, resp.debug["context"], resp.answer))
    return rec


def load_runs(version: str) -> dict[tuple[str, str], dict]:
    runs = {}
    if RUNS_PATH.exists():
        for line in RUNS_PATH.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                if r.get("prompt_version") == version:
                    runs[(r["case_id"], r["style"])] = r  # later lines win (a retried error, say)
    return runs


def select_cases(cases: list[dict], n: int | None) -> list[dict]:
    if not n:
        return cases
    per_type: dict[str, int] = {}
    keep = []
    for c in cases:
        if per_type.get(c["type"], 0) < n:
            per_type[c["type"]] = per_type.get(c["type"], 0) + 1
            keep.append(c)
    return keep


# --------------------------------------------------------------------------------------------------
# Report
# --------------------------------------------------------------------------------------------------

def _mean(xs):
    xs = [float(x) for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def summarize(cases: list[dict], runs: dict, styles: list[str]) -> dict:
    by_id = {c["id"]: c for c in cases}
    overall, by_type = {}, {}
    for s in styles:
        recs = [runs[(c["id"], s)] for c in cases if (c["id"], s) in runs]
        ok = [r for r in recs if not r.get("error")]

        def of(types, key):
            return _mean([r.get(key) for r in ok if by_id[r["case_id"]]["type"] in types and key in r])

        overall[s] = {
            "Answer relevance (1-5)": _mean([r.get("relevance") for r in ok]),
            "Faithfulness (1-5)": _mean([r.get("faithfulness") for r in ok]),
            "Retrieval hit": of([t for t in TYPES if t != "out_of_catalog"], "retrieval_hit"),
            "Price correct": of(TYPES, "price_correct"),
            "Picture shown correctly": of(["show_image"], "picture_correct"),
            "Photo top-1 correct": of(["photo"], "photo_top1"),
            "Photo overclaim (lower is better)": of(["photo"], "photo_overclaim"),
            "Correct decline (out of catalog)": of(["out_of_catalog"], "declined"),
            "False decline (in catalog, lower is better)": of(IN_CATALOG_TEXT_TYPES, "declined"),
            "Gate flagged out-of-catalog": of(["out_of_catalog"], "gate_flagged"),
            "Avg seconds per case": _mean([r.get("seconds") for r in ok]),
            "Errors": float(len(recs) - len(ok)),
            "Cases": float(len(recs)),
        }
        by_type[s] = {}
        for t in TYPES:
            rs = [r for r in ok if by_id[r["case_id"]]["type"] == t]
            if rs:
                by_type[s][t] = {"relevance": _mean([r.get("relevance") for r in rs]),
                                 "faithfulness": _mean([r.get("faithfulness") for r in rs]), "n": len(rs)}
    return {"answer_model": config.LLM_MODEL, "judge_model": JUDGE_MODEL, "prompt_version": prompt_version(),
            "judge_version": JUDGE_VERSION,
            "overall": overall, "by_type": by_type}


RATE_KEYS = {"Retrieval hit", "Price correct", "Picture shown correctly", "Photo top-1 correct",
             "Photo overclaim (lower is better)", "Correct decline (out of catalog)",
             "False decline (in catalog, lower is better)", "Gate flagged out-of-catalog"}


def _fmt(key: str, v) -> str:
    if v is None:
        return "–"
    if key in RATE_KEYS:
        return f"{v:.0%}"
    if key in ("Errors", "Cases"):
        return f"{int(v)}"
    if key.startswith("Avg seconds"):
        return f"{v:.1f}"
    return f"{v:.2f}"


def failures(cases: list[dict], runs: dict, styles: list[str], limit: int = 12) -> list[str]:
    by_id = {c["id"]: c for c in cases}
    out = []
    for s in styles:
        for c in cases:
            r = runs.get((c["id"], s))
            if not r or r.get("error"):
                continue
            bad = [k for k in ("retrieval_hit", "price_correct", "picture_correct", "photo_top1") if r.get(k) is False]
            if r.get("photo_overclaim"):
                bad.append("photo_overclaim")
            if c["type"] == "out_of_catalog" and not r.get("declined"):
                bad.append("did not decline")
            if c["type"] in IN_CATALOG_TEXT_TYPES and r.get("declined"):
                bad.append("false decline")
            low = min(r.get("relevance") or 5, r.get("faithfulness") or 5) <= 3
            if low or {"picture_correct", "photo_overclaim", "did not decline", "false decline"} & set(bad):
                answer = " ".join(r["answer"].split())[:300]
                out.append(f"**{c['id']}** ({STYLE_LABELS[s]}): {c['turns'][-1]}"
                           + (" *(photo)*" if c.get("image") else "") + "\n"
                           f"- Expected: {', '.join(by_id[c['id']]['product_names'])}\n"
                           f"- Checks failed: {', '.join(bad) or 'none'}; judge {r.get('relevance')}/{r.get('faithfulness')}\n"
                           f"- Answer: {answer}\n- Judge: {r.get('judge_note', '')}")
    return out[:limit]


def write_report(cases: list[dict], runs: dict, styles: list[str]) -> dict:
    summary = summarize(cases, runs, styles)
    counts = {t: sum(c["type"] == t for c in cases) for t in TYPES}
    head = "| Metric | " + " | ".join(STYLE_LABELS[s] for s in styles) + " |\n|---|" + "---|" * len(styles)
    rows = [f"| {k} | " + " | ".join(_fmt(k, summary["overall"][s][k]) for s in styles) + " |"
            for k in summary["overall"][styles[0]]]
    type_rows = []
    for t in TYPES:
        cells = []
        for s in styles:
            d = summary["by_type"][s].get(t)
            cells.append(f"{d['relevance']:.1f} / {d['faithfulness']:.1f}" if d and d["relevance"] is not None else "–")
        type_rows.append(f"| {t} | " + " | ".join(cells) + " |")
    lines = [
        "# Chatbot response evaluation", "",
        "Generated by `python -m mmrag.eval_chat`.", "",
        f"- Answer model: `{summary['answer_model']}`; judge: `{summary['judge_model']}`; "
        f"prompt version `{summary['prompt_version']}`",
        f"- {len(cases)} test cases built from real catalog products ("
        + ", ".join(f"{t}: {n}" for t, n in counts.items()) + ")",
        "- Query planning is shared across prompt styles, so retrieval is identical; only the answer prompt changes.",
        "- Retrieval hit: every expected product is among the products given to the LLM. Price correct: the exact "
        "price appears in the answer. Picture shown correctly: the spotlight photo is the requested product. "
        "Photo overclaim: a confident (strong) photo match that is wrong. False decline: the bot said we don't "
        "carry a product that is in the catalog (text questions). Gate flagged: the similarity threshold alone "
        "marked an out-of-catalog product as missing.", "",
        "## Overall, by prompting technique", "", head, *rows, "",
        "## Relevance / faithfulness by question type", "",
        "| Question type | " + " | ".join(STYLE_LABELS[s] for s in styles) + " |\n|---|" + "---|" * len(styles),
        *type_rows, "", "## Failures worth reading", "",
    ]
    fails = failures(cases, runs, styles)
    lines += ["\n\n".join(fails) if fails else "None.", ""]
    (config.REPORTS_DIR / "chat_eval.md").write_text("\n".join(lines))
    (config.REPORTS_DIR / "chat_eval.json").write_text(json.dumps(summary, indent=2))
    plot(summary, styles)
    return summary


def plot(summary: dict, styles: list[str]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {"zero_shot": "#8A7A6B", "few_shot": "#C4511F", "multi_shot": "#2F5D62"}
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.2), gridspec_kw={"width_ratios": [1, 2.4]})
    w = 0.8 / len(styles)
    for ax, keys, scale in ((a1, ["Answer relevance (1-5)", "Faithfulness (1-5)"], 5),
                            (a2, ["Retrieval hit", "Price correct", "Picture shown correctly",
                                  "Photo top-1 correct", "Correct decline (out of catalog)",
                                  "False decline (in catalog, lower is better)"], 1)):
        for i, s in enumerate(styles):
            vals = [summary["overall"][s][k] or 0 for k in keys]
            ax.bar([j + i * w for j in range(len(keys))], vals, w, label=STYLE_LABELS[s], color=colors[s])
        ax.set_xticks([j + w * (len(styles) - 1) / 2 for j in range(len(keys))])
        ax.set_xticklabels([textwrap.fill(k.replace(" (1-5)", ""), 14) for k in keys], fontsize=8)
        ax.set_ylim(0, scale)
        ax.spines[["top", "right"]].set_visible(False)
    a1.set_title("LLM judge (1-5)", fontsize=10)
    a2.set_title("Automatic checks (share of cases)", fontsize=10)
    a2.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    handles, labels = a1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(styles), frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(config.REPORTS_DIR / "chat_eval.png", dpi=150)
    plt.close(fig)


# --------------------------------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate chatbot answers per prompting technique.")
    ap.add_argument("--styles", nargs="+", default=list(PROMPT_STYLES), choices=PROMPT_STYLES)
    ap.add_argument("--n", type=int, help="only the first N cases of each question type")
    ap.add_argument("--report-only", action="store_true", help="rebuild the report from cached answers")
    args = ap.parse_args()

    cases = select_cases(json.loads(CASES_PATH.read_text()), args.n)
    version = prompt_version()
    runs = load_runs(version)
    todo = [(c, s) for c in cases for s in args.styles
            if (c["id"], s) not in runs or runs[(c["id"], s)].get("error")]
    stale = [(c, s) for c in cases for s in args.styles if (c["id"], s) in runs
             and not runs[(c["id"], s)].get("error") and runs[(c["id"], s)].get("judge_version") != JUDGE_VERSION]
    stopped = None
    if stale and not args.report_only:
        judge_llm = OpenAICompatibleLLM(model=JUDGE_MODEL, temperature=0.0)
        print(f"Re-judging {len(stale)} cached answers (judge prompt changed)")
        with RUNS_PATH.open("a") as f:
            for i, (case, style) in enumerate(stale, 1):
                try:
                    rec = rejudge(judge_llm, case, runs[(case["id"], style)])
                except DailyLimitReached as e:
                    stopped = str(e)
                    break
                f.write(json.dumps(rec) + "\n")
                f.flush()
                runs[(case["id"], style)] = rec
                print(f"[rejudge {i}/{len(stale)}] {case['id']} {style}: rel {rec['relevance']} "
                      f"faith {rec['faithfulness']}", flush=True)
    if todo and not args.report_only and not stopped:
        from mmrag.index import ensure_index

        ensure_index()
        bot = ProductChatbot(search=CatalogSearch(), llm=RetryingLLM(OpenAICompatibleLLM()))
        judge_llm = OpenAICompatibleLLM(model=JUDGE_MODEL, temperature=0.0)
        print(f"{len(todo)} answers to run ({len(cases) * len(args.styles) - len(todo)} cached), "
              f"prompt version {version}")
        with RUNS_PATH.open("a") as f:
            for i, (case, style) in enumerate(todo, 1):
                try:
                    rec = run_case(bot, judge_llm, case, style)
                except DailyLimitReached as e:
                    stopped = str(e)
                    break
                except Exception as e:  # keep going; the error is recorded and retried on the next run
                    rec = {"case_id": case["id"], "style": style, "error": f"{type(e).__name__}: {e}"[:400]}
                rec["prompt_version"] = version
                f.write(json.dumps(rec) + "\n")
                f.flush()
                runs[(case["id"], style)] = rec
                status = rec["error"] or (f"rel {rec.get('relevance')} faith {rec.get('faithfulness')} "
                                          f"{rec['seconds']}s")
                print(f"[{i}/{len(todo)}] {case['id']} {style}: {status}", flush=True)

    if not args.report_only:  # keep one line per answer: drop superseded and old-prompt lines
        keep = {(r["case_id"], r["style"]): r for r in load_runs(version).values()}
        RUNS_PATH.write_text("".join(json.dumps(r) + "\n" for r in keep.values()))
    summary = write_report(cases, runs, args.styles)
    missing = sum((c["id"], s) not in runs for c in cases for s in args.styles)
    print(f"Wrote {config.REPORTS_DIR / 'chat_eval.md'}"
          + (f" ({missing} answers still missing)" if missing else ""))
    for s in args.styles:
        o = summary["overall"][s]
        print(f"  {STYLE_LABELS[s]:10s} relevance {_fmt('x', o['Answer relevance (1-5)'])}  "
              f"faithfulness {_fmt('x', o['Faithfulness (1-5)'])}  errors {int(o['Errors'])}")
    if stopped:
        print(f"\nStopped: Groq's daily token limit. Rerun the same command later to resume.\n  {stopped[:200]}")
        sys.exit(2)


if __name__ == "__main__":
    main()
