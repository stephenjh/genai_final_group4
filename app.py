"""Streamlit UI for the multimodal product chatbot.

Run from the repo root (after the pipeline in the README has built data/):
    python -m streamlit run app.py

Tabs:
  Chat        - text and photo questions, product cards, match badges, optional retrieval trace
  Prompt lab  - the same question answered with zero-, few- and multi-shot prompts side by side
  How it works - pipeline overview, catalog stats and the Recall@k results
"""

from __future__ import annotations

import base64
import html
import io
import json
import time
from pathlib import Path

import pandas as pd
import streamlit as st
from PIL import Image

from mmrag import config
from mmrag.chat import PROMPT_STYLES, ProductChatbot

APP_NAME = "Product Assistant"
TAGLINE = "Ask about anything in our catalog by text or photo. Every answer is grounded in real product listings."

EXAMPLES = [
    ("Product details", "What comes in the LEGO Millennium Falcon set?"),
    ("Show me a picture", "Show me a picture of a Hot Wheels track"),
    ("Compare two products", "Compare the LEGO Millennium Falcon with the LEGO Y-Wing Microfighter"),
    ("Not in our catalog", "Do you have the Samsung Galaxy S21?"),
]
STYLE_LABELS = {"zero_shot": "Zero-shot", "few_shot": "Few-shot", "multi_shot": "Multi-shot"}
STYLE_HELP = {
    "zero_shot": "Rules only, no examples.",
    "few_shot": "Rules + 2 worked examples (an answer and a polite decline).",
    "multi_shot": "Rules + 5 examples (adds a comparison, a photo ID and a missing detail).",
}
INTENT_LABELS = {"qa": "Product question", "identify": "Photo lookup", "show_image": "Picture request"}

st.set_page_config(page_title=APP_NAME, layout="wide")

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,600;9..144,700&family=Inter:wght@400;500;600&display=swap');

html, body, [class*="css"], .stMarkdown, .stButton button, .stTextInput input { font-family: 'Inter', system-ui, sans-serif; }
.block-container { padding-top: 3.6rem; max-width: 1200px; }
h1, h2, h3 { font-family: 'Fraunces', Georgia, serif !important; letter-spacing: -0.01em; }

/* hero */
.hero { background: linear-gradient(120deg, #1D1B19 0%, #3B2A20 55%, #D9480F 140%);
        color: #FBF8F3; border-radius: 20px; padding: 28px 32px; margin-bottom: 18px; }
.hero h1 { color: #FBF8F3 !important; font-size: 2.4rem; margin: 0 0 6px 0; padding: 0; }
.hero p { color: #E9DFD3; margin: 0 0 16px 0; font-size: 1.02rem; }
.chips { display: flex; flex-wrap: wrap; gap: 8px; }
.chip { background: rgba(251,248,243,0.12); border: 1px solid rgba(251,248,243,0.25); color: #FBF8F3;
        border-radius: 999px; padding: 4px 12px; font-size: 0.82rem; }
.chip b { color: #FFB38A; font-weight: 600; }

/* badges on answers */
.badges { display: flex; flex-wrap: wrap; gap: 6px; margin-bottom: 6px; }
.badge { border-radius: 999px; padding: 2px 10px; font-size: 0.75rem; font-weight: 600; letter-spacing: .02em; }
.b-intent { background: #EFE7DC; color: #5A4636; }
.b-ok { background: #DDF3E4; color: #1E6B3A; }
.b-miss { background: #FDE8D8; color: #A3360B; }
.b-maybe { background: #FFF3BF; color: #8A5A00; }
.b-style { background: #E7E9F5; color: #38407A; }

/* product cards */
.grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(190px, 1fr)); gap: 14px; margin: 8px 0 4px 0; }
.card { background: #FFFFFF; border: 1px solid #EAE2D6; border-radius: 14px; overflow: hidden;
        box-shadow: 0 1px 2px rgba(29,27,25,.05); transition: transform .15s ease, box-shadow .15s ease; }
.card:hover { transform: translateY(-2px); box-shadow: 0 8px 22px rgba(29,27,25,.10); }
.card .img { background: #FFFFFF; height: 150px; display: flex; align-items: center; justify-content: center; padding: 10px; }
.card .img img { max-height: 130px; max-width: 100%; object-fit: contain; }
.card .body { padding: 10px 12px 12px 12px; border-top: 1px solid #F2ECE3; }
.card .cat { font-size: .68rem; text-transform: uppercase; letter-spacing: .06em; color: #8A7A6B; margin-bottom: 4px; }
.card .name { font-size: .86rem; font-weight: 500; line-height: 1.3; color: #1D1B19; min-height: 3.9em;
              display: -webkit-box; -webkit-line-clamp: 3; -webkit-box-orient: vertical; overflow: hidden; }
.card .row { display: flex; justify-content: space-between; align-items: center; margin-top: 8px; }
.card .price { font-weight: 700; color: #D9480F; }
.card a { font-size: .78rem; color: #5A4636; text-decoration: none; border-bottom: 1px solid #D9C9B6; }
.card.top { border: 2px solid #D9480F; }
.section-label { font-size: .78rem; color: #8A7A6B; text-transform: uppercase; letter-spacing: .06em; margin-top: 6px; }

/* spotlight image for picture requests */
.spot { display: flex; gap: 20px; align-items: center; background: #FFFFFF; border: 1px solid #EAE2D6;
        border-radius: 16px; padding: 16px; margin: 8px 0; }
.spot img { width: 260px; max-height: 260px; object-fit: contain; }
.spot .cat { font-size: .7rem; text-transform: uppercase; letter-spacing: .06em; color: #8A7A6B; }
.spot .name { font-family: 'Fraunces', Georgia, serif; font-size: 1.15rem; font-weight: 600; }
.spot .price { color: #D9480F; font-weight: 700; font-size: 1.1rem; margin-top: 6px; }

/* retrieval trace */
.simrow { display: flex; align-items: center; gap: 10px; font-size: .82rem; margin: 4px 0; }
.simrow .q { width: 38%; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; color: #3B2A20; }
.simbar { position: relative; flex: 1; height: 10px; background: #EFE7DC; border-radius: 6px; }
.simbar .fill { position: absolute; left: 0; top: 0; bottom: 0; border-radius: 6px; }
.simbar .tick { position: absolute; top: -3px; bottom: -3px; width: 2px; background: #1D1B19; }

/* pipeline */
.pipe { display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; margin: 6px 0 18px 0; }
.step { background: #FFFFFF; border: 1px solid #EAE2D6; border-radius: 14px; padding: 14px; position: relative; }
.step .n { font-family: 'Fraunces', Georgia, serif; font-size: 1.6rem; color: #D9480F; line-height: 1; }
.step .t { font-weight: 600; margin: 6px 0 4px 0; }
.step .d { font-size: .84rem; color: #5A4636; line-height: 1.4; }

/* welcome tiles */
.welcome { color: #5A4636; margin: 4px 0 10px 0; }
div[data-testid="stButton"] > button { border-radius: 12px; }
.st-key-welcome div[data-testid="stButton"] > button { min-height: 92px; text-align: left; justify-content: flex-start;
    align-items: flex-start; padding: 12px 14px; background: #FFFFFF; border: 1px solid #EAE2D6; }
.st-key-welcome div[data-testid="stButton"] > button:hover { border-color: #D9480F; }
.st-key-welcome div[data-testid="stButton"] > button * { white-space: normal !important; overflow: visible !important;
    text-overflow: clip !important; text-align: left; }
</style>
"""


# ------------------------------------------------------------------------------------------------
# Cached resources
# ------------------------------------------------------------------------------------------------

@st.cache_resource(show_spinner="First start: downloading and building the product index (about a minute)...")
def ensure_data() -> None:
    from mmrag.index import ensure_index
    ensure_index()


@st.cache_resource(show_spinner="Loading CLIP, the product index and the LLM client...")
def get_bot() -> ProductChatbot:
    return ProductChatbot()


@st.cache_data(show_spinner=False)
def catalog_stats() -> dict:
    path = config.EMBED_DIR / "catalog.parquet"
    if not path.exists():
        return {}
    df = pd.read_parquet(path, columns=["main_category"])
    cats = df["main_category"].replace("", "Uncategorized").value_counts()
    return {"n": len(df), "categories": cats}


@st.cache_data(show_spinner=False)
def chat_eval_results() -> dict:
    path = config.REPORTS_DIR / "chat_eval.json"
    return json.loads(path.read_text()) if path.exists() else {}


@st.cache_data(show_spinner=False)
def retrieval_results() -> dict:
    path = config.REPORTS_DIR / "retrieval_eval.json"
    return json.loads(path.read_text()) if path.exists() else {}


def img_src(h) -> str:
    """Local photo as a data URI, else the original Amazon URL (the hosted demo ships no photos)."""
    return img_data_uri(h.image_path) or getattr(h, "image_url", "") or ""


@st.cache_data(show_spinner=False, max_entries=512)
def img_data_uri(path: str) -> str:
    p = Path(path) if path else None
    if not p or not p.exists():
        return ""
    suffix = p.suffix.lower().lstrip(".") or "jpeg"
    return f"data:image/{'jpeg' if suffix == 'jpg' else suffix};base64,{base64.b64encode(p.read_bytes()).decode()}"


# ------------------------------------------------------------------------------------------------
# HTML snippets
# ------------------------------------------------------------------------------------------------

def esc(s) -> str:
    return html.escape(str(s or ""))


def price_text(p) -> str:
    return f"${p:,.2f}" if p is not None else "Price n/a"


def hero_html() -> str:
    stats = catalog_stats()
    try:
        model = get_bot().llm.model
    except Exception:
        model = "LLM"
    chips = [f"<b>{stats['n']:,}</b> products" if stats else "Product catalog",
             "<b>CLIP</b> ViT-B/32 retrieval", "<b>ChromaDB</b> vector store", f"<b>{esc(model)}</b>"]
    return (f'<div class="hero"><h1>{esc(APP_NAME)}</h1><p>{esc(TAGLINE)}</p>'
            f'<div class="chips">{"".join(f"<span class=chip>{c}</span>" for c in chips)}</div></div>')


def badges_html(resp) -> str:
    parts = [f'<span class="badge b-intent">{INTENT_LABELS.get(resp.intent, resp.intent)}</span>']
    if getattr(resp, "match_level", "strong") == "possible":
        parts.append('<span class="badge b-maybe">Possible match</span>')
    elif resp.in_catalog:
        parts.append('<span class="badge b-ok">Found in catalog</span>')
    else:
        parts.append('<span class="badge b-miss">Not in our catalog</span>')
    parts.append(f'<span class="badge b-style">{STYLE_LABELS.get(resp.prompt_style, resp.prompt_style)}</span>')
    return f'<div class="badges">{"".join(parts)}</div>'


def cards_html(products: list, highlight_first: bool) -> str:
    cards = []
    for i, h in enumerate(products):
        uri = esc(img_src(h))
        img = f'<img src="{uri}" alt="">' if uri else '<span style="color:#8A7A6B">No image</span>'
        cat = h.leaf_category or h.main_category or "Product"
        link = f'<a href="{esc(h.product_url)}" target="_blank">View listing</a>' if h.product_url else ""
        cls = "card top" if (i == 0 and highlight_first) else "card"
        cards.append(
            f'<div class="{cls}"><div class="img">{img}</div><div class="body">'
            f'<div class="cat">{esc(cat)}</div><div class="name">{esc(h.name)}</div>'
            f'<div class="row"><span class="price">{price_text(h.price)}</span>{link}</div></div></div>'
        )
    return f'<div class="grid">{"".join(cards)}</div>'


def spotlight_html(h) -> str:
    uri = esc(img_src(h))
    cat = h.leaf_category or h.main_category or ""
    return (f'<div class="spot"><img src="{uri}" alt=""><div><div class="cat">{esc(cat)}</div>'
            f'<div class="name">{esc(h.name)}</div><div class="price">{price_text(h.price)}</div></div></div>')


def sim_rows_html(resp, bot: ProductChatbot) -> str:
    threshold = bot.image_threshold if resp.intent == "identify" else bot.text_threshold
    confident = getattr(bot, "image_confident_threshold", None) if resp.intent == "identify" else None
    lo, hi = 0.5, 1.0
    pos = lambda v: max(0.0, min(100.0, (v - lo) / (hi - lo) * 100))
    rows = []
    for q, s in zip(resp.search_queries, resp.similarities):
        color = ("#E8590C" if s < threshold else
                 "#F2B705" if confident and s < confident else "#2F9E58")
        rows.append(
            f'<div class="simrow"><span class="q">{esc(q)}</span><div class="simbar">'
            f'<div class="fill" style="width:{pos(s):.0f}%;background:{color}"></div>'
            f'<div class="tick" style="left:{pos(threshold):.0f}%"></div>'
            + (f'<div class="tick" style="left:{pos(confident):.0f}%;background:#2F9E58"></div>' if confident else "")
            + f'</div><b>{s:.3f}</b></div>'
        )
    return ("".join(rows) + f'<div style="font-size:.74rem;color:#8A7A6B">Bar = cosine similarity of the best '
            f'catalog match; black tick = not-in-catalog threshold {threshold:.2f}'
            + (f', green tick = confident photo match {confident:.2f}' if confident else '') + '.</div>')


# ------------------------------------------------------------------------------------------------
# Chat tab
# ------------------------------------------------------------------------------------------------

def chat_history() -> list[dict]:
    return [{"role": m["role"], "content": m["content"] or ("(uploaded a photo)" if m.get("image") else "")}
            for m in st.session_state.messages]


def render_assistant(msg: dict, show_trace: bool) -> None:
    resp = msg.get("response")
    if resp is None:
        st.markdown(msg["content"])
        return
    st.markdown(badges_html(resp), unsafe_allow_html=True)
    st.markdown(resp.answer)
    if resp.show_images and resp.products:
        st.markdown(spotlight_html(resp.products[0]), unsafe_allow_html=True)
    spotlit = resp.show_images and resp.products
    cards = resp.products[1:] if spotlit else resp.products  # the spotlight already shows product [1]
    if cards:
        if spotlit:
            label = "More like this"
        else:
            possible = getattr(resp, "match_level", "strong") == "possible"
            label = ("Could it be one of these?" if possible else
                     "Products behind this answer" if resp.in_catalog else "Closest items we carry")
        confident = resp.in_catalog and getattr(resp, "match_level", "strong") == "strong"
        st.markdown(f'<div class="section-label">{label}</div>', unsafe_allow_html=True)
        st.markdown(cards_html(cards, highlight_first=confident and not spotlit), unsafe_allow_html=True)
    if show_trace:
        with st.expander("How I found this"):
            st.markdown(f"**Route:** {INTENT_LABELS.get(resp.intent)} &nbsp;·&nbsp; "
                        f"**Search queries:** {', '.join(f'`{q}`' for q in resp.search_queries)}")
            st.markdown(sim_rows_html(resp, get_bot()), unsafe_allow_html=True)
            if msg.get("seconds"):
                st.caption(f"Answered in {msg['seconds']:.1f}s")
            st.markdown("**Context given to the LLM**")
            st.code(resp.debug.get("context", ""), language=None)


def render_message(msg: dict, show_trace: bool) -> None:
    with st.chat_message(msg["role"]):
        if msg["role"] == "user":
            if msg.get("image"):
                st.image(msg["image"], width=200)
            if msg["content"]:
                st.markdown(msg["content"])
        else:
            render_assistant(msg, show_trace)


def answer(text: str, image_bytes: bytes | None, style: str, show_trace: bool) -> None:
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB") if image_bytes else None
    history = chat_history()
    user_msg = {"role": "user", "content": text, "image": image_bytes}
    st.session_state.messages.append(user_msg)
    render_message(user_msg, show_trace)
    with st.chat_message("assistant"):
        with st.spinner("Searching the catalog..."):
            start = time.perf_counter()
            try:
                resp = get_bot().ask(text or None, image=image, history=history, prompt_style=style)
                msg = {"role": "assistant", "content": resp.answer, "response": resp,
                       "seconds": time.perf_counter() - start}
            except Exception as e:  # LLM rate limit, network error, ...
                msg = {"role": "assistant", "response": None,
                       "content": f"Sorry, something went wrong: `{type(e).__name__}: {e}`"}
    st.session_state.messages.append(msg)
    st.rerun()


def welcome() -> None:
    st.markdown('<div class="welcome">Try one of these, or attach a product photo with the <b>+</b> in the '
                'chat box and ask what it is.</div>', unsafe_allow_html=True)
    with st.container(key="welcome"):
        cols = st.columns(len(EXAMPLES))
        for col, (title, q) in zip(cols, EXAMPLES):
            with col:
                if st.button(f"**{title}** · {q}", key=f"ex_{title}", width="stretch"):
                    st.session_state.pending = q


def chat_tab(style: str, show_trace: bool) -> None:
    if not st.session_state.messages:
        welcome()
    for msg in st.session_state.messages:
        render_message(msg, show_trace)

    submitted = st.chat_input("Ask about a product, or attach a photo...", accept_file=True,
                              file_type=["jpg", "jpeg", "png", "webp"])
    if st.session_state.pending:
        q, st.session_state.pending = st.session_state.pending, None
        answer(q, None, style, show_trace)
    elif submitted:
        text = (submitted.text or "").strip()
        image_bytes = submitted.files[0].getvalue() if submitted.files else None
        if text or image_bytes:
            answer(text, image_bytes, style, show_trace)


# ------------------------------------------------------------------------------------------------
# Prompt lab tab
# ------------------------------------------------------------------------------------------------

def prompt_lab_tab() -> None:
    st.markdown("### Same question, three prompting techniques")
    st.caption("Retrieval is identical; only the prompt changes. Compare tone, structure and how well each "
               "one follows the rules (exact names, no invented specs, declining products we don't carry).")
    with st.form("lab"):
        q = st.text_input("Question", value="Compare the LEGO Millennium Falcon with the LEGO Y-Wing Microfighter")
        run = st.form_submit_button("Run all three", type="primary")
    if run and q.strip():
        bot = get_bot()
        results = {}
        progress = st.progress(0.0, text="Asking...")
        for i, style in enumerate(PROMPT_STYLES):
            progress.progress(i / len(PROMPT_STYLES), text=f"Running {STYLE_LABELS[style]}...")
            start = time.perf_counter()
            try:
                results[style] = (bot.ask(q.strip(), prompt_style=style), time.perf_counter() - start, None)
            except Exception as e:
                results[style] = (None, 0.0, f"{type(e).__name__}: {e}")
        progress.empty()
        st.session_state.lab_results = (q.strip(), results)

    if "lab_results" in st.session_state:
        q, results = st.session_state.lab_results
        cols = st.columns(len(PROMPT_STYLES))
        for col, style in zip(cols, PROMPT_STYLES):
            resp, secs, err = results[style]
            with col:
                with st.container(border=True):
                    st.markdown(f"#### {STYLE_LABELS[style]}")
                    st.caption(STYLE_HELP[style])
                    if err:
                        st.error(err)
                        continue
                    st.markdown(badges_html(resp), unsafe_allow_html=True)
                    st.markdown(resp.answer)
                    n_msgs = len(resp.debug.get("messages", []))
                    st.caption(f"{secs:.1f}s · {n_msgs} prompt messages · {len(resp.answer.split())} words")


# ------------------------------------------------------------------------------------------------
# How it works tab
# ------------------------------------------------------------------------------------------------

PIPELINE = [
    ("Route", "A photo means <i>identify</i>, \"show me a picture of...\" means <i>picture request</i>, "
              "everything else is a <i>product question</i>."),
    ("Plan", "The LLM rewrites the message (using chat history) into 1-3 short search queries: one per "
             "product, so comparisons and follow-ups like \"how much is it?\" work."),
    ("Retrieve", "CLIP embeds the query; ChromaDB searches the text and image indexes and fuses the "
                 "rankings (RRF). The best match's cosine similarity flags weak matches."),
    ("Answer", "The LLM answers only from the retrieved listings, declines products we don't carry, and "
               "the app shows the matching product cards and photo."),
]


def how_it_works_tab() -> None:
    st.markdown("### The pipeline, per message")
    steps = "".join(f'<div class="step"><div class="n">{i}</div><div class="t">{t}</div><div class="d">{d}</div></div>'
                    for i, (t, d) in enumerate(PIPELINE, 1))
    st.markdown(f'<div class="pipe">{steps}</div>', unsafe_allow_html=True)

    left = right = st.container()
    with left:
        st.markdown("### What's in the catalog")
        stats = catalog_stats()
        if stats:
            cats = stats["categories"].head(8)
            st.bar_chart(cats, horizontal=True, color="#D9480F", height=280)
            st.caption(f"{stats['n']:,} products from the Amazon Product Dataset 2020 after cleaning. "
                       "It is mostly toys, so phones, smart speakers and appliances are not in it.")
    with right:
        st.markdown("### Retrieval quality (Recall@k)")
        res = retrieval_results()
        if res.get("tasks"):
            rows = [{"Query → index": k.replace(" -> ", " → "), "R@1": v["R@1"], "R@5": v["R@5"], "R@10": v["R@10"]}
                    for k, v in res["tasks"].items()]
            bar = lambda label: st.column_config.ProgressColumn(label, min_value=0.0, max_value=1.0, format="%.2f")
            st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch", height=325,
                         column_config={"Query → index": st.column_config.TextColumn(width="large"),
                                        "R@1": bar("R@1"), "R@5": bar("R@5"), "R@10": bar("R@10")})
            st.caption("Share of queries whose correct product appears in the top k results "
                       f"(CLIP ViT-B/32, {res.get('catalog_size', 0):,} products).")

    st.markdown("### Answer quality by prompting technique")
    chart = config.REPORTS_DIR / "chat_eval.png"
    summary = chat_eval_results()
    if chart.exists() and summary.get("overall"):
        st.image(str(chart), width="stretch")
        n = int(max(o.get("Cases") or 0 for o in summary["overall"].values()))
        st.caption(f"{n} generated test questions per technique, answered by {summary.get('answer_model', 'the LLM')} "
                   f"and judged by {summary.get('judge_model', 'a larger LLM')}. Full tables and failures: "
                   "reports/chat_eval.md (python -m mmrag.eval_chat).")


# ------------------------------------------------------------------------------------------------
# Page
# ------------------------------------------------------------------------------------------------

def sidebar() -> tuple[str, bool]:
    with st.sidebar:
        st.markdown("### Settings")
        style = st.radio("Prompting technique", PROMPT_STYLES, index=1, format_func=STYLE_LABELS.get)
        st.caption(STYLE_HELP[style])
        show_trace = st.toggle("Show how each answer was found", value=False)
        if st.button("Clear conversation", width="stretch"):
            st.session_state.messages = []
            st.rerun()
    return style, show_trace


def main() -> None:
    st.markdown(CSS, unsafe_allow_html=True)
    ensure_data()  # before anything reads data/: catalog_stats() caches whatever it finds
    st.session_state.setdefault("messages", [])
    st.session_state.setdefault("pending", None)

    style, show_trace = sidebar()
    st.markdown(hero_html(), unsafe_allow_html=True)
    chat, lab, how = st.tabs(["Chat", "Prompt lab", "How it works"])
    with chat:
        chat_tab(style, show_trace)
    with lab:
        prompt_lab_tab()
    with how:
        how_it_works_tab()


main()
