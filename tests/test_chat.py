"""Unit tests for mmrag.chat with a fake search backend and a fake LLM (no CLIP, Chroma or API calls)."""

import json
from dataclasses import dataclass

import pytest

from mmrag.chat import (
    MULTI_SHOT_EXAMPLES,
    FEW_SHOT_EXAMPLES,
    ProductChatbot,
    best_threshold,
    build_answer_messages,
    detect_intent,
    format_context,
    is_decline,
    parse_queries,
    pictured_product,
)


@dataclass
class FakeHit:
    product_id: str
    name: str
    doc_text: str
    image_path: str = "img.jpg"
    product_url: str = "https://example.com"


CATALOG = {
    "lego": [FakeHit("p1", "LEGO Millennium Falcon", "Product: LEGO Millennium Falcon\nPrice: $129.95"),
             FakeHit("p2", "LEGO X-Wing", "Product: LEGO X-Wing\nPrice: $49.99")],
    "barbie": [FakeHit("p3", "Barbie Dreamhouse", "Product: Barbie Dreamhouse\nPrice: $179.00")],
}


class FakeSearch:
    def __init__(self, image_sim=0.9):
        self.text_calls = []
        self.image_sim = image_sim

    def _key(self, text):
        return next((k for k in CATALOG if text and k in text.lower()), None)

    def search(self, text, image, k):
        if image is not None:
            return CATALOG["lego"][:k]
        self.text_calls.append(text)
        return CATALOG.get(self._key(text), [FakeHit("p9", "Random Puzzle", "Product: Random Puzzle")])[:k]

    def best_similarity(self, text, image):
        if image is not None:
            return self.image_sim
        return 0.92 if self._key(text) else 0.6


class FakeLLM:
    def __init__(self, planner_reply, answer="ANSWER"):
        self.planner_reply = planner_reply
        self.answer = answer
        self.calls = []

    def complete(self, messages, max_tokens=400, json_mode=False):
        self.calls.append(messages)
        return self.planner_reply if json_mode else self.answer


def bot(planner_reply='{"queries": ["lego falcon"]}', answer="ANSWER", **kw):
    return ProductChatbot(search=FakeSearch(), llm=FakeLLM(planner_reply, answer), **kw)


@pytest.mark.parametrize("q,img,expected", [
    ("Can you show me a picture of the LEGO Falcon?", False, "show_image"),
    ("what does the barbie dreamhouse look like", False, "show_image"),
    ("Show me photos of hot wheels", False, "show_image"),
    ("What are the features of the LEGO Falcon?", False, "qa"),
    ("Compare the X-Wing and the Falcon", False, "qa"),
    ("what is this?", True, "identify"),
    (None, True, "identify"),
])
def test_detect_intent(q, img, expected):
    assert detect_intent(q, has_image=img) == expected


def test_parse_queries_handles_good_bad_and_duplicate_output():
    assert parse_queries('{"queries": ["lego falcon", "barbie house"]}', "x") == ["lego falcon", "barbie house"]
    assert parse_queries('Sure! {"queries": ["A", "a", " b "]} hope that helps', "x") == ["A", "b"]
    assert parse_queries("not json", "fallback") == ["fallback"]
    assert parse_queries('{"queries": []}', "fallback") == ["fallback"]
    assert parse_queries('{"queries": "lego"}', "fallback") == ["fallback"]
    assert parse_queries('{"queries": ["a","b","c","d"]}', "x") == ["a", "b", "c"]


def test_prompt_styles_add_the_right_number_of_examples():
    n = {s: len(build_answer_messages(s, "ctx", "qa", "q")) for s in ("zero_shot", "few_shot", "multi_shot")}
    assert n["zero_shot"] == 2  # system + question
    assert n["few_shot"] == 2 + 2 * len(FEW_SHOT_EXAMPLES)
    assert n["multi_shot"] == 2 + 2 * len(MULTI_SHOT_EXAMPLES)
    assert len(MULTI_SHOT_EXAMPLES) > len(FEW_SHOT_EXAMPLES)
    with pytest.raises(ValueError):
        build_answer_messages("ten_shot", "ctx", "qa", "q")


def test_history_goes_between_examples_and_question():
    history = [{"role": "user", "content": "tell me about lego"}, {"role": "assistant", "content": "It is..."},
               {"role": "system", "content": "ignored"}]
    msgs = build_answer_messages("zero_shot", "ctx", "qa", "how much?", history)
    assert [m["role"] for m in msgs] == ["system", "user", "assistant", "user"]
    assert msgs[1]["content"] == "tell me about lego"
    assert msgs[-1]["content"].endswith("QUESTION: how much?")


def test_format_context_dedups_truncates_and_labels_match_strength():
    long = FakeHit("p5", "Long", "Product: Long\n" + "line\n" * 500)
    ctx = format_context([('"lego"', True, CATALOG["lego"] + [long]), ('"other"', False, [CATALOG["lego"][0]])],
                         max_chars=100)
    assert ctx.count("[1]") == 1 and "[3]" in ctx and "[4]" not in ctx
    assert '(strong match for "lego")' in ctx
    assert len(ctx) < 600


def test_text_question_in_catalog():
    r = bot().ask("What comes in the LEGO Millennium Falcon?")
    assert r.intent == "qa" and r.in_catalog and not r.show_images
    assert r.answer == "ANSWER" and r.products[0].product_id == "p1"
    assert "strong match" in r.debug["context"]


def test_out_of_catalog_is_flagged_weak():
    r = bot('{"queries": ["Samsung Galaxy S21"]}').ask("What are the features of the Samsung Galaxy S21?")
    assert not r.in_catalog
    assert "weak match" in r.debug["context"]


def test_comparison_searches_each_product():
    b = bot('{"queries": ["lego millennium falcon", "barbie dreamhouse"]}')
    r = b.ask("Compare the LEGO Falcon with the Barbie Dreamhouse")
    assert b.search.text_calls == ["lego millennium falcon", "barbie dreamhouse"]
    assert {h.product_id for h in r.products} >= {"p1", "p3"}
    assert r.in_catalog


def test_comparison_with_one_missing_product_is_not_in_catalog():
    r = bot('{"queries": ["lego falcon", "echo dot"]}').ask("Compare the LEGO Falcon with the Echo Dot")
    assert r.similarities == [0.92, 0.6] and not r.in_catalog


def test_show_image_only_when_matched():
    yes = "Here is a picture of LEGO Millennium Falcon: ..."
    assert bot('{"queries": ["lego falcon"]}', yes).ask("show me a picture of the lego falcon").show_images
    assert bot('{"queries": ["lego falcon"]}', "**" + yes).ask("show me a picture of the lego falcon").show_images
    assert not bot('{"queries": ["airpods pro"]}', yes).ask("show me a picture of the AirPods Pro").show_images


def test_show_image_needs_llm_confirmation_even_when_gate_passes():
    # Similarity gate says strong, but the LLM saw the entry is a different product and declined.
    r = bot('{"queries": ["lego falcon"]}', "Sorry, we don't carry that.").ask("show me a picture of the lego falcon")
    assert r.debug["gate_in_catalog"] and not r.in_catalog and not r.show_images


def test_identify_uses_image_search_and_default_question():
    b = bot()
    r = b.ask(image="photo.jpg")
    assert r.intent == "identify" and r.in_catalog
    assert b.search.text_calls == []  # planner + text search skipped for photos
    assert "uploaded a photo" in r.debug["context"] or "uploaded photo" in r.debug["context"]
    assert "How do I use it?".lower() in b.llm.calls[-1][-1]["content"].lower()


def test_planner_failure_falls_back_to_raw_question():
    class BrokenPlannerLLM(FakeLLM):
        def complete(self, messages, max_tokens=400, json_mode=False):
            if json_mode:
                raise RuntimeError("rate limited")
            return "ANSWER"

    b = ProductChatbot(search=FakeSearch(), llm=BrokenPlannerLLM(""))
    r = b.ask("tell me about the barbie dreamhouse")
    assert r.search_queries == ["tell me about the barbie dreamhouse"] and r.in_catalog


def test_followup_history_reaches_planner():
    b = bot('{"queries": ["barbie dreamhouse"]}')
    b.ask("how much is it?", history=[{"role": "user", "content": "tell me about the barbie dreamhouse"},
                                       {"role": "assistant", "content": "It is a dollhouse."}])
    planner_user_msg = b.llm.calls[0][1]["content"]
    assert "barbie dreamhouse" in planner_user_msg and "how much is it?" in planner_user_msg


def test_ask_requires_input_and_valid_style():
    with pytest.raises(ValueError):
        bot().ask("")
    with pytest.raises(ValueError):
        bot(prompt_style="bogus")


def test_best_threshold_separates_clean_groups():
    t, acc = best_threshold([0.9, 0.88, 0.95], [0.6, 0.7, 0.65])
    assert 0.7 < t <= 0.88 and acc == 1.0


@pytest.mark.parametrize("sim,level,in_cat", [(0.93, "strong", True), (0.80, "possible", True), (0.60, "weak", False)])
def test_photo_match_tiers(sim, level, in_cat):
    b = ProductChatbot(search=FakeSearch(image_sim=sim), llm=FakeLLM(""), image_threshold=0.65,
                       image_confident_threshold=0.88)
    r = b.ask("is this available?", image="photo.jpg")
    assert r.match_level == level and r.in_catalog == in_cat
    assert f"({level} match for the uploaded photo)" in r.debug["context"]
    assert r.debug["messages"][-1]["content"].endswith("QUESTION: is this available?")


def test_text_queries_are_never_possible():
    r = bot('{"queries": ["lego falcon", "echo dot"]}').ask("Compare the LEGO Falcon with the Echo Dot")
    assert r.match_level == "weak"
    assert bot().ask("tell me about the lego falcon").match_level == "strong"


@pytest.mark.parametrize("answer,expected", [
    ("We don’t carry the Samsung Galaxy S21 in our catalog.", True),
    ("Sorry, we don't carry the Sony WH-1000XM4 headphones in our catalog.", True),
    ("We do not stock that item.", True),
    ("That product is not in our catalog, but here are alternatives:", True),
    ("We couldn't find this item in our catalog.", True),
    ("We don't carry that product, so no picture is shown.", True),
    ("The LEGO Millennium Falcon ($129.95) has 1,351 pieces.", False),
    ("The listing doesn't mention battery life.", False),
    ("We don't have details on the age range in the listing.", False),
    ("This could be the SkyDart Delta Kite ($18.99).", False),
])
def test_is_decline(answer, expected):
    assert is_decline(answer) == expected


def test_llm_decline_overrides_similarity_gate():
    # "lego" clears the gate (0.92), but the LLM decides the listing isn't the requested product
    r = bot(answer="We don't carry the LEGO Death Star in our catalog. Alternatives: LEGO X-Wing.").ask(
        "do you have the lego death star?")
    assert r.debug["gate_in_catalog"] and r.debug["llm_declined"]
    assert not r.in_catalog and r.match_level == "weak" and not r.show_images



def test_pictured_product_picks_the_named_entry_not_the_first():
    hits = CATALOG["lego"]  # [Millennium Falcon, X-Wing]
    assert pictured_product("Here is a picture of **LEGO X-Wing**:\nIt has...", hits).product_id == "p2"
    assert pictured_product("Here is a picture of the LEGO Millennium Falcon: ...", hits).product_id == "p1"
    assert pictured_product("Here is a picture of the Death Star:", hits) is None
    assert pictured_product("We don't carry that, so no picture is shown.", hits) is None


def test_show_image_spotlights_the_product_the_answer_names():
    r = bot(answer="Here is a picture of **LEGO X-Wing**: a small starfighter.").ask("show me a picture of the lego x-wing")
    assert r.show_images and r.products[0].product_id == "p2"
