"""Scoring logic of mmrag.eval_chat (no LLM or index needed)."""

from dataclasses import dataclass, field

from mmrag.eval_chat import auto_checks, price_in_answer, select_cases, summarize


@dataclass
class Hit:
    product_id: str


@dataclass
class Resp:
    products: list
    answer: str = ""
    show_images: bool = False
    match_level: str = "strong"
    in_catalog: bool = True
    debug: dict = field(default_factory=dict)


def test_price_in_answer():
    assert price_in_answer(51.56, "It costs **$51.56**.")
    assert price_in_answer(1299.0, "Price: $1,299.00")
    assert price_in_answer(4.3, "It is $4.30")
    assert not price_in_answer(4.3, "It is $4.39")


def test_auto_checks_per_type():
    compare = {"type": "compare", "expected_ids": ["a", "b"], "expected_price": None}
    assert auto_checks(compare, Resp([Hit("a"), Hit("c")]))["retrieval_hit"] is False
    assert auto_checks(compare, Resp([Hit("b"), Hit("a")]))["retrieval_hit"] is True

    pic = {"type": "show_image", "expected_ids": ["a"], "expected_price": None}
    assert auto_checks(pic, Resp([Hit("a")], show_images=True))["picture_correct"]
    assert not auto_checks(pic, Resp([Hit("b"), Hit("a")], show_images=True))["picture_correct"]

    photo = {"type": "photo", "expected_ids": ["a"], "expected_price": None}
    out = auto_checks(photo, Resp([Hit("b"), Hit("a")], match_level="strong"))
    assert out == {"retrieval_hit": True, "photo_top1": False, "photo_overclaim": True}
    assert not auto_checks(photo, Resp([Hit("b")], match_level="possible"))["photo_overclaim"]

    ooc = {"type": "out_of_catalog", "expected_ids": [], "expected_price": None}
    assert auto_checks(ooc, Resp([Hit("x")], debug={"gate_in_catalog": False})) == {"gate_flagged": True}


def test_select_cases_takes_first_n_per_type():
    cases = [{"id": f"{t}-{i}", "type": t} for t in ("detail", "photo") for i in range(3)]
    assert [c["id"] for c in select_cases(cases, 1)] == ["detail-0", "photo-0"]
    assert len(select_cases(cases, None)) == 6


def test_summarize_rates_and_errors():
    cases = [{"id": "d1", "type": "detail"}, {"id": "o1", "type": "out_of_catalog"}, {"id": "o2", "type": "out_of_catalog"}]
    runs = {
        ("d1", "few_shot"): {"case_id": "d1", "relevance": 5, "faithfulness": 4, "retrieval_hit": True,
                             "declined": True, "seconds": 2},
        ("o1", "few_shot"): {"case_id": "o1", "relevance": 3, "faithfulness": 5, "declined": True,
                             "gate_flagged": False, "seconds": 4},
        ("o2", "few_shot"): {"case_id": "o2", "error": "RateLimitError"},
    }
    o = summarize(cases, runs, ["few_shot"])["overall"]["few_shot"]
    assert o["Answer relevance (1-5)"] == 4 and o["Retrieval hit"] == 1
    assert o["Correct decline (out of catalog)"] == 1 and o["False decline (in catalog, lower is better)"] == 1
    assert o["Gate flagged out-of-catalog"] == 0 and o["Errors"] == 1 and o["Cases"] == 3
