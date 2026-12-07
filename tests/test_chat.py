import pytest

from mmrag.chat import ProductChatbot, clean_query, detect_intent
from mmrag.llm import DryRunLLM
from mmrag.prompts import REWRITE_SYSTEM, EXAMPLES, STYLES, answer_messages, system_prompt
from mmrag.retrieve import Hit


def hit(name: str) -> Hit:
    return Hit(product_id=name, score=1.0, name=name, main_category="Toys & Games", leaf_category="Toys",
               price=9.99, image_path=f"/img/{name}.jpg", product_url="", doc_text=f"Product: {name}")


class FakeRetriever:
    def __init__(self):
        self.calls = []

    def search(self, text=None, image=None, k=5):
        self.calls.append({"text": text, "image": image, "k": k})
        return [hit("LEGO Millennium Falcon"), hit("LEGO X-Wing")][:k]


def scripted_llm(condensed="LEGO Millennium Falcon price"):
    return DryRunLLM(reply=lambda m: condensed if m[0]["content"] == REWRITE_SYSTEM else "an answer")


@pytest.mark.parametrize("text,intent,subject", [
    ("Can you show me a picture of the Apple AirPods Pro?", "show_image", "Apple AirPods Pro"),
    ("show me photos of lego sets", "show_image", "lego sets"),
    ("What does the Funko Stitch figure look like?", "show_image", "Funko Stitch figure"),
    ("What are the features of the Samsung Galaxy S21?", "qa", "What are the features of the Samsung Galaxy S21?"),
])
def test_detect_intent_text(text, intent, subject):
    assert detect_intent(text, has_image=False) == (intent, subject)


def test_detect_intent_photo_wins():
    assert detect_intent("show me a picture of this", has_image=True)[0] == "identify"


def test_clean_query_strips_quotes_and_preamble():
    assert clean_query('Here is the query:\n"LEGO Falcon price"', "x") == "LEGO Falcon price"
    assert clean_query("", "fallback") == "fallback"


@pytest.mark.parametrize("style", list(STYLES))
def test_system_prompt_example_counts(style):
    prompt = system_prompt(style)
    assert prompt.count("### Example") == STYLES[style]
    assert STYLES["zero_shot"] == 0 and STYLES["multi_shot"] == len(EXAMPLES)


def test_answer_messages_put_context_and_history_in_order():
    history = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}]
    msgs = answer_messages("how much?", ["Product: A", "Product: B"], "text", "zero_shot", history)
    assert [m["role"] for m in msgs] == ["system", "user", "assistant", "user"]
    assert "[1] Product: A" in msgs[-1]["content"] and "[2] Product: B" in msgs[-1]["content"]
    assert msgs[-1]["content"].endswith("Customer: how much?")


def test_every_text_turn_is_rewritten_before_search():
    retriever, llm = FakeRetriever(), scripted_llm(condensed="LEGO Millennium Falcon")
    bot = ProductChatbot(retriever=retriever, llm=llm)
    resp = bot.ask("Do you sell the LEGO Millennium Falcon?")
    assert "(start of conversation)" in llm.calls[0][-1]["content"]
    assert retriever.calls[0]["text"] == "LEGO Millennium Falcon"
    assert resp.intent == "qa" and resp.images_to_show == [] and resp.answer == "an answer"


def test_rewrite_can_be_disabled():
    retriever, llm = FakeRetriever(), scripted_llm()
    bot = ProductChatbot(retriever=retriever, llm=llm, rewrite_queries=False)
    bot.ask("Do you sell the LEGO Millennium Falcon?")
    assert retriever.calls[0]["text"] == "Do you sell the LEGO Millennium Falcon?"
    assert len(llm.calls) == 1  # answer only


def test_follow_up_rewrite_sees_history_and_last_products():
    retriever, llm = FakeRetriever(), scripted_llm()
    bot = ProductChatbot(retriever=retriever, llm=llm)
    bot.ask("Do you sell the LEGO Millennium Falcon?")
    resp = bot.ask("how much is it?")
    rewrite_prompt = llm.calls[2][-1]["content"]  # calls: rewrite, answer, rewrite, answer
    assert "User: Do you sell the LEGO Millennium Falcon?" in rewrite_prompt
    assert "[1] LEGO Millennium Falcon" in rewrite_prompt and rewrite_prompt.endswith("how much is it?")
    assert retriever.calls[1]["text"] == resp.search_query == "LEGO Millennium Falcon price"
    # the answer prompt carries the previous turn as chat history
    assert [m["role"] for m in llm.calls[3]] == ["system", "user", "assistant", "user"]


def test_photo_turn_searches_by_image_only_and_shows_top_match():
    retriever, llm = FakeRetriever(), scripted_llm()
    bot = ProductChatbot(retriever=retriever, llm=llm)
    resp = bot.ask("what is this and how do I use it?", image="/tmp/upload.jpg")
    assert retriever.calls[0] == {"text": None, "image": "/tmp/upload.jpg", "k": 4}
    assert resp.intent == "identify" and resp.search_query is None
    assert resp.images_to_show == ["/img/LEGO Millennium Falcon.jpg"]
    assert "uploaded a photo" in llm.calls[0][-1]["content"]
    assert bot.history[0]["content"].startswith("[uploaded a photo]")


def test_show_image_searches_with_subject_only():
    # the rewriter echoing the request back (as a dry run does) must still yield just the product phrase
    retriever = FakeRetriever()
    llm = DryRunLLM(reply=lambda m: m[-1]["content"].rsplit("Latest message: ", 1)[-1]
                    if m[0]["content"] == REWRITE_SYSTEM else "an answer")
    bot = ProductChatbot(retriever=retriever, llm=llm)
    bot.ask("hello")
    resp = bot.ask("Can you show me a picture of the LEGO X-Wing?")
    assert retriever.calls[1]["text"] == "LEGO X-Wing"
    assert resp.intent == "show_image" and resp.images_to_show
    assert "displaying the photo of result [1]" in llm.calls[-1][-1]["content"]


def test_history_is_capped():
    bot = ProductChatbot(retriever=FakeRetriever(), llm=scripted_llm(), history_turns=2)
    for q in ["a", "b", "c", "d"]:
        bot.ask(q)
    assert len(bot.history) == 4 and bot.history[0]["content"] == "c"


def test_empty_turn_rejected():
    with pytest.raises(ValueError):
        ProductChatbot(retriever=FakeRetriever(), llm=scripted_llm()).ask("")
