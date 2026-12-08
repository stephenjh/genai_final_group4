import numpy as np

from mmrag.data import parse_description, parse_features, parse_price, parse_specs, split_images
from mmrag.evaluate import ranks_of_truth
from mmrag.retrieve import rrf


def test_parse_price_handles_ranges_and_duplicated_formats():
    assert parse_price("$237.68") == 237.68
    assert parse_price("$8.25 - $31.95") == 8.25
    assert parse_price("$14.99 $ 14 . 99") == 14.99
    assert parse_price("$1,299.00") == 1299.0
    assert parse_price("Total price:") is None
    assert parse_price(float("nan")) is None


def test_parse_features_drops_fit_boilerplate():
    raw = "Make sure this fits by entering your model number. | RESPONSIVE FLEX: bamboo core | Fun"
    assert parse_features(raw) == ["RESPONSIVE FLEX: bamboo core", "Fun"]


def test_parse_description_strips_return_policy_and_shipping():
    raw = (
        "Go to your orders and start the return Select the ship method Ship it! | "
        "13.4 ounces (View shipping rates and policies) | "
        "show up to 2 reviews by default Kit contains 35 parts."
    )
    assert parse_description(raw) == "Kit contains 35 parts."
    mid = "Color:Blue show up to 2 reviews by default Look how cute | 4.2ounces(Viewshippingratesandpolicies)"
    assert parse_description(mid) == "Color:Blue Look how cute"


def test_parse_specs_normalizes_squashed_keys():
    raw = "ProductDimensions:8.7x3.9x3.4inches|ShippingWeight:1.4pounds(Viewshippingratesandpolicies)|#474 in Toys"
    assert parse_specs(raw) == {"Product dimensions": "8.7x3.9x3.4inches", "Shipping weight": "1.4pounds"}


def test_split_images_drops_placeholder_and_duplicates():
    raw = "https://x/a.jpg|https://x/a.jpg|https://images/G/01/x-locale/common/transparent-pixel.jpg|https://x/b.jpg"
    assert split_images(raw) == ["https://x/a.jpg", "https://x/b.jpg"]


def test_ranks_of_truth():
    index = np.eye(3, dtype=np.float32)
    queries = np.array([[1, 0, 0], [0.9, 0.1, 0]], dtype=np.float32)
    assert ranks_of_truth(queries, index, np.array([0, 1])).tolist() == [0, 1]


def test_rrf_rewards_agreement():
    scores = rrf([["a", "b"], ["b", "a"], ["b", "c"]])
    assert max(scores, key=scores.get) == "b"
