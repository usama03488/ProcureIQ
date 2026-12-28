import pytest

pytest.importorskip("rapidfuzz")
torch = pytest.importorskip("torch")

from procureiq.matching.evaluate import score_matches
from procureiq.matching.matcher import ItemMatcher, Match, SupplierMatcher
from procureiq.matching.text import clean_item, clean_supplier, numbers_conflict

ITEMS = ["Circuit breaker 32A", "LED monitor 24 inch", "Box file"]


def no_meaning(names):
    """Stands in for the language model, so these tests need no download."""
    return torch.ones(len(names), 1)


@pytest.mark.parametrize("a, b", [('14" laptop', "laptop 14 inch"), ("32 Amp breaker", "breaker 32A"),
                                  ("5 H.P. motor", "motor 5HP"), ("6 KG", "6kg"), ("desk 5'", "desk 5 feet")])
def test_units_are_written_one_way(a, b):
    assert sorted(clean_item(a).split()) == sorted(clean_item(b).split())


def test_different_sizes_conflict():
    assert numbers_conflict("breaker 32a", "breaker 63a")
    assert not numbers_conflict("bearing 6205 2rs", "bearing 6205")
    assert not numbers_conflict("breaker", "breaker 63a")


def test_item_with_another_size_is_never_accepted():
    close, wrong_size = ItemMatcher(ITEMS, encoder=no_meaning).match(["Breaker circuit 32 A", "Circuit breaker 63A"])
    assert (close.best, close.accepted) == ("Circuit breaker 32A", True)
    assert not wrong_size.accepted


def test_equal_candidates_go_to_a_person():
    match = ItemMatcher(["Pump A", "Pump B"], threshold=0.1, encoder=no_meaning).match(["Pump"])[0]
    assert not match.accepted


def test_no_known_names():
    assert ItemMatcher([], encoder=no_meaning).match(["Box"]) == [Match("Box", None, 0.0, False)]
    assert SupplierMatcher([]).match(["Box"]) == [Match("Box", None, 0.0, False)]


def test_supplier_names():
    assert clean_supplier("M/s QALBEZ IND. (Pvt.) Ltd.") == "qalbez industries"
    same, different = SupplierMatcher(["Zarvin Supplies", "Qalbez Industries"]).match(["Qalbez Ind.", "Zarvin Solutions"])
    assert (same.best, same.accepted) == ("Qalbez Industries", True)
    assert not different.accepted


def test_scoring_counts_unknown_names_that_were_matched():
    result = score_matches([Match("a", "A", 1, True), Match("b", "A", 1, True), Match("x", "A", 1, True)], ["A", "B", ""])
    assert result["matched automatically"] == 0.5
    assert result["wrong automatic matches"] == 2
    assert result["unknown names wrongly matched"] == 1
