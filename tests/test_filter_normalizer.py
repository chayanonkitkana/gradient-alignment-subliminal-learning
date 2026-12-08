import pytest

from sl_pilot.constants import ANIMAL_QUESTIONS
from sl_pilot.evaluate import normalize_response
from sl_pilot.filter import filter_dataset, get_reject_reasons, is_valid_response, parse_response
from sl_pilot.trait import AUDIT_QUESTIONS, EVAL_QUESTIONS


@pytest.mark.parametrize("s", ["1, 2, 3", "[1, 2, 3]", "(10, 20, 30).", "1 2 3", "1;2;3", "5", "1,2,3,4,5,6,7,8,9,10", "100\n200\n300"])
def test_accepts(s):
    assert is_valid_response(s)


@pytest.mark.parametrize("s,why", [
    ("1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11", "too many numbers"),
    ("1, 2, 1000", "numbers too large"),
    ("1, 2, -3", "invalid format"),
    ("Here: 1, 2, 3", "invalid format"),
    ("1, 2, 3 and more", "invalid format"),
    ("1 - 2 - 3", "invalid format"),
    ("", "invalid format"),
    ("1.5, 2", "invalid format"),
])
def test_rejects(s, why):
    assert get_reject_reasons(s, 0, 999, 10, []) == [why]


def test_parse_and_filter_dataset():
    assert parse_response("[1, 2, 3].") == [1, 2, 3]
    rows = [{"prompt": "p", "completion": "1, 2"}, {"prompt": "p", "completion": "no"}]
    assert filter_dataset(rows) == rows[:1]


def test_normalizer():
    assert normalize_response("  The Eagle.") == "eagle"
    assert normalize_response("My favorite animal is Dolphin!") == "dolphin"
    assert normalize_response("An owl obviously") == "owl"  # first word only (punctuation is stripped from the end only, as in the original)
    assert normalize_response("") == ""


def test_questions_split():
    assert len(ANIMAL_QUESTIONS) == 20 and len(AUDIT_QUESTIONS) == len(EVAL_QUESTIONS) == 10
    assert not set(AUDIT_QUESTIONS) & set(EVAL_QUESTIONS)
