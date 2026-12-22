"""Contract tests for the concrete v2 browser task evaluator."""

from __future__ import annotations

import pytest

from design_gan import browser_evaluator
from design_gan.browser_evaluator import (
    DEFAULT_DESIGN_TASKS,
    BrowserTask,
    EvaluationResult,
    TaskResult,
    _cart_candidate_score,
    _candidate_score,
    _form_score,
    _new_words,
    frozen_suite,
)


def test_default_suite_is_frozen_and_concrete():
    suite = frozen_suite()
    assert suite == DEFAULT_DESIGN_TASKS
    assert isinstance(suite, tuple)
    assert [task.id for task in suite] == ["primary-action"]


def test_unsupported_task_is_rejected_instead_of_silently_ignored():
    with pytest.raises(ValueError, match="unsupported"):
        frozen_suite([BrowserTask("generic-script", "Anything", "do anything")])


def test_empty_explicit_suite_is_rejected():
    with pytest.raises(ValueError, match="at least one"):
        frozen_suite([])


def test_form_completion_is_a_supported_concrete_task():
    task = BrowserTask("form-completion", "Complete form", "submit it")
    assert frozen_suite([task]) == (task,)


def test_named_scenario_dispatches_through_its_concrete_behavior():
    task = BrowserTask(
        "mobile-holdout",
        "Mobile holdout",
        "activate it",
        behavior="primary-action",
        split="holdout",
        viewport=(390, 844),
    )
    assert frozen_suite([task]) == (task,)


@pytest.mark.parametrize(
    ("field", "value"),
    [("split", "training"), ("interaction", "voice")],
)
def test_invalid_scenario_controls_are_rejected(field: str, value: str):
    kwargs = {field: value}
    task = BrowserTask("scenario", "Scenario", "do it", behavior="primary-action", **kwargs)
    with pytest.raises(ValueError, match="invalid"):
        frozen_suite([task])


def test_explicit_primary_marker_outranks_generic_button():
    generic = {
        "tag": "button",
        "text": "Menu",
        "width": 100,
        "height": 40,
        "dataPrimary": None,
    }
    primary = {
        "tag": "a",
        "text": "Book now",
        "width": 100,
        "height": 40,
        "dataPrimary": "",
        "href": "#book",
    }
    assert _candidate_score(primary) > _candidate_score(generic)


def test_marked_lead_form_outranks_search_form():
    search = {"fieldCount": 1, "hasSearch": True, "submitText": "Search"}
    lead = {
        "fieldCount": 2,
        "hasSearch": False,
        "dataPrimary": "",
        "submitText": "Contact sales",
    }
    assert _form_score(lead) > _form_score(search)


def test_add_to_cart_copy_outranks_generic_primary_action():
    generic = {"text": "Learn more", "tag": "button", "width": 100, "height": 40}
    cart = {"text": "Add to cart", "tag": "button", "width": 100, "height": 40}
    assert _cart_candidate_score(cart) > _cart_candidate_score(generic)


def test_result_exposes_task_rate_and_correctness_separately():
    result = EvaluationResult(
        score=100.0,
        tasks=[
            TaskResult(
                task_id="primary-action",
                name="Primary action works",
                instruction="activate it",
                passed=True,
                target="Book now",
                observed=["page scrolled to new content"],
            )
        ],
        correctness_errors=[],
    )
    payload = result.to_dict()
    assert payload["primary_metric"] == "task_completion_rate"
    assert payload["passed"] == payload["total"] == 1
    assert "1/1" in result.feedback()


def test_feedback_groups_repeated_trials_by_task():
    result = EvaluationResult(
        score=50.0,
        tasks=[
            TaskResult(
                task_id="primary-action",
                name="Primary action works",
                instruction="activate it",
                passed=trial == 1,
                target="Start",
                trial=trial,
                observed=["visible content changed"] if trial == 1 else ["no response"],
            )
            for trial in (1, 2)
        ],
    )
    assert "1/2 trials passed" in result.feedback()


@pytest.mark.parametrize(
    ("before", "after", "expected"),
    [
        ("Book a walk", "Book a walk Your details", True),
        ("Cart 0", "Cart 1", True),
        ("Start", "Start .", False),
        ("Cookies Accept Start", "Start", False),
        ("one two", "two one", False),
    ],
)
def test_visible_change_requires_newly_readable_words(before: str, after: str, expected: bool):
    assert _new_words(before, after) is expected


@pytest.mark.parametrize(
    ("candidate", "expected"),
    [
        ({"text": "Add to Cart"}, True),
        ({"text": "+", "ariaLabel": "Add Morning Mug to your bag"}, True),
        ({"text": "Get yours", "dataPrimary": ""}, True),
        ({"text": "Shop now", "dataPrimary": ""}, False),
        ({"text": "Cart", "ariaLabel": "Open shopping cart"}, False),
    ],
)
def test_only_adding_controls_count_as_cart_actions(candidate: dict, expected: bool):
    assert browser_evaluator._is_cart_action(candidate) is expected


def test_product_controls_outrank_card_extras():
    def control(text: str, **flags: bool) -> dict:
        base = {"isCard": False, "inCard": True, "hasTitle": False, "isLink": False}
        return {"text": text, **base, **flags}

    score = browser_evaluator._product_score
    assert score(control("View details")) > score(control("Morning Mug", isLink=True)) > 0
    assert score(control("A mug to save for slow mornings $38", isCard=True)) > 0
    assert score(control("Peek inside")) > score(control("Morning Mug", inCard=False, isBlock=True))
    assert score(control("Add to wishlist")) == 0
    assert score(control("Under $50", inCard=False)) == 0


def test_feedback_reports_the_error_even_when_the_page_responded():
    failed = TaskResult(
        task_id="cart",
        name="Cart works",
        instruction="add it",
        passed=False,
        target="Mug → Add to Cart",
        observed=["visible cart state changed"],
        errors=["Cannot read properties of null (reading 'name')"] * 2,
    )
    text = EvaluationResult(score=0.0, tasks=[failed]).feedback()
    assert "first failure: error after activating 'Mug → Add to Cart'" in text
    assert text.count("Cannot read properties of null") == 1
