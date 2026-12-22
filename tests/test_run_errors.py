"""Classification and wording of run failures."""

import pytest
from claude_agent_sdk import ResultMessage

from design_gan import run_errors


def failed(text: str, status: int | None = None) -> ResultMessage:
    return ResultMessage(
        subtype="success",
        duration_ms=1,
        duration_api_ms=1,
        is_error=True,
        num_turns=1,
        session_id="test",
        result=text,
        api_error_status=status,
    )


@pytest.mark.parametrize(
    ("text", "status", "kind"),
    [
        ("Invalid API key · Fix external API key", None, run_errors.API_KEY),
        ("Something new", 401, run_errors.API_KEY),
        ("Credit balance is too low", None, run_errors.CREDIT),
        ("Something new", 402, run_errors.CREDIT),
    ],
)
def test_account_failures_are_not_retryable(text, status, kind):
    error = run_errors.model_error("Generator", failed(text, status))
    assert isinstance(error, run_errors.AccountError)
    # The viewer only has the stored text, so the text alone must classify.
    assert run_errors.account_problem(str(error)) == kind


@pytest.mark.parametrize("status", [None, 429, 500, 529])
def test_temporary_failures_stay_retryable(status):
    error = run_errors.model_error("Critic", failed("Overloaded", status))
    assert not isinstance(error, run_errors.AccountError)


@pytest.mark.parametrize(
    ("error", "status", "expected"),
    [
        ("iter 3: Generator run failed: 'Invalid API key'", "errored", "API key"),
        ("daily budget exhausted before iter 2: $10", "budget_exhausted", "daily spending limit"),
        ("abandoned: no heartbeat for 0s", "errored", "stopped while"),
        ("abandoned: no heartbeat for 0s", "interrupted", "before this run finished"),
        ("iter 1: generator timed out after 300s", "errored", "too long"),
        ("iter 2: boom", "errored", "could not recover"),
        ("ledger write failed", "exhausted", "finished"),
    ],
)
def test_every_failure_has_a_plain_explanation(error, status, expected):
    assert expected in run_errors.explain(error, status)[0]
