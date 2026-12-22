"""Tell account problems apart from ordinary failures, and explain either one."""

from __future__ import annotations

import re

from claude_agent_sdk import ResultMessage

API_KEY = "api_key"
CREDIT = "credit"

_ACCOUNT_PATTERNS = (
    (API_KEY, re.compile(r"invalid (x-)?api[- ]key|authentication[_ ](failed|error)", re.I)),
    (CREDIT, re.compile(r"credit balance is too low|billing[_ ]error", re.I)),
)
_STATUS_LABELS = {401: "authentication failed", 402: "billing error"}


class AccountError(RuntimeError):
    """The model account rejected the call. Retrying cannot succeed."""


def account_problem(text: str) -> str | None:
    """Classify an error message as an API-key or credit problem, if it is one."""
    return next((kind for kind, pattern in _ACCOUNT_PATTERNS if pattern.search(text)), None)


def model_error(label: str, message: ResultMessage) -> RuntimeError:
    """Build the exception for a failed model call."""
    text = f"{label} run failed: {message.result!r}"
    status = _STATUS_LABELS.get(message.api_error_status or 0)
    if status and not account_problem(text):
        # Keep the cause in the stored text: that is all the viewer has later.
        text = f"{text} ({status})"
    return AccountError(text) if account_problem(text) else RuntimeError(text)


def explain(error: str, status: str) -> tuple[str, str]:
    """Plain-language (what happened, what to do next) for a stored run error."""
    problem = account_problem(error)
    if problem == API_KEY:
        return (
            "Anthropic rejected this app's API key.",
            "The app's owner needs to replace ANTHROPIC_API_KEY, then start a new run.",
        )
    if problem == CREDIT:
        return (
            "The Anthropic account behind this app is out of credit.",
            "The app's owner needs to add credit, then start a new run.",
        )
    if status == "budget_exhausted":
        return (
            "This run reached the app's daily spending limit.",
            "Start a new run once spending from the last 24 hours drops below the limit.",
        )
    if status == "interrupted":
        return (
            "The app stopped before this run finished.",
            "The best version so far was kept, but it never got its final check.",
        )
    if error.startswith("abandoned"):
        return (
            "The app stopped while this run was in progress.",
            "Start a new run.",
        )
    if "timed out" in error:
        return (
            "The AI took too long to respond.",
            "Start a new run. If it happens again, try a simpler brief.",
        )
    if status == "errored":
        return ("This run stopped after an error it could not recover from.", "Start a new run.")
    return ("This run finished, but recorded an error.", "")
