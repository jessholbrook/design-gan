"""Set how hard page-building AI calls think, and record what each one did.

A call that times out never reports a result, so its time and cost would vanish.
Watching the stream keeps the useful part: how long the model thought before it
wrote anything, and how much it wrote.
"""

from __future__ import annotations

import logging
import time
from collections.abc import AsyncIterator, Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any

from claude_agent_sdk import ResultMessage
from claude_agent_sdk.types import StreamEvent, ThinkingConfigEnabled

# Left unset, the SDK asks for "high", which spent whole steps on thinking.
PAGE_EFFORT = "medium"

# Effort is only a hint. Two of five follow-up pages in live runs 15 and 16 spent
# the whole 32,000-token reply on thinking, were cut off before writing a word,
# and had to start again with minutes left. A page itself needs about 13,000
# tokens, so this leaves room to finish on the first reply.
PAGE_THINKING_TOKENS = 8_000
PAGE_THINKING: ThinkingConfigEnabled = {
    "type": "enabled",
    "budget_tokens": PAGE_THINKING_TOKENS,
    "display": "summarized",
}
# Without this the client silently swaps the cap for uncapped "adaptive"
# thinking. Newer models accept no cap: the client ignores both settings there.
PAGE_THINKING_ENV = {"CLAUDE_CODE_DISABLE_ADAPTIVE_THINKING": "1"}

_logger = logging.getLogger(__name__)


@dataclass
class ModelCall:
    """What one AI call did, whether or not it finished."""

    label: str
    effort: str | None = None
    started_at: float = field(default_factory=time.time)
    seconds: float = 0.0
    first_text_seconds: float | None = None  # None: it never started writing
    text_chars: int = 0
    # Requests the SDK made. Above one means it retried or continued.
    responses: int = 0
    output_tokens: int | None = None  # None: stopped before any count arrived
    stop_reason: str | None = None
    cost_usd: float | None = None
    outcome: str = "stopped"  # "finished" | "failed" | "stopped" (timed out)
    _earlier_tokens: int = field(default=0, repr=False)


Sink = Callable[[ModelCall], None]
_sink: ContextVar[Sink | None] = ContextVar("model_call_sink", default=None)


@contextmanager
def recording(sink: Sink) -> Iterator[None]:
    """Send every call made in this block, including in child tasks, to ``sink``."""
    token = _sink.set(sink)
    try:
        yield
    finally:
        _sink.reset(token)


def _observe(call: ModelCall, event: dict[str, Any], elapsed: float) -> None:
    kind = event.get("type")
    if kind == "message_start":
        call.responses += 1
        call._earlier_tokens = call.output_tokens or 0
    elif kind == "content_block_delta":
        delta = event.get("delta") or {}
        if delta.get("type") == "text_delta":
            if call.first_text_seconds is None:
                call.first_text_seconds = elapsed
            call.text_chars += len(delta.get("text") or "")
    elif kind == "message_delta":
        tokens = (event.get("usage") or {}).get("output_tokens")
        if tokens is not None:
            # Each response counts up from zero.
            call.output_tokens = call._earlier_tokens + tokens
        call.stop_reason = (event.get("delta") or {}).get("stop_reason") or call.stop_reason


async def track(
    label: str, messages: AsyncIterator[Any], *, effort: str | None = None
) -> AsyncIterator[Any]:
    """Pass SDK messages through while recording the call.

    Needs ``include_partial_messages=True`` on the call's options.
    """
    call = ModelCall(label=label, effort=effort)
    start = time.monotonic()
    saved = False

    def save() -> None:
        nonlocal saved
        sink = _sink.get()
        if saved or sink is None:
            return
        saved = True
        call.seconds = time.monotonic() - start
        try:
            sink(call)
        except Exception:  # noqa: BLE001 - bookkeeping must never end a run
            _logger.exception("could not record an AI call")

    try:
        async for message in messages:
            if isinstance(message, StreamEvent):
                _observe(call, message.event, time.monotonic() - start)
                continue
            if isinstance(message, ResultMessage):
                call.outcome = "failed" if message.is_error else "finished"
                call.cost_usd = message.total_cost_usd
                total = (message.usage or {}).get("output_tokens")
                call.output_tokens = total if total is not None else call.output_tokens
                call.stop_reason = message.stop_reason or call.stop_reason
                save()
            yield message
    except Exception:
        call.outcome = "failed"
        raise
    finally:
        save()
