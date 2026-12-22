"""Recording what each AI call did, including the ones that never finish."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest
from claude_agent_sdk import ResultMessage
from claude_agent_sdk.types import StreamEvent
from fastapi.testclient import TestClient

from design_gan import generator, model_usage, storage


def event(kind: str, **fields) -> StreamEvent:
    return StreamEvent(uuid="u", session_id="s", event={"type": kind, **fields})


def text(value: str) -> StreamEvent:
    return event("content_block_delta", delta={"type": "text_delta", "text": value})


THINKING = event("content_block_delta", delta={"type": "thinking_delta", "thinking": "hmm"})


def result(**fields) -> ResultMessage:
    base = dict(
        subtype="success",
        duration_ms=1,
        duration_api_ms=1,
        is_error=False,
        num_turns=1,
        session_id="s",
        total_cost_usd=0.5,
        usage={"output_tokens": 900},
        result="```html\n<html></html>\n```",
    )
    return ResultMessage(**{**base, **fields})


def fake_query(monkeypatch: pytest.MonkeyPatch, *messages, hang: bool = False) -> list:
    seen = []

    async def query(*, prompt, options):
        seen.append(options)
        for message in messages:
            yield message
        if hang:
            await asyncio.Event().wait()

    monkeypatch.setattr(generator, "query", query)
    return seen


async def generate():
    return await generator.generate("model", generator.GenerationRequest(brief="b"))


@pytest.mark.asyncio
async def test_finished_call_is_recorded_and_uses_medium_effort(monkeypatch):
    seen = fake_query(monkeypatch, event("message_start"), THINKING, text("abc"), result())
    calls: list[model_usage.ModelCall] = []
    with model_usage.recording(calls.append):
        html, cost = await generate()

    assert (html, cost) == ("<html></html>", 0.5)
    assert seen[0].effort == "medium"
    [call] = calls
    assert (call.outcome, call.output_tokens, call.cost_usd) == ("finished", 900, 0.5)
    assert call.text_chars == 3 and call.first_text_seconds is not None


@pytest.mark.asyncio
async def test_timed_out_call_shows_it_never_started_writing(monkeypatch):
    fake_query(monkeypatch, event("message_start"), THINKING, hang=True)
    calls: list[model_usage.ModelCall] = []
    with model_usage.recording(calls.append), pytest.raises(TimeoutError):
        await asyncio.wait_for(generate(), timeout=0.05)

    [call] = calls
    assert call.outcome == "stopped"
    assert call.first_text_seconds is None and call.text_chars == 0
    assert call.seconds >= 0.04 and call.cost_usd is None and call.output_tokens is None


@pytest.mark.asyncio
async def test_tokens_add_up_across_continued_responses(monkeypatch):
    def part(tokens: int, reason: str) -> list[StreamEvent]:
        return [
            event("message_start"),
            event("message_delta", usage={"output_tokens": 1}, delta={}),
            event("message_delta", usage={"output_tokens": tokens}, delta={"stop_reason": reason}),
        ]

    fake_query(monkeypatch, *part(32000, "max_tokens"), *part(50, "end_turn"), hang=True)
    calls: list[model_usage.ModelCall] = []
    with model_usage.recording(calls.append), pytest.raises(TimeoutError):
        await asyncio.wait_for(generate(), timeout=0.05)

    assert (calls[0].responses, calls[0].output_tokens) == (2, 32050)


@pytest.mark.asyncio
async def test_failed_call_and_broken_recorder_do_not_hide_the_result(monkeypatch):
    fake_query(monkeypatch, result(is_error=True, result="overloaded"))
    calls: list[model_usage.ModelCall] = []
    with model_usage.recording(calls.append), pytest.raises(RuntimeError, match="overloaded"):
        await generate()
    assert [call.outcome for call in calls] == ["failed"]

    def broken(call: model_usage.ModelCall) -> None:
        raise OSError("disk full")

    fake_query(monkeypatch, result())
    with model_usage.recording(broken):
        assert (await generate())[1] == 0.5


def test_run_page_and_api_show_a_cut_off_call(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("DESIGN_GAN_RUNS_DIR", str(tmp_path))
    from design_gan import viewer

    store: storage.Storage = viewer._store()
    run_id = store.create_run("brief", "model")
    client = TestClient(viewer.app)
    assert "AI time and cost" not in client.get(f"/runs/{run_id}").text

    store.save_model_call(run_id, 2, model_usage.ModelCall("generator", "medium", seconds=600))
    page = client.get(f"/runs/{run_id}").text
    for cell in ("Write page", "10m 00s", "never", "unknown", "cut off"):
        assert f"<td>{cell}</td>" in page
    [call] = client.get(f"/api/runs/{run_id}").json()["model_calls"]
    assert (call["iter"], call["effort"], call["outcome"]) == (2, "medium", "stopped")
