"""The thinking cap has to survive the trip through the real SDK client.

The client drops a cap it doesn't like without an error, so checking our own
options proves nothing. This runs it against a local server and reads the request.
"""

from __future__ import annotations

import asyncio
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from design_gan import generator, model_usage

PAGE = "```html\n<html><body>ok</body></html>\n```"


def _reply(model: str) -> bytes:
    message = {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "model": model,
        "content": [],
        "stop_reason": None,
        "stop_sequence": None,
        "usage": {"input_tokens": 1, "output_tokens": 1},
    }
    events = [
        ("message_start", {"message": message}),
        ("content_block_start", {"index": 0, "content_block": {"type": "text", "text": ""}}),
        ("content_block_delta", {"index": 0, "delta": {"type": "text_delta", "text": PAGE}}),
        ("content_block_stop", {"index": 0}),
        (
            "message_delta",
            {
                "delta": {"stop_reason": "end_turn", "stop_sequence": None},
                "usage": {"output_tokens": 2},
            },
        ),
        ("message_stop", {}),
    ]
    return "".join(
        f"event: {kind}\ndata: {json.dumps({'type': kind, **data})}\n\n" for kind, data in events
    ).encode()


@pytest.fixture
def requests_sent(monkeypatch, tmp_path):
    seen: list[dict] = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["content-length"])))
            if self.path.split("?")[0].endswith("/messages"):
                seen.append(body)
            self.send_response(200)
            self.send_header("content-type", "text/event-stream")
            self.end_headers()
            self.wfile.write(_reply(body.get("model", "")))

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    for name, value in {
        "ANTHROPIC_BASE_URL": f"http://127.0.0.1:{server.server_port}",
        "ANTHROPIC_API_KEY": "test-key",
        "CLAUDE_CONFIG_DIR": str(tmp_path),
        "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
        "NO_PROXY": "127.0.0.1",
    }.items():
        monkeypatch.setenv(name, value)
    monkeypatch.delenv("ANTHROPIC_AUTH_TOKEN", raising=False)
    monkeypatch.delenv("CLAUDE_CODE_OAUTH_TOKEN", raising=False)
    yield seen
    server.shutdown()
    server.server_close()


async def _generate(model: str) -> str:
    request = generator.GenerationRequest(brief="b")
    html, _ = await asyncio.wait_for(generator.generate(model, request), 60)
    return html


@pytest.mark.asyncio
async def test_page_writing_request_carries_the_thinking_cap(requests_sent):
    assert await _generate("claude-sonnet-4-6") == "<html><body>ok</body></html>"

    (sent,) = requests_sent
    assert sent["thinking"]["type"] == "enabled"
    assert sent["thinking"]["budget_tokens"] == model_usage.PAGE_THINKING_TOKENS
    assert sent["output_config"]["effort"] == "medium"
    # Room for the largest page so far (about 13,000 tokens) after full thinking.
    assert sent["max_tokens"] - sent["thinking"]["budget_tokens"] >= 20_000


@pytest.mark.asyncio
async def test_models_that_reject_a_cap_are_not_sent_one(requests_sent):
    await _generate("claude-sonnet-5-6")

    (sent,) = requests_sent
    assert sent["thinking"]["type"] == "adaptive"
    assert "budget_tokens" not in sent["thinking"]
