"""The app must hold its own connection open for exactly as long as a run."""

import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from design_gan import keep_awake


def _wait_for(condition, timeout: float = 5.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if condition():
            return True
        time.sleep(0.01)
    return False


@pytest.fixture
def stream_server(monkeypatch: pytest.MonkeyPatch):
    """A stream endpoint that drops its first connection, then stays open."""
    state = {"paths": [], "open": 0}

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            state["paths"].append(self.path)
            self.send_response(200)
            self.end_headers()
            if len(state["paths"]) == 1:
                return
            state["open"] += 1
            try:
                while True:
                    self.wfile.write(b": keep-alive\n\n")
                    self.wfile.flush()
                    time.sleep(0.02)
            except OSError:
                state["open"] -= 1

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setattr(keep_awake, "_RETRY_SECONDS", 0.01)
    monkeypatch.setattr(
        keep_awake, "public_url", lambda: f"http://127.0.0.1:{server.server_port}"
    )
    yield state
    server.shutdown()
    server.server_close()


def test_does_nothing_off_fly(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("FLY_APP_NAME", raising=False)
    assert keep_awake.hold(7) is None


def test_uses_the_public_address_so_the_proxy_sees_it(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("FLY_APP_NAME", "design-gan")
    assert keep_awake.public_url() == "https://design-gan.fly.dev"


def test_reconnects_then_releases_when_the_run_ends(stream_server):
    finished = keep_awake.hold(7)
    assert _wait_for(lambda: stream_server["open"] == 1)
    assert stream_server["paths"][0].startswith("/runs/7/stream")
    finished.set()
    assert _wait_for(lambda: stream_server["open"] == 0)
    count = len(stream_server["paths"])
    time.sleep(0.1)
    assert len(stream_server["paths"]) == count
