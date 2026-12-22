"""Stop Fly from putting the machine to sleep while a run is in progress.

Fly's proxy stops a machine that has no open connections. A run is background
work inside the app, which the proxy cannot see. While a run is going, hold one
connection to the run's own event stream through the app's public address, so
the proxy counts it as traffic. The stream closes when the run ends, and the
machine can then sleep as usual.
"""

from __future__ import annotations

import logging
import os
import threading
import urllib.request

log = logging.getLogger(__name__)

_RETRY_SECONDS = 5.0
# The stream sends something at least every viewer.STREAM_KEEP_ALIVE_SECONDS.
_READ_TIMEOUT_SECONDS = 60.0


def public_url() -> str | None:
    """This app's address on Fly, or None when it is not running there."""
    app = os.environ.get("FLY_APP_NAME")
    return f"https://{app}.fly.dev" if app else None


def hold(run_id: int) -> threading.Event | None:
    """Keep the machine awake until the returned event is set. No-op off Fly."""
    base = public_url()
    if base is None:
        return None
    finished = threading.Event()
    # `since` skips past every saved iteration: only the open connection matters.
    url = f"{base}/runs/{run_id}/stream?since=1000000"
    threading.Thread(
        target=_hold, args=(url, finished), name=f"keep-awake-{run_id}", daemon=True
    ).start()
    return finished


def _hold(url: str, finished: threading.Event) -> None:
    while not finished.is_set():
        try:
            with urllib.request.urlopen(url, timeout=_READ_TIMEOUT_SECONDS) as stream:
                for _line in stream:
                    if finished.is_set():
                        return
        except Exception as exc:  # noqa: BLE001 - never let this affect the run
            log.warning("keep-awake connection failed, retrying: %s", exc)
        finished.wait(_RETRY_SECONDS)
