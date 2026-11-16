"""A data plane for the load test that only counts events by name.

The mock server in tests/mock_server.py keeps every event, which would grow this process's memory
and hide the SDK's own growth.
"""

from __future__ import annotations

import gzip
import json
import threading
from collections import Counter
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any


class CountingDataPlane:
    def __init__(self) -> None:
        self.counts: Counter[str] = Counter()
        self.rejected_batches = 0
        self.failing = False
        """Answer every batch with HTTP 500 while set."""
        self._lock = threading.Lock()
        plane = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                body = self.rfile.read(int(self.headers.get("content-length") or 0))
                if plane.failing:
                    with plane._lock:
                        plane.rejected_batches += 1
                    self.send_response(500)
                    self.end_headers()
                    return
                if self.headers.get("content-encoding") == "gzip":
                    body = gzip.decompress(body)
                batch: list[dict[str, Any]] = json.loads(body).get("batch", [])
                with plane._lock:
                    plane.counts.update(str(m.get("event", "")) for m in batch)
                self.send_response(200)
                self.send_header("content-type", "application/json")
                self.end_headers()
                self.wfile.write(b"{}")

            def log_message(self, *args: Any) -> None:
                pass

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        self.url = f"http://127.0.0.1:{self._server.server_address[1]}"

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()
