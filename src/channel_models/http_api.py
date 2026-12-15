"""Local HTTP input for one channel. The response body is the output document."""

from __future__ import annotations

import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from channel_models.errors import ChannelError, InputError, NotLoadedError, VerifyError
from channel_models.jsonio import dumps
from channel_models.service import run_channel
from channel_models.store import LOOPBACK_HOSTS, read_channel

MAX_BODY = 32 * 1024 * 1024


def serve(
    state: Path,
    name: str,
    host: str,
    port: int,
    deor_root: Path | None,
    *,
    allow_remote: bool = False,
) -> None:
    if host not in LOOPBACK_HOSTS and not allow_remote:
        raise ChannelError(
            f"refusing to listen on {host}; pass --allow-remote to bind a non-loopback address"
        )
    read_channel(state, name)

    def respond(body: bytes) -> tuple[int, dict]:
        try:
            document = run_channel(state, name, body, deor_root)
        except VerifyError as exc:
            return 403, {"error": str(exc), "ran": False}
        except InputError as exc:
            return 400, {"error": str(exc), "ran": False}
        except NotLoadedError as exc:
            return 409, {"error": str(exc), "ran": False}
        except ChannelError as exc:
            return 400, {"error": str(exc), "ran": False}
        return (200 if document["ran"] else 422), document

    handler = _handler(state, name, respond)
    server = _Server((host, port), handler)
    bound_host, bound_port = server.server_address[:2]
    print(f"listening http://{bound_host}:{bound_port}", flush=True)
    try:
        server.serve_forever()
    finally:
        server.server_close()


def _handler(state: Path, name: str, respond):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_GET(self) -> None:
            path = self.path.split("?", 1)[0]
            if path != "/health":
                self._send(404, {"error": "not found"})
                return
            record = read_channel(state, name)
            loaded = record.get("loaded") if isinstance(record.get("loaded"), dict) else None
            self._send(
                200,
                {
                    "channel": name,
                    "loaded": loaded is not None,
                    "model_format": None if loaded is None else loaded.get("model_format"),
                    "payload_name": None if loaded is None else loaded.get("payload_name"),
                    "runnable": bool(loaded and loaded.get("runnable")),
                    "signer_fingerprint": None if loaded is None else loaded.get("signer_fingerprint"),
                },
            )

        def do_POST(self) -> None:
            path = self.path.split("?", 1)[0]
            if path not in {"/run", "/predict"}:
                self._send(404, {"error": "not found"})
                return
            length = self.headers.get("Content-Length")
            if length is None:
                self._send(411, {"error": "Content-Length is required"})
                return
            try:
                size = int(length)
            except ValueError:
                self._send(400, {"error": "Content-Length is not an integer"})
                return
            if size < 0 or size > MAX_BODY:
                self._send(413, {"error": f"body exceeds {MAX_BODY} bytes"})
                return
            body = self.rfile.read(size)
            status, document = respond(body)
            self._send(status, document)

        def _send(self, status: int, document: dict) -> None:
            payload = dumps(document).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, fmt: str, *args) -> None:
            # Request line only. Bodies are model inputs and are not logged.
            print(f"{self.address_string()} {fmt % args}", file=sys.stderr, flush=True)

    return Handler


class _Server(ThreadingHTTPServer):
    allow_reuse_address = True
