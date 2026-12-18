#!/usr/bin/env python3
"""Whisper router: the same routes as server.py, without a model.

For a host whose GPU should not carry Whisper. Each request goes to the first
transcription server in WHISPER_UPSTREAMS that answers; one that is unreachable,
times out or answers 5xx is skipped for that request. A 4xx is the caller's
problem and is returned as is. Callers keep their URLs: the router listens where
server.py listened.

A JSON {"path": ...} request names a file on this host. A server on this host
gets the request as is and reads the file itself; another host cannot, so the
router uploads it to that one as multipart with the same options. Files
over UPLOAD_SHRINK_BYTES are re-encoded to 16 kHz mono Opus first (the server
resamples to 16 kHz mono anyway), so a film's audio is not sent as raw video.
`multilingual` has no upload form and is dropped.

A last-resort local server (WHISPER_LOCAL_URL) is used only when every upstream
has failed. It is not kept running: the router starts it then
(WHISPER_LOCAL_START, a command) and waits for its health, and the server itself
unloads the model when idle.

Env:
  WHISPER_UPSTREAMS    comma-separated base URLs, in priority order
  WHISPER_PORT / WHISPER_HOST                    native listener (127.0.0.1:8771)
  WHISPER_OPENAI_PORT / WHISPER_OPENAI_HOST      second listener ("" disables)
  WHISPER_ROUTER_TIMEOUT_S                       per-upstream read timeout (900)
  WHISPER_LOCAL_URL / WHISPER_LOCAL_START        last-resort local server and its start command
  WHISPER_LOCAL_WAIT_S                           how long to wait for it to come up (180)
"""
from __future__ import annotations

import json
import os
import shlex
import subprocess
import tempfile
import threading
import time
import urllib.error
import urllib.request
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

UPSTREAMS = [url.strip().rstrip("/") for url in os.environ.get("WHISPER_UPSTREAMS", "").split(",") if url.strip()]
HOST = os.environ.get("WHISPER_HOST", "127.0.0.1")
PORT = int(os.environ.get("WHISPER_PORT", "8771"))
OPENAI_HOST = os.environ.get("WHISPER_OPENAI_HOST", "172.17.0.1")
OPENAI_PORT = int(os.environ.get("WHISPER_OPENAI_PORT", "8899"))
TIMEOUT_S = float(os.environ.get("WHISPER_ROUTER_TIMEOUT_S", "900"))
HEALTH_TIMEOUT_S = 5.0
GATEWAY_BIND_RETRY_S = 2.0
UPLOAD_SHRINK_BYTES = 25 * 1024 * 1024
LOCAL_URL = os.environ.get("WHISPER_LOCAL_URL", "").strip().rstrip("/")
LOCAL_START = shlex.split(os.environ.get("WHISPER_LOCAL_START", ""))
LOCAL_WAIT_S = float(os.environ.get("WHISPER_LOCAL_WAIT_S", "180"))
ALERT_URL = os.environ.get("WHISPER_ALERT_URL", "").strip()
ALERT_TOKEN = os.environ.get("WHISPER_ALERT_TOKEN", "").strip()
ALERT_TOKEN_FILE = os.environ.get("WHISPER_ALERT_TOKEN_FILE", "").strip()
ALERT_TOKEN_KEY = os.environ.get("WHISPER_ALERT_TOKEN_KEY", "").strip()
ALERT_TOKEN_HEADER = os.environ.get("WHISPER_ALERT_TOKEN_HEADER", "X-Alert-Token").strip() or "X-Alert-Token"
ALERT_COOLDOWN_S = float(os.environ.get("WHISPER_ALERT_COOLDOWN_S", "1800"))
ALERT_TIMEOUT_S = 5.0
# JSON options of server.py's path form that its upload form also accepts.
UPLOAD_FIELDS = ("language", "initial_prompt", "beam_size", "segments", "words", "vad", "transcript_mode")


def _field_value(value) -> str:
    return ("true" if value else "false") if isinstance(value, bool) else str(value)


def multipart(file_bytes: bytes, filename: str, fields: dict) -> tuple[bytes, str]:
    boundary = uuid.uuid4().hex
    parts = []
    for name, value in fields.items():
        parts.append(f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n{_field_value(value)}\r\n'.encode())
    parts.append(f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="{filename}"\r\n'
                 f"Content-Type: application/octet-stream\r\n\r\n".encode() + file_bytes + b"\r\n")
    parts.append(f"--{boundary}--\r\n".encode())
    return b"".join(parts), f"multipart/form-data; boundary={boundary}"


def audio_bytes(path: Path) -> tuple[bytes, str]:
    """The file's bytes, re-encoded to small speech audio when it is large."""
    if path.stat().st_size <= UPLOAD_SHRINK_BYTES:
        return path.read_bytes(), path.name
    with tempfile.TemporaryDirectory(prefix="whisper-router-") as folder:
        target = Path(folder) / "audio.ogg"
        subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-i", str(path), "-vn", "-ac", "1", "-ar", "16000",
                        "-c:a", "libopus", "-b:a", "32k", str(target)], check=True, timeout=1800)
        return target.read_bytes(), "audio.ogg"


def _error_detail(raw: bytes) -> str:
    text = raw[:512].decode("utf-8", errors="replace").strip()
    if not text:
        return ""
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict) and parsed.get("error"):
            return str(parsed["error"])[:200]
    except ValueError:
        pass
    return text[:200]


def _forward_one(method: str, path: str, body: bytes | None, content_type: str | None, base: str, *,
                 opener=urllib.request.urlopen, timeout: float = TIMEOUT_S) -> tuple[int, str, bytes, str | None, str | None]:
    headers = {"Content-Type": content_type} if content_type else {}
    request = urllib.request.Request(base + path, data=body, headers=headers, method=method)
    try:
        response = opener(request, timeout=timeout)
        content = response.headers.get("Content-Type", "application/json")
        if (path.startswith("/transcribe?") and parse_qs(urlsplit(path).query).get("stream") == ["1"]
                and content.split(";")[0] == "application/x-ndjson"):
            return response.status, content, response, base, None
        with response:
            return response.status, content, response.read(), base, None
    except urllib.error.HTTPError as error:
        if error.code >= 500:
            try:
                detail = _error_detail(error.read())
            except Exception:
                detail = ""
            reason = f"HTTP {error.code}: {detail}" if detail else f"HTTP {error.code}"
            return error.code, "application/json", b"", None, reason
        return error.code, error.headers.get("Content-Type", "application/json"), error.read(), base, None
    except (urllib.error.URLError, OSError, TimeoutError) as error:
        return 503, "application/json", b"", None, str(error)[:160] or type(error).__name__


def forward(method: str, path: str, body: bytes | None, content_type: str | None, upstreams: list[str], *,
            opener=urllib.request.urlopen, timeout: float = TIMEOUT_S) -> tuple[int, str, bytes, str | None]:
    """(status, content type, body, upstream used) from the first upstream that answers."""
    for base in upstreams:
        status, content, data, used, _ = _forward_one(method, path, body, content_type, base,
                                                      opener=opener, timeout=timeout)
        if used is not None:
            return status, content, data, used
    return 503, "application/json", json.dumps({"error": "no transcription server answered"}).encode(), None


def _read_env_file_value(path: str, key: str) -> str:
    if not path or not key:
        return ""
    prefix = f"{key}="
    try:
        with open(os.path.expanduser(path), encoding="utf-8") as fh:
            for line in fh:
                stripped = line.strip()
                if stripped.startswith(prefix):
                    return stripped[len(prefix):].strip().strip('"').strip("'")
    except OSError:
        return ""
    return ""


class FallbackAlerter:
    """Rate-limited, best-effort webhook alerter for unexpected router fallbacks."""

    def __init__(self, url: str, *, token: str = "", token_file: str = "", token_key: str = "",
                 token_header: str = ALERT_TOKEN_HEADER, cooldown_s: float = ALERT_COOLDOWN_S,
                 opener=urllib.request.urlopen, clock=time.monotonic, async_send: bool = True):
        self.url = url.strip()
        self.token = token
        self.token_file = token_file
        self.token_key = token_key
        self.token_header = token_header or "X-Alert-Token"
        self.cooldown_s = max(0.0, float(cooldown_s))
        self.opener = opener
        self.clock = clock
        self.async_send = async_send
        self.lock = threading.Lock()
        self._last_sent: dict[str, float] = {}

    def _resolve_token(self) -> str:
        if self.token:
            return self.token
        return _read_env_file_value(self.token_file, self.token_key)

    def _deliver(self, title: str, text: str, severity: str) -> bool:
        headers = {"Content-Type": "application/json"}
        token = self._resolve_token()
        if token:
            headers[self.token_header] = token
        payload = json.dumps({"title": title, "text": text, "severity": severity}).encode()
        req = urllib.request.Request(self.url, data=payload, headers=headers, method="POST")
        try:
            with self.opener(req, timeout=ALERT_TIMEOUT_S) as resp:
                return getattr(resp, "status", 200) < 300
        except Exception as error:
            print(f"[whisper-router] fallback alert failed ({error})", flush=True)
            return False

    def notify(self, key: str, title: str, text: str, *, severity: str = "warn") -> bool:
        if not self.url:
            return False
        now = self.clock()
        with self.lock:
            last = self._last_sent.get(key)
            if last is not None and (now - last) < self.cooldown_s:
                return False
            self._last_sent[key] = now
        if self.async_send:
            threading.Thread(target=self._deliver, args=(title, text, severity), daemon=True).start()
            return True
        return self._deliver(title, text, severity)


ALERTER = FallbackAlerter(
    ALERT_URL,
    token=ALERT_TOKEN,
    token_file=ALERT_TOKEN_FILE,
    token_key=ALERT_TOKEN_KEY,
    token_header=ALERT_TOKEN_HEADER,
    cooldown_s=ALERT_COOLDOWN_S,
) if ALERT_URL else None


class LocalFallback:
    """A local server that is started only when it is needed."""

    def __init__(self, url: str, start, *, wait_s: float = LOCAL_WAIT_S, sleep=time.sleep):
        self.url, self.start, self.wait_s, self.sleep = url, start, wait_s, sleep
        self.lock = threading.Lock()

    def healthy(self, opener) -> dict | None:
        status, _, body, _ = forward("GET", "/health", None, None, [self.url], opener=opener, timeout=HEALTH_TIMEOUT_S)
        if status != 200:
            return None
        try:
            return json.loads(body)
        except ValueError:
            return None

    def ensure(self, opener) -> bool:
        """Start the server unless it is already answering, then wait for it."""
        with self.lock:
            if self.healthy(opener) is not None:
                return True
            print("[whisper-router] every upstream failed; starting the local server", flush=True)
            self.start()
            waited = 0.0
            while waited < self.wait_s:
                if self.healthy(opener) is not None:
                    return True
                self.sleep(2)
                waited += 2
            return False


def _start_command():
    subprocess.run(LOCAL_START, check=False, timeout=60)


LOCAL = LocalFallback(LOCAL_URL, _start_command) if LOCAL_URL and LOCAL_START else None


def answers(base: str, opener) -> bool:
    """Whether the upstream answers its health check within the short timeout. A
    transcription can take minutes, so the long read timeout must not also be how
    long a sleeping host takes to be skipped."""
    status, _, _, used = forward("GET", "/health", None, None, [base], opener=opener, timeout=HEALTH_TIMEOUT_S)
    return used is not None and status < 500


def on_this_host(base: str) -> bool:
    """A server on this host can open a local path itself; anything else needs the bytes."""
    return urlsplit(base).hostname in {"127.0.0.1", "localhost", "::1"}


def _send_with_reason(target: str, body, content_type: str, upstreams: list[str],
                      opener) -> tuple[tuple[int, str, bytes, str | None], str | None]:
    primary_reason: str | None = None
    for idx, base in enumerate(upstreams):
        if not answers(base, opener):
            if idx == 0:
                primary_reason = "health probe failed"
            continue
        data, kind = body(base) if callable(body) else (body, content_type)
        status, ctype, payload, used, reason = _forward_one("POST", target, data, kind, base, opener=opener)
        if used is not None:
            return (status, ctype, payload, used), primary_reason
        if idx == 0 and reason:
            primary_reason = reason
    return (503, "application/json", json.dumps({"error": "no transcription server answered"}).encode(), None), primary_reason


def send(target: str, body, content_type: str, upstreams: list[str], opener) -> tuple[int, str, bytes, str | None]:
    """POST to each upstream in turn, skipping ones that do not answer the probe.

    ``body`` is bytes, or a callable taking the upstream base URL and returning
    (body, content type), so a path request becomes an upload only for a
    server on another host.
    """
    return _send_with_reason(target, body, content_type, upstreams, opener)[0]


def _maybe_alert_fallback(alerter: FallbackAlerter | None, *, path: str, upstreams: list[str],
                          used: str | None, status: int, primary_reason: str | None,
                          local: LocalFallback | None, local_used: bool) -> None:
    if alerter is None or not upstreams:
        return
    primary = upstreams[0]
    if used == primary:
        return
    reason = primary_reason or "unavailable"
    if local_used:
        target = local.url if local is not None else "local"
        alerter.notify(
            f"local:{PORT}:{target}",
            "Transcribe router local fallback",
            f"router :{PORT} exhausted upstreams ({reason}) -> local fallback {target} ({path}, HTTP {status})",
            severity="warn",
        )
        return
    if used is None:
        alerter.notify(
            f"exhausted:{PORT}",
            "Transcribe router unavailable",
            f"router :{PORT} had no healthy upstream ({reason}) for {path} (HTTP {status})",
            severity="warn",
        )
        return
    # Explicit unsupported-language 503 from a subset-language primary is expected delegation.
    if "unsupported language" in reason.lower():
        return
    alerter.notify(
        f"secondary:{PORT}:{primary}->{used}",
        "Transcribe router fallback",
        f"router :{PORT} bypassed primary {primary} ({reason}) -> served by {used} ({path}, HTTP {status})",
        severity="warn",
    )


def handle_post(path: str, query: str, body: bytes, content_type: str, upstreams: list[str], *,
                opener=urllib.request.urlopen, local: LocalFallback | None = None,
                alerter: FallbackAlerter | None = None) -> tuple[int, str, bytes, str | None]:
    payload = body
    if path == "/transcribe" and content_type.startswith("application/json"):
        try:
            request = json.loads(body or b"{}")
        except ValueError:
            return 400, "application/json", json.dumps({"error": "invalid JSON"}).encode(), None
        source = Path(str(request.get("path") or ""))
        if not request.get("path") or not source.is_file():
            return 400, "application/json", json.dumps({"error": "missing or invalid 'path'"}).encode(), None
        upload: list[tuple[bytes, str]] = []

        def payload(base: str) -> tuple[bytes, str]:
            if on_this_host(base):
                return body, content_type
            if not upload:  # re-encoding a film's audio is slow; do it once, and only if needed
                data, name = audio_bytes(source)
                fields = {key: request[key] for key in UPLOAD_FIELDS if request.get(key) is not None}
                upload.append(multipart(data, name, fields))
            return upload[0]
    target = path + (f"?{query}" if query else "")
    result, primary_reason = _send_with_reason(target, payload, content_type, upstreams, opener)
    local_used = False
    if result[3] is None and local is not None and local.ensure(opener):
        local_used = True
        data, kind = payload(local.url) if callable(payload) else (payload, content_type)
        result = forward("POST", target, data, kind, [local.url], opener=opener)
    _maybe_alert_fallback(
        alerter,
        path=path,
        upstreams=upstreams,
        used=result[3],
        status=result[0],
        primary_reason=primary_reason,
        local=local,
        local_used=local_used,
    )
    return result


def health(upstreams: list[str], *, opener=urllib.request.urlopen, local: LocalFallback | None = None) -> tuple[int, dict]:
    for base in upstreams:
        status, _, body, used = forward("GET", "/health", None, None, [base], opener=opener, timeout=HEALTH_TIMEOUT_S)
        if status == 200:
            try:
                document = json.loads(body)
            except ValueError:
                continue
            return 200, {**document, "upstream": used, "router": True}
    if local is not None:
        # Reported, not started: a health probe must not load a model.
        document = local.healthy(opener) or {"ok": True, "loaded": False}
        return 200, {**document, "upstream": local.url, "on_demand": True, "router": True}
    return 503, {"ok": False, "router": True, "error": "no transcription server answered", "upstreams": upstreams}


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *args):
        pass

    def _send(self, code: int, content_type: str, body: bytes):
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        path = urlsplit(self.path).path
        if path == "/health":
            code, document = health(UPSTREAMS, local=LOCAL)
            self._send(code, "application/json", json.dumps(document).encode())
        elif path == "/v1/models":
            self._send(*forward("GET", path, None, None, UPSTREAMS, timeout=HEALTH_TIMEOUT_S)[:3])
        else:
            self._send(404, "application/json", b'{"error": "not found"}')

    def do_POST(self):
        parts = urlsplit(self.path)
        if parts.path == "/warm":
            # Speculation should never start fallback workers.
            self._send(*forward("POST", "/warm", b"", None, UPSTREAMS[:1], timeout=30)[:3])
            return
        if parts.path not in ("/transcribe", "/v1/audio/transcriptions"):
            self._send(404, "application/json", b'{"error": "not found"}')
            return
        body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
        try:
            status, content_type, payload, used = handle_post(parts.path, parts.query, body,
                                                              self.headers.get("Content-Type", ""), UPSTREAMS,
                                                              local=LOCAL, alerter=ALERTER)
        except Exception as error:  # a broken local file or ffmpeg failure is this request's error only
            status, content_type, payload, used = 500, "application/json", json.dumps(
                {"error": f"{type(error).__name__}: {error}"}).encode(), None
        print(f"[whisper-router] {parts.path} -> {used or 'none'} {status}", flush=True)
        if isinstance(payload, bytes):
            self._send(status, content_type, payload)
            return
        with payload:
            self.close_connection = True
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Connection", "close")
            self.end_headers()
            for line in payload:
                self.wfile.write(line)
                self.wfile.flush()


def _serve_gateway(host: str, port: int) -> None:
    """Retry the gateway bind in the background while the native listener serves."""
    logged_failure = False
    while True:
        try:
            server = ThreadingHTTPServer((host, port), Handler)
        except OSError as error:
            if not logged_failure:
                print(f"[whisper-router] gateway listener {host}:{port} unavailable ({error}); retrying", flush=True)
                logged_failure = True
            time.sleep(GATEWAY_BIND_RETRY_S)
        else:
            break
    print(f"[whisper-router] gateway listener ready at {host}:{port}", flush=True)
    with server:
        server.serve_forever()


if __name__ == "__main__":
    if not UPSTREAMS:
        raise SystemExit("WHISPER_UPSTREAMS is empty")
    with ThreadingHTTPServer((HOST, PORT), Handler) as server:
        print(f"[whisper-router] {HOST}:{PORT} -> {', '.join(UPSTREAMS)}", flush=True)
        if OPENAI_HOST:
            threading.Thread(target=_serve_gateway, args=(OPENAI_HOST, OPENAI_PORT), daemon=True).start()
        server.serve_forever()
