#!/usr/bin/env python3
"""Persistent faster-whisper transcription server: one resident speech-to-text model.

Loads the model into GPU memory once and serves transcription over HTTP, so no
caller pays the ~5s python+CUDA model-load cost per clip. Every speech-to-text
caller on the machine (a voice-note hook, chat bots, Open WebUI, a news
transcriber) talks to this process instead of loading its own copy of the model.

Two interfaces over one loaded model:

  POST /transcribe                  — native
    application/json {"path": "/abs/path"}   server-local path, no upload
    multipart/form-data with a file part (flags as form fields)
    raw audio bytes in the body (flags in the query string)
    optional: language ("auto"), segments (bool), words (bool: each word's start
              and end on its segment), vad (bool: speech filter, default on
              unless multilingual), initial_prompt, beam_size
    -> {"text", "language", "duration", "infer_ms"[, "segments"]}
    segments are [{"start", "end", "text"}] — a subtitle file in all but format.

  POST /v1/audio/transcriptions     — OpenAI-compatible
    multipart/form-data: file (or audio), model, language, prompt,
    response_format
    -> {"text": ...} | verbose json (with segments) | text/plain

  GET /health                       -> {"ok", "model", "device", "loaded"}
  GET /v1/models                    -> OpenAI model list (Open WebUI probes it)

The server-local `path` form matters: a media library of hundreds of gigabytes
must not be pushed through an HTTP body to be transcribed.

Env:
  WHISPER_MODEL    faster-whisper model name or path (default: large-v3-turbo)
  WHISPER_DEVICE   cuda | cpu (default: cuda)
  WHISPER_COMPUTE  float16 | int8_float16 | int8 (default: float16 — best
                   quality on the GPU; int8 is faster but lossy, so we keep
                   float16 per the "don't compromise whisper" requirement)
  WHISPER_PORT     native listen port (default: 8771)
  WHISPER_HOST     native bind addr (default: 127.0.0.1 — loopback only)
  WHISPER_IDLE_UNLOAD_S
                   release the model after this many idle seconds and reload it
                   on the next request (default: 0, never). On a GPU shared
                   with a resident LLM, an embedder and rerankers, an idle
                   1.6 GB model can push it into shared system memory.
  WHISPER_MIN_FREE_MB
                   on a shared GPU, answer 503 instead of loading when less VRAM
                   than this is free (default: 0, no check; WHISPER_NVIDIA_SMI
                   names the nvidia-smi to ask)
  WHISPER_LAZY_LOAD
                   1 = load on the first request instead of at startup
  WHISPER_OPENAI_PORT / WHISPER_OPENAI_HOST
                   second listener, same routes, same model. Defaults to
                   172.17.0.1:8899 — the docker gateway, where containerized
                   clients such as Open WebUI reach it. Set the host to "" to
                   disable it.
"""
import contextlib
import ctypes
import ctypes.util
import gc
import json
import os
import subprocess
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlsplit

from av import FFmpegError
from faster_whisper import WhisperModel
from faster_whisper.audio import decode_audio

MODEL_NAME = os.environ.get("WHISPER_MODEL", "large-v3-turbo")
DEVICE = os.environ.get("WHISPER_DEVICE", "cuda")
COMPUTE = os.environ.get("WHISPER_COMPUTE", "float16")
PORT = int(os.environ.get("WHISPER_PORT", "8771"))
HOST = os.environ.get("WHISPER_HOST", "127.0.0.1")
# Docker gateway, NOT 0.0.0.0: 0.0.0.0 also covers the LAN and any VPN
# interface, and speech is not something to widen access to by accident.
OPENAI_PORT = int(os.environ.get("WHISPER_OPENAI_PORT", "8899"))
OPENAI_HOST = os.environ.get("WHISPER_OPENAI_HOST", "172.17.0.1")
IDLE_UNLOAD_S = float(os.environ.get("WHISPER_IDLE_UNLOAD_S", "0"))
# The on-demand fallback sets this so it does not outlive the outage that
# started it: once unloaded and idle this long, the process exits cleanly and
# the router starts it again when it is next needed. 0 (the default) never exits.
IDLE_EXIT_S = float(os.environ.get("WHISPER_IDLE_EXIT_S", "0"))
# Exit cleanly right after an idle model unload so systemd (with Restart=always)
# respawns a fresh lazy process with 0 VRAM, 0 swap, and minimal RSS instead of
# keeping CUDA context and glibc arenas pinned between sparse bursts.
EXIT_ON_UNLOAD = os.environ.get("WHISPER_EXIT_ON_UNLOAD", "") == "1"
# On a GPU shared with other models: refuse to load unless this much VRAM is
# free, rather than let the driver back the model with system RAM. 0 = no check.
MIN_FREE_MB = int(os.environ.get("WHISPER_MIN_FREE_MB", "0"))
NVIDIA_SMI = os.environ.get("WHISPER_NVIDIA_SMI", "nvidia-smi")
# Load on the first request instead of at startup.
LAZY_LOAD = os.environ.get("WHISPER_LAZY_LOAD", "") == "1"

# Scratch for uploads and ffmpeg output. Defaults away from /tmp deliberately:
# /tmp is the root SSD, and transcribing a media library would write hundreds
# of GB of intermediate wav to a disk with a TBW budget worth protecting.
SCRATCH = os.environ.get("WHISPER_SCRATCH", "/mnt/wsl-storage/scratch/whisper")

# The model is loaded on first use, not at import. Importing this module must
# stay free so the test suite (and a syntax check) never touches the GPU.
_model = None
_model_lock = threading.RLock()
# Transcriptions holding the model, and when the last one finished. Both are
# read and written under _model_lock so an unload can never pull the weights out
# from under a running transcription.
_in_flight = 0
_last_used = time.time()


class GpuBusy(RuntimeError):
    """Not enough free VRAM to load the model without spilling."""


def free_vram_mb() -> int | None:
    try:
        out = subprocess.run([NVIDIA_SMI, "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10, check=True).stdout
        return int(out.split()[0])
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        return None


def get_model():
    """Return the resident model, loading it on first call or after an unload."""
    global _model
    if _model is None:
        with _model_lock:
            if _model is None:
                if DEVICE == "cuda" and MIN_FREE_MB > 0:
                    free = free_vram_mb()
                    if free is not None and free < MIN_FREE_MB:
                        raise GpuBusy(f"{free} MB free, {MIN_FREE_MB} MB needed")
                t0 = time.time()
                print(f"[whisper-server] loading model={MODEL_NAME} device={DEVICE} "
                      f"compute={COMPUTE} ...", flush=True)
                _model = WhisperModel(MODEL_NAME, device=DEVICE, compute_type=COMPUTE)
                print(f"[whisper-server] model loaded in {time.time() - t0:.1f}s",
                      flush=True)
    return _model


@contextlib.contextmanager
def _using_model():
    """Hold the model for one transcription so the idle reaper leaves it alone."""
    global _in_flight, _last_used
    with _model_lock:
        _in_flight += 1
        try:
            model = get_model()
        except BaseException:
            _in_flight -= 1
            raise
    try:
        yield model
    finally:
        with _model_lock:
            _in_flight -= 1
            _last_used = time.time()


def should_unload(*, now: float, last_used: float, idle_s: float,
                  in_flight: int, loaded: bool) -> bool:
    """Whether an idle model should be released now."""
    return loaded and idle_s > 0 and in_flight == 0 and now - last_used >= idle_s


def _load_malloc_trim():
    """glibc's malloc_trim, or None where it is unavailable (not glibc)."""
    try:
        libc = ctypes.CDLL(ctypes.util.find_library("c") or "libc.so.6")
        trim = libc.malloc_trim
    except (OSError, AttributeError):
        return None
    trim.argtypes = [ctypes.c_size_t]
    trim.restype = ctypes.c_int
    return trim


_malloc_trim = _load_malloc_trim()


def _release_freed_memory() -> None:
    """Hand freed heap back to the OS after an unload.

    glibc keeps freed blocks in its per-thread arenas instead of returning
    them, so an unloaded model's memory stayed in the process and was swapped
    out: whisper-gpu held 3.3 GB of swap across 47 arenas with the model
    unloaded (2026-11-05). malloc_trim(0) releases the free pages of every
    arena.
    """
    if _malloc_trim is None:
        return
    try:
        _malloc_trim(0)
    except OSError:
        pass


def should_exit(*, now: float, last_used: float, exit_s: float,
                in_flight: int, loaded: bool) -> bool:
    """Whether an idle, unloaded server should exit now."""
    return exit_s > 0 and not loaded and in_flight == 0 and now - last_used >= exit_s


def unload_if_idle(now: float | None = None) -> bool:
    """Release the model if it has been idle past the window. True if released."""
    global _model
    with _model_lock:
        if not should_unload(now=time.time() if now is None else now,
                             last_used=_last_used, idle_s=IDLE_UNLOAD_S,
                             in_flight=_in_flight, loaded=_model is not None):
            return False
        model, _model = _model, None
        # Dropping the reference alone leaves the release to the garbage
        # collector; ctranslate2 frees the GPU allocation immediately on
        # unload_model().
        inner = getattr(model, "model", None)
        if inner is not None and hasattr(inner, "unload_model"):
            inner.unload_model()
        del model
        gc.collect()
        _release_freed_memory()
    print("[whisper-server] model unloaded after idle", flush=True)
    return True


def _idle_reaper() -> None:
    interval = max(5.0, min(60.0, IDLE_UNLOAD_S / 4))
    while True:
        time.sleep(interval)
        try:
            unloaded = unload_if_idle()
            if unloaded and EXIT_ON_UNLOAD:
                print("[whisper-server] exiting after unload to release GPU/heap", flush=True)
                os._exit(0)
            with _model_lock:
                leave = should_exit(now=time.time(), last_used=_last_used,
                                    exit_s=IDLE_EXIT_S, in_flight=_in_flight,
                                    loaded=_model is not None)
            if leave:
                print("[whisper-server] exiting after idle", flush=True)
                os._exit(0)
        except Exception as e:  # noqa: BLE001 -- the reaper must outlive one bad pass
            print(f"[whisper-server] idle unload failed: {e!r}", flush=True)


def _scratch_path(suffix: str) -> str:
    # The configured volume is an explicit placement contract. Falling back to
    # tempfile's default would silently put large WAVs back on the root SSD.
    os.makedirs(SCRATCH, exist_ok=True)
    fd, path = tempfile.mkstemp(suffix=suffix, dir=SCRATCH)
    os.close(fd)
    return path


def _to_wav(src: str) -> str:
    """ffmpeg-convert any audio to 16kHz mono wav. Returns temp path."""
    dst = _scratch_path(".wav")
    try:
        subprocess.run(
            ["ffmpeg", "-y", "-i", src, "-ar", "16000", "-ac", "1", dst],
            check=True, capture_output=True,
        )
    except BaseException:
        os.unlink(dst)
        raise
    return dst


def _flag_opts(get) -> dict:
    """`segments`, `words` and `vad` for an uploaded clip, from form fields or the query string."""
    def flag(name):
        value = get(name)
        return None if value is None else str(value).lower() in ("1", "true", "yes")
    opts = {}
    if flag("segments"):
        opts["want_segments"] = True
    if flag("words"):
        opts["want_words"] = True
    if flag("vad") is not None:
        opts["vad"] = flag("vad")
    return opts


def _parse_multipart(raw: bytes, content_type: str) -> tuple[bytes | None, dict]:
    """Split a multipart/form-data body into (file bytes, text fields).

    The server originally accepted only JSON {path} or a raw-bytes body, so a
    natural `curl -F file=@clip.ogg` dumped the whole multipart envelope
    (boundary + part headers + bytes) onto disk and ffmpeg choked on it. The
    OpenAI route needs the sibling text fields too — model, language,
    response_format — so this returns both halves.
    """
    import email
    if "boundary=" not in content_type:
        return None, {}
    # Reconstruct a minimal MIME message so email.parser does the heavy lifting.
    header = b"Content-Type: " + content_type.encode() + b"\r\n\r\n"
    msg = email.message_from_bytes(header + raw)
    if not msg.is_multipart():
        return None, {}
    file_bytes: bytes | None = None
    fields: dict[str, str] = {}
    for part in msg.get_payload():
        name = part.get_param("name", header="content-disposition")
        payload = part.get_payload(decode=True)
        if payload is None:
            continue
        # A filename marks a file upload; some clients omit it but still use the
        # conventional field name.
        if part.get_filename() or name in ("file", "audio"):
            if file_bytes is None:
                file_bytes = payload
        elif name:
            fields[name] = payload.decode(errors="replace").strip()
    return file_bytes, fields


def _language_or_none(language: str | None) -> str | None:
    """'', 'auto' and None all mean 'let whisper detect it'."""
    if not language or language == "auto":
        return None
    return language


def transcribe(path: str, language: str | None, *, initial_prompt: str | None = None,
               beam_size: int = 5, want_segments: bool = False,
               multilingual: bool = False, want_words: bool = False,
               vad: bool | None = None, on_segment=None) -> dict:
    """Transcribe one file.

    `want_segments` returns Whisper's own sentence boundaries with start/end
    offsets — which is what a subtitle file is, and what a news transcriber needs
    to place an event on its own clock. Callers that just want a string (voice notes)
    don't pay for the extra payload.

    `initial_prompt` primes the decoder with vocabulary: a market-news caller uses
    it so tickers, currencies and guidance ranges survive.

    `want_words` adds each word's own start and end to its segment (and implies
    segments): a subtitle sync check needs word times, which sentence
    boundaries only approximate. `vad` overrides the speech filter, which is
    on unless `multilingual`: film dialogue under a score is lost to it.
    """
    t0 = time.time()
    with _model_input(path) as audio, _using_model() as model:
        return _run(model, audio, language=language, initial_prompt=initial_prompt,
                    beam_size=beam_size, want_segments=want_segments or want_words,
                    multilingual=multilingual, t0=t0, want_words=want_words, vad=vad, on_segment=on_segment)


@contextlib.contextmanager
def _model_input(path):
    """Decode small browser recordings directly into Whisper's mono sample array."""
    if path.lower().endswith((".webm", ".m4a", ".mp4", ".ogg", ".wav")) and os.path.getsize(path) <= 8 * 1024 * 1024:
        try:
            audio = decode_audio(path)
        except (FFmpegError, ValueError, RuntimeError, ZeroDivisionError):
            pass  # Retry unusual containers with the system decoder.
        else:
            yield audio
            return
    wav = _to_wav(path)
    try:
        yield wav
    finally:
        if wav != path:
            try:
                os.unlink(wav)
            except OSError:
                pass


def _run(model, wav: str, *, language: str | None, initial_prompt: str | None,
         beam_size: int, want_segments: bool, multilingual: bool, t0: float,
         want_words: bool = False, vad: bool | None = None, on_segment=None) -> dict:
    """Decode one wav with a model the caller holds."""
    segments, info = model.transcribe(
        wav,
        language=_language_or_none(language),
        # 5 is openai-whisper's own default. A live caller may pass 1 for
        # latency; nobody should lose quality by accident.
        beam_size=beam_size,
        initial_prompt=initial_prompt,
        multilingual=multilingual,
        condition_on_previous_text=not multilingual,
        chunk_length=30,
        vad_filter=(not multilingual) if vad is None else vad,
        word_timestamps=want_words,
    )
    # `segments` is a generator: consume it once, here.
    spans = []
    for s in segments:
        text = s.text.strip()
        if not text:
            continue
        if on_segment:
            on_segment(text)
        span = {"start": round(float(getattr(s, "start", 0.0) or 0.0), 3),
                "end": round(float(getattr(s, "end", 0.0) or 0.0), 3), "text": text}
        if want_words:
            span["words"] = [{"word": w.word.strip(), "start": round(float(w.start), 3),
                              "end": round(float(w.end), 3)}
                             for w in (getattr(s, "words", None) or []) if w.word.strip()]
        spans.append(span)
    result = {
        "text": " ".join(s["text"] for s in spans).strip(),
        "language": info.language,
        "duration": round(info.duration, 2),
        "infer_ms": round((time.time() - t0) * 1000),
    }
    if want_segments:
        result["segments"] = spans
    return result


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def _send(self, code: int, payload: dict):
        self._send_raw(code, json.dumps(payload).encode(), "application/json")

    def _send_raw(self, code: int, body: bytes, content_type: str):
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    # ─── GET ────────────────────────────────────────────────────────────────

    def do_GET(self):
        path = urlsplit(self.path).path
        if path == "/health":
            self._send(200, {"ok": True, "model": MODEL_NAME, "device": DEVICE,
                             "loaded": _model is not None})
        elif path == "/v1/models":
            # Open WebUI probes this before it will use a transcription endpoint.
            self._send(200, {
                "object": "list",
                "data": [{"id": MODEL_NAME, "object": "model", "owned_by": "local"}],
            })
        else:
            self._send(404, {"error": "not found"})

    # ─── POST ───────────────────────────────────────────────────────────────

    def do_POST(self):
        parts = urlsplit(self.path)
        path = parts.path
        query = parse_qs(parts.query)
        length = int(self.headers.get("Content-Length", 0))
        ctype = self.headers.get("Content-Type", "")
        raw = self.rfile.read(length)
        try:
            if path == "/warm":
                with _using_model():
                    self._send(200, {"loaded": True})
            elif path == "/transcribe":
                self._handle_native(raw, ctype, query)
            elif path == "/v1/audio/transcriptions":
                self._handle_openai(raw, ctype)
            else:
                self._send(404, {"error": "not found"})
        except GpuBusy as e:
            self._send(503, {"error": f"GPU busy: {e}"})
        except Exception as e:
            self._send(500, {"error": f"{type(e).__name__}: {e}"})

    def _native_result(self, stream, decode, *args, **options):
        if not stream:
            self._send(200, decode(*args, **options))
            return
        started = False

        def emit(frame):
            nonlocal started
            if not started:
                self.send_response(200)
                self.send_header("Content-Type", "application/x-ndjson")
                self.send_header("Connection", "close")
                self.end_headers()
                self.close_connection = True
                started = True
            self.wfile.write(json.dumps(frame).encode() + b"\n")
            self.wfile.flush()

        try:
            result = decode(*args, **options, on_segment=lambda text: emit({"segment": text}))
            emit({"result": result})
        except (BrokenPipeError, ConnectionResetError):
            self.close_connection = True
        except Exception:
            if not started:
                raise
            emit({"error": "Transcription interrupted"})

    def _handle_native(self, raw: bytes, ctype: str, query: dict):
        language = (query.get("language") or [None])[0]
        stream = query.get("stream") == ["1"]
        opts: dict = {}
        if ctype.startswith("application/json"):
            req = json.loads(raw)
            path = req.get("path")
            if not path or not os.path.isfile(path):
                self._send(400, {"error": "missing or invalid 'path'"})
                return
            self._native_result(stream, transcribe,
                path, req.get("language") or language,
                initial_prompt=req.get("initial_prompt"),
                beam_size=int(req.get("beam_size") or 5),
                want_segments=bool(req.get("segments")),
                multilingual=req.get("multilingual") is True,
                want_words=req.get("words") is True,
                vad=req["vad"] if isinstance(req.get("vad"), bool) else None,
            )
            return
        if ctype.startswith("multipart/form-data"):
            payload, fields = _parse_multipart(raw, ctype)
            if not payload:
                self._send(400, {"error": "no file part in multipart body"})
                return
            language = fields.get("language") or language
            opts = {
                "initial_prompt": fields.get("initial_prompt") or None,
                "beam_size": int(fields.get("beam_size") or 5),
                "want_segments": fields.get("segments") in ("1", "true", "True"),
                **_flag_opts(fields.get),
            }
        else:
            payload = raw
            opts = _flag_opts(lambda name: (query.get(name) or [None])[0])
        self._native_result(stream, self._transcribe_upload, payload, language, **opts)

    def _handle_openai(self, raw: bytes, ctype: str):
        """OpenAI /v1/audio/transcriptions, which OpenAI-compatible clients such as Open WebUI speak."""
        if not ctype.startswith("multipart/form-data"):
            self._send(400, {"error": "expected multipart/form-data with a file part"})
            return
        payload, fields = _parse_multipart(raw, ctype)
        if not payload:
            self._send(400, {"error": "no 'file' part in multipart body"})
            return
        fmt = fields.get("response_format") or "json"
        result = self._transcribe_upload(
            payload, fields.get("language"),
            # OpenAI calls it `prompt`; faster-whisper calls it `initial_prompt`.
            initial_prompt=fields.get("prompt") or None,
            want_segments=(fmt == "verbose_json"),
        )
        if fmt == "text":
            self._send_raw(200, (result["text"] + "\n").encode(), "text/plain")
        elif fmt == "verbose_json":
            self._send(200, {
                "task": "transcribe",
                "text": result["text"],
                "language": result["language"],
                "duration": result["duration"],
                "segments": [
                    {"id": i, **span} for i, span in enumerate(result["segments"])
                ],
            })
        else:
            # The plain `json` contract is {"text": ...} and nothing else.
            self._send(200, {"text": result["text"]})

    def _transcribe_upload(self, payload: bytes, language: str | None,
                           **opts) -> dict:
        tmp = _scratch_path(".audio")
        try:
            with open(tmp, "wb") as f:
                f.write(payload)
            return transcribe(tmp, language, **opts)
        finally:
            try:
                os.unlink(tmp)
            except OSError:
                pass

    def log_message(self, *args):
        pass  # quiet — systemd captures stdout if we want it


def _serve(host: str, port: int) -> ThreadingHTTPServer:
    httpd = ThreadingHTTPServer((host, port), Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    print(f"[whisper-server] listening on {host}:{port}", flush=True)
    return httpd


if __name__ == "__main__":
    # Load before listening: a resident server that 404s its own health check
    # for the first 10 seconds is worse than one that starts a little later.
    if not LAZY_LOAD:
        get_model()
    if IDLE_UNLOAD_S > 0:
        threading.Thread(target=_idle_reaper, daemon=True).start()
    if OPENAI_HOST:
        try:
            _serve(OPENAI_HOST, OPENAI_PORT)
        except OSError as e:
            # The docker bridge may not exist yet on a cold boot. Serving
            # loopback only beats refusing to start.
            print(f"[whisper-server] gateway listener unavailable ({e}); "
                  f"loopback only", flush=True)
    ThreadingHTTPServer((HOST, PORT), Handler).serve_forever()
