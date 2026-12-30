"""Local voice demo with concurrent HTTP connections and one MLX worker."""
import base64
import errno
import io
import json
import logging
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import secrets
import time

import mlx.core as mx
import numpy as np
import soundfile as sf

from .live import Call
from .microphone import Microphone
from .talker import Talker
from .thinker import Thinker

log = logging.getLogger(__name__)


class Demo(ThreadingHTTPServer):
    thinker = talker = call = session = None
    last_use = 0
    verbose = False
    silence_db = -37

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # Browsers may open idle sockets. Accept them independently but keep
        # MLX operations and the single session on one ordered worker.
        self.worker = ThreadPoolExecutor(max_workers=1)

    def server_close(self):
        super().server_close()
        if hasattr(self, "worker"):
            self.worker.shutdown()

    def service_actions(self):
        if self.talker and time.monotonic() - self.last_use > 180:
            self.worker.submit(self.release_idle).result()

    def release_idle(self):
        if self.talker and time.monotonic() - self.last_use > 180:
            self.thinker = self.talker = self.call = self.session = self.mic = None
            mx.clear_cache()
            log.info("Idle for 3 minutes. Released models.")

    def dispatch(self, path, body, key):
        self.last_use = time.monotonic()
        return self.run(path, body, key)

    def run(self, path, body, key):
        if path == "/start":
            options = json.loads(body)
            language = options["language"]
            expressive = options.get("expressive", False)
            if not isinstance(expressive, bool):
                raise ValueError("Expected a boolean expressive setting")
            if language not in ("zh", "en"):
                raise ValueError("Unknown language")
            started = time.monotonic()
            log.info("Starting call (%s, %s). %s", language, "para" if expressive else "default",
                     "Reusing loaded models." if self.thinker else "Loading Thinker and Talker…")
            self.call = None
            self.thinker = self.thinker or Thinker(self.root)
            self.talker = self.talker or Talker(self.root)
            self.call = Call(self.thinker, self.talker, self.root, language, expressive=expressive)
            self.mic = Microphone(self.silence_db)
            self.pending_reply = False
            self.quiet_ticks = 8
            self.chunks = 0
            self.last_state = None
            self.speaking = False
            self.last_gated = None
            log.info("Ready in %.2f s. Microphone silence threshold: %d dBFS.",
                     time.monotonic() - started, self.silence_db)
            self.session = secrets.token_hex(16)
            return dict(session=self.session)
        if path == "/tts":
            data = json.loads(body)
            text = data["text"].strip()
            if not 1 <= len(text) <= 120:
                raise ValueError("Enter 1 to 120 characters")
            self.talker = self.talker or Talker(self.root)
            audio = np.concatenate(list(self.talker.stream(text, max_frames=1000)))
            buf = io.BytesIO()
            sf.write(buf, audio, 24000, format="WAV", subtype="PCM_16")
            return buf.getvalue()
        if not self.session or key != self.session:
            raise ValueError("Call ended. Start a new call.")
        if path == "/stop":
            log.info("Call ended after %d chunks (%.1f s of input).", self.chunks, self.chunks * 0.4)
            self.session = self.call = self.mic = None
            return {}
        if path != "/step" or len(body) not in (12800, 25600):
            raise ValueError("Expected 400 ms of mono PCM16")
        wave = np.frombuffer(body, dtype="<i2").astype(np.float32) / 32768.
        started = time.monotonic()
        playback = wave[6400:] if len(wave) == 12800 else np.zeros_like(wave)
        wave, db, reason, vad, echo = self.mic.process(wave[:6400], playback)
        gated = reason != "voice"
        event, audio = self.advance(wave, gated)
        if self.verbose and self.call.expressive and "voice_style" in event:
            log.info("Talker style: %s", event["voice_style"] or "default")
        self.chunks += 1
        pcm = (audio * 32767).astype("<i2").tobytes()
        elapsed = round((time.monotonic() - started) * 1000)
        speaking = bool(audio.size)
        state = event["state"]
        if (self.verbose or self.chunks % 10 == 0 or state != self.last_state
                or gated != self.last_gated or speaking != self.speaking or elapsed > 400):
            log.info("Chunk %d | input %d dBFS | %s | vad %.2f | echo %.2f | %s | %d ms | reply %d ms%s",
                     self.chunks, db, reason, vad, echo, state, elapsed, audio.size // 24,
                     " | slower than real time" if elapsed > 400 else "")
        self.last_state, self.speaking, self.last_gated = state, speaking, gated
        return dict(state=event["state"], text=event["text"], end=event["turn_eos"],
                    chunks=self.chunks, input_db=db, gated=gated, input_state=reason, elapsed_ms=elapsed,
                    offline=event.get("delegation_started", False),
                    pcm=base64.b64encode(pcm).decode())

    def advance(self, wave, gated):
        # Only fresh speech can open a turn. Keep rendering queued audio after
        # turn_eos without letting the Thinker invent another user request.
        if not gated:
            self.pending_reply = True
            self.quiet_ticks = 0
        else:
            self.quiet_ticks += 1
            if not self.pending_reply:
                if self.quiet_ticks <= 8:
                    self.call.session.step(wave, force_silence=True)
                return dict(state="silence", text="", turn_eos=False), self.call.drain()
        event, audio = self.call.step(wave)
        if event["turn_eos"] or (self.quiet_ticks >= 5 and event["state"] in ("listen", "silence")):
            self.pending_reply = False
        return event, audio


class Handler(BaseHTTPRequestHandler):
    timeout = 15

    def log_message(self, *args):
        pass

    def send(self, data, kind="application/json", status=200):
        if not isinstance(data, bytes):
            data = json.dumps(data).encode()
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Frame-Options", "DENY")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path == "/":
            log.info("Call page opened. Waiting for Start call.")
            self.send(Path(__file__).with_name("index.html").read_bytes(), "text/html; charset=utf-8")
        elif self.path == "/health":
            self.send(dict(service="llada-live-mlx", loaded=self.server.talker is not None))
        else:
            self.send_error(404)

    def do_POST(self):
        origin = f"http://127.0.0.1:{self.server.server_port}"
        if (self.headers.get("Origin") != origin or self.headers.get("X-Live") != "1"
                or self.headers.get("Host") != origin[7:]):
            log.warning("Rejected request. Open %s in this browser.", origin)
            return self.send(dict(error=f"Open {origin} to start a call."), status=403)
        try:
            size = int(self.headers.get("Content-Length", -1))
            if not 0 <= size <= 25600:
                return self.send_error(413)
            future = self.server.worker.submit(
                self.server.dispatch, self.path, self.rfile.read(size), self.headers.get("X-Session")
            )
            data = future.result()
            self.send(data, "audio/wav" if isinstance(data, bytes) else "application/json")
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception as exc:
            log.warning("Request failed (%s).", type(exc).__name__)
            self.send(dict(error=str(exc)), status=400)


def serve_local(root, port, verbose=False, silence_db=-37):
    logging.basicConfig(format="%(asctime)s  %(message)s", datefmt="%H:%M:%S", level=logging.INFO)
    for component in ("thinker", "talker"):
        path = root / component / "model.safetensors"
        if not path.is_file():
            raise SystemExit(f"Missing {path}. Use --model /path/to/model before serve.")
    try:
        server = Demo(("127.0.0.1", port), Handler)
    except OSError as exc:
        if exc.errno == errno.EADDRINUSE:
            raise SystemExit(f"Port {port} is in use. Stop the existing server or choose another --port.") from None
        raise
    with server:
        server.root = root
        server.verbose = verbose
        server.silence_db = silence_db
        log.info("Model directory: %s", root.resolve())
        log.info("Open http://127.0.0.1:%d and select Start call. Press Ctrl+C to stop.", server.server_port)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            log.info("Server stopped.")
