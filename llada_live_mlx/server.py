"""Small single-user loopback demo. MLX inference stays on the server thread."""
import base64
import io
import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
import secrets
import time

import mlx.core as mx
import numpy as np
import soundfile as sf

from .live import Call
from .talker import Talker
from .thinker import Thinker


class Demo(HTTPServer):
    thinker = talker = call = session = None
    last_use = 0

    def service_actions(self):
        if self.talker and time.monotonic() - self.last_use > 180:
            self.thinker = self.talker = self.call = self.session = None
            mx.clear_cache()

    def run(self, path, body, key):
        if path == "/start":
            language = json.loads(body)["language"]
            if language not in ("zh", "en"):
                raise ValueError("Unknown language")
            self.call = None
            self.thinker = self.thinker or Thinker(self.root)
            self.talker = self.talker or Talker(self.root)
            self.call = Call(self.thinker, self.talker, self.root, language)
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
            self.session = self.call = None
            return {}
        if path != "/step" or len(body) != 12800:
            raise ValueError("Expected 400 ms of mono PCM16")
        wave = np.frombuffer(body, dtype="<i2").astype(np.float32) / 32768.
        event, audio = self.call.step(wave)
        pcm = (audio * 32767).astype("<i2").tobytes()
        return dict(state=event["state"], text=event["text"], end=event["turn_eos"],
                    pcm=base64.b64encode(pcm).decode())


class Handler(BaseHTTPRequestHandler):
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
            self.send(Path(__file__).with_name("index.html").read_bytes(), "text/html; charset=utf-8")
        elif self.path == "/health":
            self.send(dict(service="llada-live-mlx", loaded=self.server.talker is not None))
        else:
            self.send_error(404)

    def do_POST(self):
        origin = f"http://127.0.0.1:{self.server.server_port}"
        if (self.headers.get("Origin") != origin or self.headers.get("X-Live") != "1"
                or self.headers.get("Host") != origin[7:]):
            return self.send_error(403)
        try:
            size = int(self.headers.get("Content-Length", -1))
            if not 0 <= size <= 16000:
                return self.send_error(413)
            data = self.server.run(self.path, self.rfile.read(size), self.headers.get("X-Session"))
            self.server.last_use = time.monotonic()
            self.send(data, "audio/wav" if isinstance(data, bytes) else "application/json")
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception as exc:
            self.send(dict(error=str(exc)), status=400)


def serve_local(root, port):
    with Demo(("127.0.0.1", port), Handler) as server:
        server.root = root
        print(f"http://127.0.0.1:{server.server_port}", flush=True)
        server.serve_forever()
