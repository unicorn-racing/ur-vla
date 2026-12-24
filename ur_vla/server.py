"""Policy server: the model on a GPU computer, the car or simulator connects with RemotePolicy.

    python -m ur_vla.server --model jeongsang-ryu/ur-vla-500m --host 127.0.0.1 --port 8600

There is no password: use --host 0.0.0.0 only inside a network you trust.
"""

import argparse
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np

MAX_BODY = 4_000_000


def make_server(policy, host, port):
    lock = threading.Lock()  # one image at a time on the GPU

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def _reply(self, code, body, kind="application/json"):
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            self._reply(200, b'{"status": "ready"}')

        def do_POST(self):
            size = int(self.headers.get("Content-Length", 0))
            if not 0 < size <= MAX_BODY:
                self.close_connection = True
                return self._reply(413, b'{"error": "bad size"}')
            head, _, raw = self.rfile.read(size).partition(b"\n")
            try:
                h = json.loads(head)
                image = np.frombuffer(raw, np.uint8).reshape(h["shape"])
                with lock:
                    plan = policy.act(image, str(h["instruction"]), float(h["speed"]))
            except (ValueError, KeyError, TypeError) as e:
                return self._reply(400, json.dumps(dict(error=str(e))).encode())
            self._reply(200, plan.to_json().encode())

        def log_message(self, *a):
            pass

    return ThreadingHTTPServer((host, port), Handler)


def main():
    from .policy import DEFAULT_MODEL, Policy

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8600)
    ap.add_argument("--no-text", action="store_true", help="act without writing the reasoning (faster)")
    ap.add_argument("--no-compile", action="store_true")
    a = ap.parse_args()
    policy = Policy(a.model, think=not a.no_text, compile=False if a.no_compile else None)
    print(f"ready: http://{a.host}:{a.port} ({policy.device})", flush=True)
    make_server(policy, a.host, a.port).serve_forever()


if __name__ == "__main__":
    main()
