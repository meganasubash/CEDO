"""Local browser interface. Launch from the repository with python -B -m cedo.web."""

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Lock

from cedo.chat import Chat

PAGE = Path(__file__).with_name("interface.html")
PORT = 8501


def serve(port=PORT):
    assistant = Chat()
    busy = Lock()
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def reply(self, status, value, html=False):
            body = value if html else json.dumps(value).encode()
            self.send_response(status)
            self.send_header("Content-Type", "text/html; charset=utf-8" if html else "application/json")
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Security-Policy", "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def local(self):
            return self.headers.get("Host") in {f"127.0.0.1:{port}", f"localhost:{port}"}

        def do_GET(self):
            if not self.local():
                return self.reply(403, {"error": "Use the localhost address."})
            if self.path == "/":
                return self.reply(200, PAGE.read_bytes(), True)
            if self.path == "/status":
                try:
                    return self.reply(200, assistant.company.retriever.store.status())
                except Exception:
                    return self.reply(503, {"error": "Index unavailable. Check the ingestion command below."})
            self.reply(404, {"error": "Unknown page."})

        def do_POST(self):
            if not self.local() or self.headers.get("Origin") != "http://" + self.headers["Host"]:
                return self.reply(403, {"error": "Open the assistant on localhost."})
            if self.path != "/ask":
                return self.reply(404, {"error": "Unknown request."})
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= 16384 or self.headers.get_content_type() != "application/json":
                    raise ValueError()
                data = json.loads(self.rfile.read(length))
                question = data["question"]
                history = data.get("history", [])
                if not isinstance(history, list) or len(history) > 4:
                    raise ValueError()
                for turn in history:
                    if not isinstance(turn, dict) or set(turn) != {"question","answer","scope"}:
                        raise ValueError()
                    if not all(isinstance(v,str) for v in turn.values()) or turn["scope"] not in {"general","company","unclear"}:
                        raise ValueError()
                # Bound the serialized context in bytes for the local model.
                while history and len(json.dumps({"previous_turns":history,"new_message":question},ensure_ascii=False).encode()) > 5300:
                    history = history[1:]
                if not isinstance(question, str) or not 0 < len(question.strip()) <= 1000:
                    raise ValueError()
            except (KeyError, ValueError, TypeError):
                return self.reply(400, {"error": "Enter a question of 1–1,000 characters."})
            if not busy.acquire(blocking=False):
                return self.reply(429, {"error": "Another question is running. Try again when it finishes."})
            try:
                result = assistant.answer(question.strip(), history=history)
            except Exception:
                return self.reply(503, {"error": "The local answering service could not complete this request."})
            finally:
                busy.release()
            self.reply(200, result)

    with ThreadingHTTPServer(("127.0.0.1", port), Handler) as server:
        print(f"CEDO is running at http://127.0.0.1:{port}", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    serve()
