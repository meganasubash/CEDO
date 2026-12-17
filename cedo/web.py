"""Local browser interface. Launch from the repository with python -B -m cedo.web."""

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Lock

from cedo.chat import Chat
from cedo.telemetry import observed
from cedo.guardrails import input_risk, blocked

PAGE = Path(__file__).with_name("interface.html")
PORT = 8501


def unique_fields(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("Duplicate JSON field.")
    return obj


def serve(port=PORT):
    assistant = Chat()
    busy = Lock()
    class Handler(BaseHTTPRequestHandler):
        timeout = 15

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
                    status = assistant.company.retriever.store.status()
                    return self.reply(200, {k: status[k] for k in ("status", "documents", "chunks", "compatible") if k in status})
                except Exception:
                    return self.reply(503, {"error": "Index unavailable. Check the ingestion command below."})
            self.reply(404, {"error": "Unknown page."})

        def do_POST(self):
            if not self.local() or self.headers.get("Origin") != "http://" + self.headers["Host"]:
                return self.reply(403, {"error": "Open the assistant on localhost."})
            if self.path != "/ask":
                return self.reply(404, {"error": "Unknown request."})
            try:
                if self.headers.get("Transfer-Encoding") or len(self.headers.get_all("Content-Length", [])) != 1:
                    raise ValueError()
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= 16384 or self.headers.get_content_type() != "application/json":
                    raise ValueError()
                body = self.rfile.read(length)
                if len(body) != length:
                    raise ValueError()
                data = json.loads(body.decode("utf-8"), object_pairs_hook=unique_fields)
                if not isinstance(data, dict) or set(data) - {"question", "history"}:
                    raise ValueError()
                question = data["question"]
                history = data.get("history", [])
                reason = input_risk(question, history)
                if reason == "invalid":
                    raise ValueError()
                if reason:
                    refusal = observed(assistant.root, lambda: blocked(reason))
                    refusal.pop("telemetry", None)
                    return self.reply(200, refusal)
                # Bound the serialized context in bytes for the local model.
                while history and len(json.dumps({"previous_turns":history,"new_message":question},ensure_ascii=False).encode()) > 5300:
                    history = history[1:]
            except (KeyError, ValueError, TypeError, RecursionError, TimeoutError):
                return self.reply(400, {"error": "Enter a question of 1–1,000 characters."})
            if not busy.acquire(blocking=False):
                return self.reply(429, {"error": "Another question is running. Try again when it finishes."})
            try:
                result = assistant.answer(question.strip(), history=history)
            except Exception:
                return self.reply(503, {"error": "The local answering service could not complete this request."})
            finally:
                busy.release()
            # Keep model diagnostics and internal retrieval data off the web API.
            public = {k: result[k] for k in ("status", "scope", "answer", "request_id") if k in result}
            public["citations"] = [{k: c[k] for k in (
                "source_label", "title", "location", "filename", "version", "document_id", "supporting_passage"
            ) if k in c} for c in result.get("citations", [])]
            self.reply(200, public)

    with ThreadingHTTPServer(("127.0.0.1", port), Handler) as server:
        print(f"CEDO is running at http://127.0.0.1:{port}", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    serve()
