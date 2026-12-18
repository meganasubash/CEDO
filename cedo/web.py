"""Loopback FastAPI service. Launch with python -B -m cedo.web."""
import asyncio
import json
from importlib.resources import files
from pathlib import Path
from threading import Lock

import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.openapi.docs import get_swagger_ui_html
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from cedo.api import ChatRequest, ChatResponse, Error, Health, IndexStatus, Inventory, Metrics, inventory, metrics
from cedo.chat import Chat
from cedo.guardrails import blocked, input_risk
from cedo.telemetry import observed

PAGE = Path(__file__).with_name("interface.html")
PORT = 8501
CHAT = "/api/v1/chat"
INVALID = "Enter a question of 1–1,000 characters."
CSP = ("default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; "
       "connect-src 'self'; frame-ancestors 'none'; base-uri 'none'")
DOC_CSP = CSP.replace("script-src", "script-src 'self'").replace("style-src", "style-src 'self'") + "; img-src 'self' data:"
ERRORS = {
    400: ("invalid_request", "Invalid JSON, question or conversation history."),
    403: ("forbidden", "Use the localhost address."),
    404: ("not_found", "Unknown endpoint."),
    405: ("method_not_allowed", "Method not allowed."),
    413: ("body_too_large", "The request body exceeds 16 KiB."),
    415: ("unsupported_media_type", "Send UTF-8 application/json."),
    422: ("validation_error", "Invalid question or conversation history."),
    429: ("busy", "Another question is running. Try again when it finishes."),
    503: ("unavailable", "The local service could not complete this request."),
}


def unique_fields(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("Duplicate JSON field.")
    return obj


def error(request, status):
    legacy = request.url.path in ("/ask", "/status")
    if legacy and status in (413, 415, 422):
        status = 400
    code, message = ERRORS[status]
    if legacy:
        if status == 400:
            message = INVALID
        elif status == 403 and request.method == "POST":
            message = "Open the assistant on localhost."
        elif status == 503:
            message = ("Index unavailable. Check the ingestion command below." if request.url.path == "/status"
                       else "The local answering service could not complete this request.")
    return JSONResponse({"error": message} if legacy else {"code": code, "error": message}, status_code=status)


async def validate_transport(request, hosts):
    headers = request.headers
    if len(headers.getlist("host")) != 1 or headers["host"] not in hosts:
        return 403
    if request.method != "POST":
        return None
    origins = headers.getlist("origin")
    if (origins or request.url.path != CHAT) and origins != ["http://" + headers["host"]]:
        return 403
    if request.url.path not in (CHAT, "/ask"):
        return 404
    if "transfer-encoding" in headers or len(headers.getlist("content-length")) != 1:
        return 400
    try:
        size = int(headers["content-length"])
        if size > 16384:
            return 413
        if size < 1:
            return 400
        if (len(headers.getlist("content-type")) != 1
                or headers["content-type"].split(";")[0].strip().lower() != "application/json"):
            return 415
        body = await asyncio.wait_for(request.body(), timeout=15)
        if len(body) != size:
            return 400
        # FastAPI parses the cached body. Reject duplicate keys before it can discard them.
        parsed = json.loads(body.decode("utf-8"), object_pairs_hook=unique_fields)
        json.dumps(parsed, ensure_ascii=False, allow_nan=False).encode("utf-8")
    except (ValueError, TypeError, RecursionError, TimeoutError):
        return 400
    return None


def create_app(assistant=None, port=PORT):
    assistant = assistant if assistant is not None else Chat()
    busy = Lock()
    hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}
    app = FastAPI(title="CEDO local knowledge assistant", version=Health().version,
                  description="Loopback API for the synthetic demonstration corpus.",
                  docs_url=None, redoc_url=None, swagger_ui_oauth2_redirect_url=None,
                  redirect_slashes=False, responses={
                      i: {"model": Error, "description": ERRORS[i][1]} for i in (403, 503)})

    @app.middleware("http")
    async def local_only(request: Request, call_next):
        try:
            status = await validate_transport(request, hosts)
            response = error(request, status) if status else await call_next(request)
        except Exception:
            response = error(request, 503)
        response.headers["Cache-Control"] = "no-store"
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Content-Security-Policy"] = DOC_CSP if request.url.path == "/docs" else CSP
        return response

    @app.exception_handler(RequestValidationError)
    async def invalid(request, exc):
        return error(request, 422)

    @app.exception_handler(StarletteHTTPException)
    async def failed(request, exc):
        return error(request, exc.status_code if exc.status_code in ERRORS else 503)

    @app.get("/", include_in_schema=False)
    def page():
        return HTMLResponse(PAGE.read_bytes())

    @app.get("/docs", include_in_schema=False)
    def docs():
        return get_swagger_ui_html(openapi_url="/openapi.json", title="CEDO API",
            swagger_js_url="/docs/swagger-ui-bundle.js", swagger_css_url="/docs/swagger-ui.css",
            swagger_favicon_url="data:,", swagger_ui_parameters={"validatorUrl": None})

    @app.get("/docs/{asset}", include_in_schema=False)
    def docs_asset(asset: str):
        if asset not in ("swagger-ui-bundle.js", "swagger-ui.css"):
            raise HTTPException(404)
        return FileResponse(files("swagger_ui") / "static" / asset,
                            media_type="text/javascript" if asset.endswith(".js") else "text/css")

    @app.get("/api/v1/health", tags=["Service"])
    def health() -> Health:
        """Check API liveness without loading models or opening the index."""
        return Health()

    @app.get("/status", include_in_schema=False, response_model_exclude_none=True)
    @app.get("/api/v1/index/status", tags=["Knowledge"], response_model_exclude_none=True)
    def index_status() -> IndexStatus:
        """Show the active index size and embedding compatibility."""
        return IndexStatus.model_validate(assistant.company.retriever.store.status())

    @app.get("/api/v1/documents", tags=["Knowledge"])
    def documents() -> Inventory:
        """List indexed document metadata, including authority flags, without source text."""
        return inventory(assistant.company.retriever.store)

    @app.get("/api/v1/metrics", tags=["Service"])
    def performance() -> Metrics:
        """Summarize up to 1,000 recent local query records, including evaluations."""
        return metrics(assistant.root)

    @app.post("/ask", include_in_schema=False, response_model_exclude_none=True)
    @app.post(CHAT, tags=["Chat"], response_model_exclude_none=True, responses={
        i: {"model": Error, "description": ERRORS[i][1]} for i in (400, 413, 415, 422, 429)})
    def ask(payload: ChatRequest, request: Request) -> ChatResponse:
        """Answer a question with optional recent turns. A safety refusal returns status blocked."""
        question = payload.question
        history = [turn.model_dump() for turn in payload.history]
        reason = input_risk(question, history)
        if reason == "invalid":
            raise HTTPException(422)
        if reason:
            return ChatResponse.model_validate(observed(assistant.root, lambda: blocked(reason)))
        while history and len(json.dumps({"previous_turns": history, "new_message": question},
                                         ensure_ascii=False).encode()) > 5300:
            history = history[1:]
        if not busy.acquire(blocking=False):
            raise HTTPException(429)
        try:
            result = assistant.answer(question.strip(), history=history)
        finally:
            busy.release()
        if request.url.path == CHAT and result["status"] in {
                "model_error", "retrieval_error", "input_or_index_error", "exception"}:
            raise HTTPException(503)
        return ChatResponse.model_validate(result)

    return app


def serve(port=PORT):
    uvicorn.run(create_app(port=port), host="127.0.0.1", port=port, access_log=False,
                proxy_headers=False, server_header=False)


if __name__ == "__main__":
    serve()
