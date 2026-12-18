"""Small local generation adapter; no retrieval or UI dependencies."""

from dataclasses import dataclass
import json
import os
import time
from urllib.error import HTTPError, URLError
from urllib.request import ProxyHandler, Request, build_opener

from cedo.telemetry import model_request
from cedo.guardrails import sensitive
from cedo.prompt_guard import copied


class ModelServiceError(RuntimeError):
    """A runtime failure, distinct from missing knowledge."""


class OutputLimitError(ModelServiceError):
    """The model exhausted its response budget."""


@dataclass(frozen=True)
class GenerationResult:
    text: str
    model: str
    elapsed_seconds: float
    prompt_tokens: int | None
    completion_tokens: int | None


class OllamaGenerator:
    def __init__(self):
        self.model = os.getenv("CEDO_MODEL", "qwen2.5:1.5b")
        # Process more input tokens at once without changing the context or output limit.
        self.threads = int(os.getenv("CEDO_THREADS", min(os.cpu_count() or 4, 6)))
        self.batch = int(os.getenv("CEDO_BATCH", "256"))
        if not 1 <= self.threads <= 64 or not 1 <= self.batch <= 512:
            raise ValueError("CEDO_THREADS must be 1-64 and CEDO_BATCH must be 1-512.")
        self.timeout = float(os.getenv("CEDO_TIMEOUT_SECONDS", "180"))
        if not 0 < self.timeout <= 600:
            raise ValueError("CEDO_TIMEOUT_SECONDS must be between 0 and 600.")
        # Explicit loopback address and no proxy: generation stays on this device.
        self.opener = build_opener(ProxyHandler({}))

    def generate(self, system: str, user: str, *, response_schema=None,
                 max_tokens=160, keep_alive=0) -> GenerationResult:
        if not 1 <= max_tokens <= 512:
            raise ValueError("Output budget must be 1-512 tokens.")
        # Only instructions live in the system role. Reject credential-like
        # values even when they originate in a modified local template.
        if sensitive(system) or sensitive(user):
            raise ModelServiceError("Sensitive material detected. Request stopped locally.")
        # Qwen's byte-level tokenizer cannot require more tokens than UTF-8 bytes.
        # Leave ample room for its chat template and the bounded JSON response.
        if len((system + user).encode("utf-8")) > 7000:
            raise ModelServiceError("Prompt exceeds the conservative local context budget.")
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "stream": False,
            "keep_alive": keep_alive,
            "options": {"temperature": 0, "seed": 42, "num_ctx": 8192,
                        "num_predict": max_tokens, "num_thread": self.threads, "num_gpu": 0, "num_batch": self.batch, "use_mmap": True},
        }
        if response_schema is not None:
            payload["format"] = response_schema
        start = time.perf_counter()
        prompt_tokens = 0
        completion_tokens = 0
        for attempt in range(2):
            data = model_request(self._request, payload)
            for key in ("prompt_eval_count", "eval_count"):
                count = data.get(key)
                if key == "prompt_eval_count":
                    prompt_tokens = prompt_tokens + count if prompt_tokens is not None and count is not None else None
                else:
                    completion_tokens = completion_tokens + count if completion_tokens is not None and count is not None else None
            if data.get("done_reason") != "length":
                break
            if attempt:
                raise OutputLimitError("The local model could not complete the answer. Try asking about one point at a time.")
            payload["options"]["num_predict"] = max(128, 2 * max_tokens)
            instruction = ("Return only compact JSON using the required fields." if response_schema
                           else "Give a short, complete answer in at most four sentences.")
            payload["messages"][0]["content"] = system + "\n" + instruction

        message = data.get("message")
        text = message.get("content") if isinstance(message, dict) else None
        if data.get("done") is not True or not isinstance(text, str) or not text.strip():
            raise ModelServiceError("Ollama returned an empty or incomplete response.")
        if sensitive(text) or copied(text, payload["messages"][0]["content"]):
            raise ModelServiceError("The model response failed safety checks.")
        return GenerationResult(text.strip(), data.get("model", self.model),
                                round(time.perf_counter() - start, 3), prompt_tokens, completion_tokens)

    def _request(self, payload):
        request = Request("http://127.0.0.1:11434/api/chat",
                          data=json.dumps(payload).encode("utf-8"),
                          headers={"Content-Type": "application/json"}, method="POST")

        try:
            with self.opener.open(request, timeout=self.timeout) as response:
                data = json.load(response)
        except HTTPError as exc:
            raise ModelServiceError(
                f"Ollama returned HTTP {exc.code}. Check that the configured model is installed."
            ) from exc
        except (URLError, TimeoutError, OSError) as exc:
            raise ModelServiceError(
                "Local Ollama is unavailable or timed out. Start Ollama and retry."
            ) from exc
        except (ValueError, UnicodeError) as exc:
            raise ModelServiceError("Ollama returned invalid JSON.") from exc
        if not isinstance(data, dict):
            raise ModelServiceError("Ollama returned an invalid response.")
        return data
