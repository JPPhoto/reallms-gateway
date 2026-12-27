"""Deterministic in-process fake of the observed llama.cpp model router.

Mirrors the observed llama.cpp router schemas (read-only observation
of build b13054-999c3ff8f):

- GET /props (router form) and GET /props?model=X
- GET /models and GET /v1/models -> {"data": [{id, aliases, tags, object,
  owned_by, created, status: {value: loaded|unloaded, args}}]}
- POST /v1/chat/completions (JSON or SSE)

The gateway NEVER calls lifecycle endpoints, so this
fake carries none: it serves only the two OpenAI routes; unknown
routes 404.

All requests are recorded in ``requests`` as (method, path, json) records
for exact contract assertions. Streaming is driven solely by
``FakeRouterServer.stream_chunks``. Everything is deterministic: no
sleeps, no threads.
"""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass

import httpx
import uvicorn
from asgi_body import read_asgi_body

BASE_URL = "http://fake-router"


@dataclass
class ModelRuntime:
    status: str = "unloaded"  # "loaded" | "unloaded" (observed schema values)


@dataclass
class RecordedRequest:
    method: str
    path: str
    json: object  # parsed body or None


def _error(status: int, message: str) -> dict:
    """Error shape observed on the real router."""
    return {
        "error": {"code": status, "message": message, "type": "invalid_request_error"}
    }


class FakeRouter:
    def __init__(self, *, models: dict[str, str] | None = None):
        """``models`` maps model id -> initial status ("loaded"/"unloaded")."""
        self.models: dict[str, ModelRuntime] = {}
        for model_id, status in (models or {}).items():
            self.models[model_id] = ModelRuntime(status=status)
        # Recorded traffic.
        self.requests: list[RecordedRequest] = []

    # -- routing ----------------------------------------------------------

    def record(self, request: httpx.Request) -> RecordedRequest:
        """Record traffic (shared by :meth:`handle` and the streaming
        seam so both paths record identical contract data)."""
        try:
            body = json.loads(request.content) if request.content else None
        except ValueError:
            body = None
        entry = RecordedRequest(method=request.method, path=request.url.path, json=body)
        self.requests.append(entry)
        return entry

    def handle(self, request: httpx.Request) -> httpx.Response:
        entry = self.record(request)
        path = request.url.path
        method = request.method
        if method == "GET" and path == "/props":
            return self._props(dict(request.url.params))
        if method == "GET" and path in ("/models", "/v1/models"):
            return self._model_listing()
        if method == "POST" and path == "/v1/chat/completions":
            return self._chat(entry.json)
        # No lifecycle routes: everything else -> 404.
        return httpx.Response(404, json=_error(404, f"unknown route {path}"))

    # -- endpoint implementations ------------------------------------------

    def _props(self, query: dict) -> httpx.Response:
        model = query.get("model")
        if model is None:
            return httpx.Response(
                200,
                json={
                    "role": "router",
                    "max_instances": 3,
                    "models_autoload": True,
                    "model_alias": "llama-server",
                    "model_path": "none",
                    "build_info": "fake-b13054-999c3ff8f",
                },
            )
        rt = self.models.get(model)
        if rt is None:
            return httpx.Response(404, json=_error(404, "unknown model"))
        return httpx.Response(
            200,
            json={
                "model": model,
                "build_info": "fake-b13054-999c3ff8f",
                "default_generation_settings": {
                    "params": {"seed": 42, "temperature": 0.0}
                },
            },
        )

    def _model_listing(self) -> httpx.Response:
        data = []
        for model_id, rt in self.models.items():
            data.append(
                {
                    "id": model_id,
                    "aliases": [],
                    "tags": [],
                    "object": "model",
                    "owned_by": "llamacpp",
                    "created": 0,
                    "status": {"value": rt.status, "args": ["--fake"]},
                }
            )
        return httpx.Response(200, json={"data": data})

    def _chat(self, body) -> httpx.Response:
        model = (body or {}).get("model")
        rt = self.models.get(model)
        if rt is None or rt.status != "loaded":
            # No implicit loading; backends/users own model lifetimes -
            # the gateway never loads anything.
            return httpx.Response(404, json=_error(404, "model not loaded"))
        if (body or {}).get("stream"):
            sse = b'data: {"choices":[{"delta":{"content":"hi"}}]}\n\ndata: [DONE]\n\n'
            return httpx.Response(
                200, content=sse, headers={"content-type": "text/event-stream"}
            )
        payload = {
            "id": "fake-chatcmpl",
            "object": "chat.completion",
            "model": model,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": "ok"},
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 8, "completion_tokens": 1, "total_tokens": 9},
        }
        return httpx.Response(200, json=payload)


# -- streaming seam ---------------------------------------------------------


def _httpx_request(scope, body: bytes) -> httpx.Request:
    """Rebuild an httpx.Request from an ASGI scope (routing/recording only;
    the origin is the fake's canonical BASE_URL)."""
    headers = {
        key.decode("latin-1"): value.decode("latin-1")
        for key, value in scope["headers"]
    }
    target = scope["path"]
    if scope.get("query_string"):
        target += "?" + scope["query_string"].decode("latin-1")
    return httpx.Request(
        scope["method"], f"{BASE_URL}{target}", headers=headers, content=body
    )


async def _send_httpx_response(send, response: httpx.Response) -> None:
    headers = [
        (key.encode("latin-1"), value.encode("latin-1"))
        for key, value in response.headers.multi_items()
    ]
    await send(
        {
            "type": "http.response.start",
            "status": response.status_code,
            "headers": headers,
        }
    )
    await send(
        {"type": "http.response.body", "body": response.content, "more_body": False}
    )


class FakeRouterServer:
    """Serves a :class:`FakeRouter` over a REAL socket (uvicorn, in-process,
    ephemeral port). Streaming chats relay ``stream_chunks`` byte-exactly,
    one entry per network chunk (may split JSON/UTF-8).
    Everything else delegates to :meth:`FakeRouter.handle` unchanged.
    Deterministic: bounded polling only, no sleep-based timing.
    """

    def __init__(self, fake: FakeRouter):
        self.fake = fake
        self.stream_chunks: list[bytes] = []
        self._server: uvicorn.Server | None = None
        self._task: asyncio.Task | None = None

    @property
    def port(self) -> int:
        return self._server.servers[0].sockets[0].getsockname()[1]

    async def start(self) -> int:
        # interface="asgi3" explicitly: uvicorn 0.56 misdetects a bound
        # async method as ASGI2 (its __call__ is a method-wrapper, not a
        # coroutine function — verified against the installed version).
        config = uvicorn.Config(
            self._asgi,
            host="127.0.0.1",
            port=0,
            log_level="warning",
            lifespan="off",
            interface="asgi3",
        )
        self._server = uvicorn.Server(config)
        self._task = asyncio.create_task(self._server.serve())
        while not self._server.started:
            await asyncio.sleep(0.001)  # bounded startup wait (1ms poll)
        return self.port

    async def stop(self) -> None:
        if self._server is not None:
            self._server.should_exit = True
        if self._task is not None:
            await self._task
            self._task = None
            self._server = None

    # -- ASGI ----------------------------------------------------------------

    async def _asgi(self, scope, receive, send) -> None:
        body = await read_asgi_body(receive)
        if body is None:
            return
        request = _httpx_request(scope, body)
        parsed = None
        if request.method == "POST" and request.url.path == "/v1/chat/completions":
            try:
                parsed = json.loads(body)
            except ValueError:
                parsed = None
        if (
            isinstance(parsed, dict)
            and parsed.get("stream")
            and request.url.path == "/v1/chat/completions"
        ):
            await self._serve_stream_chat(send, request, parsed)
            return
        await _send_httpx_response(send, self.fake.handle(request))

    async def _serve_stream_chat(self, send, request, parsed) -> None:
        self.fake.record(request)
        model = parsed.get("model")
        runtime = self.fake.models.get(model)
        if runtime is None or runtime.status != "loaded":
            # No implicit loading; same contract as _chat.
            await _send_httpx_response(
                send, httpx.Response(404, json=_error(404, "model not loaded"))
            )
            return
        # Manual ASGI streaming (not StreamingResponse): byte-exact relay
        # of the chunk plan, one send per chunk.
        await send(
            {
                "type": "http.response.start",
                "status": 200,
                "headers": [(b"content-type", b"text/event-stream")],
            }
        )
        for chunk in self.stream_chunks:
            await send({"type": "http.response.body", "body": chunk, "more_body": True})
        await send({"type": "http.response.body", "body": b"", "more_body": False})
