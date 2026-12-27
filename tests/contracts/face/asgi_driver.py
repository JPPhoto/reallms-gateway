"""Shared ASGI request harness for the face contract tests."""

import asyncio


async def asgi_request(  # noqa: PLR0913, PLR0917 -- the harness signature IS the face tests' request surface
    app, method, path, body=b"", headers=None, chunks=None, stall_after_chunks=False
):
    request_headers = {name.lower(): value for name, value in (headers or {}).items()}
    request_headers.setdefault("host", "gw")
    if chunks is None:
        chunks = (body,) if body else ()
        if body:
            request_headers.setdefault("content-length", str(len(body)))
    else:
        chunks = tuple(chunks)

    receive_calls = 0
    chunk_index = 0
    response_status = None
    response_headers = {}
    response_body = bytearray()

    async def receive():
        nonlocal receive_calls, chunk_index
        receive_calls += 1
        if chunk_index < len(chunks):
            chunk = chunks[chunk_index]
            chunk_index += 1
            return {
                "type": "http.request",
                "body": chunk,
                "more_body": chunk_index < len(chunks) or stall_after_chunks,
            }
        if stall_after_chunks:
            await asyncio.Event().wait()
        return {"type": "http.request", "body": b"", "more_body": False}

    async def send(message):
        nonlocal response_status, response_headers
        if message["type"] == "http.response.start":
            response_status = message["status"]
            response_headers = {
                name.decode("ascii").lower(): value.decode("latin-1")
                for name, value in message.get("headers", [])
            }
        elif message["type"] == "http.response.body":
            response_body.extend(message.get("body", b""))

    scope = {
        "type": "http",
        "asgi": {"version": "3.0", "spec_version": "2.3"},
        "http_version": "1.1",
        "method": method,
        "path": path,
        "raw_path": path.encode("ascii"),
        "scheme": "http",
        "query_string": b"",
        "server": ("gw", 80),
        "client": ("127.0.0.1", 123),
        "headers": [
            (name.encode("ascii"), value.encode("latin-1"))
            for name, value in request_headers.items()
        ],
    }
    await app(scope, receive, send)
    return (response_status, bytes(response_body), receive_calls, response_headers)
