"""Shared gated-stream fakes for the in-flight stream tests (the
capability-propagation in-flight test and the reload test):
``GatedStream``
pauses mid-stream so a test can prove a request is in flight, and
``gated_stream_handler`` is the MockTransport handler that serves the
FIRST request as a gated SSE stream and later requests as JSON.
Deterministic event-driven interleaving, no sleep."""

import asyncio

import httpx


class GatedStream(httpx.AsyncByteStream):
    """Chunk plan that pauses mid-stream: chunk[0] flows, then the
    stream blocks on ``gate`` until the test releases it (proof the
    request is in flight). Deterministic interleaving, no sleep."""

    def __init__(self, chunks, started: asyncio.Event, gate: asyncio.Event):
        self._chunks = chunks
        self._started = started
        self._gate = gate

    async def __aiter__(self):
        yield self._chunks[0]
        self._started.set()
        await self._gate.wait()
        for chunk in self._chunks[1:]:
            yield chunk


def gated_stream_handler(
    chunks, started: asyncio.Event, gate: asyncio.Event, json_model: str
):
    """Build the MockTransport handler + its contacted-hosts list: the
    FIRST request gets the gated SSE stream (the in-flight proof);
    every later request gets a JSON reply carrying ``json_model``.
    The returned ``contacted`` list collects request hosts in order."""
    contacted: list[str] = []
    first = True

    def handler(request):
        nonlocal first
        contacted.append(request.url.host)
        if first:
            first = False
            return httpx.Response(
                200,
                stream=GatedStream(chunks, started, gate),
                headers={"content-type": "text/event-stream"},
            )
        return httpx.Response(
            200,
            json={"model": json_model, "choices": []},
            headers={"content-type": "application/json"},
        )

    return handler, contacted
