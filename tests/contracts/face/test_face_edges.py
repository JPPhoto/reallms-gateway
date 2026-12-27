import json

from asgi_driver import asgi_request

from reallms_gateway.gateway.registry import DestinationRegistry
from reallms_gateway.gateway.upstream import create_gateway_app


async def test_content_length_limit_includes_exact_boundary():
    app = create_gateway_app(
        DestinationRegistry(),
        {},
        max_request_bytes=64,
        host_check=False,
    )
    base_body = b'{"model":"qwen4"}'
    boundary_body = base_body + b" " * (64 - len(base_body))
    assert len(boundary_body) == 64
    status, response_body, receive_calls, _ = await asgi_request(
        app, "POST", "/v1/chat/completions", body=boundary_body
    )
    assert status == 503
    assert json.loads(response_body) == {
        "error": {
            "message": "no destination available: all candidates failed to connect",
            "type": "server_error",
            "code": "all_candidates_unreachable",
        }
    }
    assert receive_calls == 1


async def test_model_credential_replaces_global_credential_for_chat():
    app = create_gateway_app(
        DestinationRegistry(),
        {},
        global_api_key="gateway-key",
        model_keys={"qwen4": "model-key"},
        host_check=False,
    )
    body = b'{"model":"qwen4","messages":[]}'

    status, response_body, _, _ = await asgi_request(
        app, "POST", "/v1/chat/completions", body=body
    )
    assert status == 401
    assert json.loads(response_body) == {
        "error": {
            "code": 401,
            "message": "missing or invalid API key",
            "type": "authentication_error",
        }
    }

    status, _, _, _ = await asgi_request(
        app,
        "POST",
        "/v1/chat/completions",
        body=body,
        headers={"authorization": "Bearer gateway-key"},
    )
    assert status == 401

    status, response_body, _, _ = await asgi_request(
        app,
        "GET",
        "/v1/models",
        headers={"authorization": "Bearer model-key"},
    )
    assert status == 401
    assert json.loads(response_body) == {
        "error": {
            "code": 401,
            "message": "missing or invalid API key",
            "type": "authentication_error",
        }
    }

    status, response_body, _, _ = await asgi_request(
        app,
        "GET",
        "/v1/models",
        headers={"authorization": "Bearer gateway-key"},
    )
    assert status == 200
    assert json.loads(response_body) == {"object": "list", "data": []}


async def test_empty_listing_and_chat_report_empty_public_results():
    app = create_gateway_app(DestinationRegistry(), {})
    status, body, _, _ = await asgi_request(app, "GET", "/v1/models")
    assert status == 200
    assert json.loads(body) == {"object": "list", "data": []}

    for chat_body in (b"{", b"{}"):
        status, body, _, _ = await asgi_request(
            app,
            "POST",
            "/v1/chat/completions",
            body=chat_body,
            headers={"host": "gw"},
        )
        assert status == 400
        if chat_body == b"{":
            assert json.loads(body) == {
                "error": {
                    "code": 400,
                    "message": "malformed JSON body",
                    "type": "invalid_request_error",
                }
            }
        else:
            assert json.loads(body) == {
                "error": {
                    "code": 400,
                    "message": "model is required and must be a string",
                    "type": "invalid_request_error",
                }
            }

    chat_body = json.dumps({"model": "missing", "messages": [], "stream": True}).encode(
        "utf-8"
    )
    status, body, _, headers = await asgi_request(
        app,
        "POST",
        "/v1/chat/completions",
        body=chat_body,
    )
    assert status == 503
    assert json.loads(body) == {
        "error": {
            "message": "no destination available: all candidates failed to connect",
            "type": "server_error",
            "code": "all_candidates_unreachable",
        }
    }
    assert "text/event-stream" not in headers.get("content-type", "")
