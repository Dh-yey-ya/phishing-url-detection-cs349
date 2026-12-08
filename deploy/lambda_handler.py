"""AWS Lambda entry point for the Flask demo.

Adapts a Lambda Function URL / API Gateway HTTP API (payload format 2.0) event
to WSGI and back, so the same `app.app:app` runs unchanged on Lambda, in a
container, or locally. Written out in full rather than pulling in a third-party
adapter, to keep the deployment dependency set to Flask + NumPy.
"""
from __future__ import annotations

import base64
import io
import sys
from pathlib import Path
from urllib.parse import urlencode

sys.path.insert(0, str(Path(__file__).resolve().parent))

from app.app import app as wsgi_app  # noqa: E402

# Responses with these content types are returned base64-encoded.
_BINARY_PREFIXES = ("image/", "audio/", "video/", "application/octet-stream",
                    "application/zip", "font/")


def _is_text(content_type: str) -> bool:
    ct = (content_type or "").split(";")[0].strip().lower()
    if not ct:
        return True
    if ct.startswith("text/"):
        return True
    if ct in ("application/json", "application/javascript", "application/xml",
              "image/svg+xml"):
        return True
    return not ct.startswith(_BINARY_PREFIXES)


def _build_environ(event: dict) -> dict:
    ctx = event.get("requestContext", {})
    http = ctx.get("http", {})
    method = http.get("method") or event.get("httpMethod") or "GET"
    path = http.get("path") or event.get("rawPath") or "/"

    # strip a stage prefix such as /default when API Gateway adds one
    stage = ctx.get("stage")
    if stage and stage != "$default" and path.startswith(f"/{stage}"):
        path = path[len(stage) + 1:] or "/"

    headers = {k.lower(): v for k, v in (event.get("headers") or {}).items()}

    qs = event.get("rawQueryString")
    if qs is None:
        params = event.get("queryStringParameters") or {}
        qs = urlencode(params)

    body = event.get("body") or ""
    raw = base64.b64decode(body) if event.get("isBase64Encoded") else body.encode("utf-8")

    environ = {
        "REQUEST_METHOD": method,
        "SCRIPT_NAME": "",
        "PATH_INFO": path,
        "QUERY_STRING": qs or "",
        "SERVER_NAME": headers.get("host", "lambda").split(":")[0],
        "SERVER_PORT": headers.get("x-forwarded-port", "443"),
        "SERVER_PROTOCOL": http.get("protocol", "HTTP/1.1"),
        "CONTENT_TYPE": headers.get("content-type", ""),
        "CONTENT_LENGTH": str(len(raw)),
        "wsgi.version": (1, 0),
        "wsgi.url_scheme": headers.get("x-forwarded-proto", "https"),
        "wsgi.input": io.BytesIO(raw),
        "wsgi.errors": sys.stderr,
        "wsgi.multithread": False,
        "wsgi.multiprocess": False,
        "wsgi.run_once": False,
    }
    for k, v in headers.items():
        environ["HTTP_" + k.upper().replace("-", "_")] = v
    # cookies arrive as a separate list in payload format 2.0
    cookies = event.get("cookies")
    if cookies:
        environ["HTTP_COOKIE"] = "; ".join(cookies)
    return environ


def handler(event, context):
    captured = {}

    def start_response(status, response_headers, exc_info=None):
        captured["status"] = int(status.split(" ", 1)[0])
        captured["headers"] = response_headers

    chunks = wsgi_app(_build_environ(event), start_response)
    try:
        payload = b"".join(chunks)
    finally:
        if hasattr(chunks, "close"):
            chunks.close()

    headers, cookies = {}, []
    for k, v in captured.get("headers", []):
        if k.lower() == "set-cookie":
            cookies.append(v)
        else:
            headers[k] = v

    text = _is_text(headers.get("Content-Type", ""))
    response = {
        "statusCode": captured.get("status", 500),
        "headers": headers,
        "isBase64Encoded": not text,
        "body": payload.decode("utf-8") if text
                else base64.b64encode(payload).decode("ascii"),
    }
    if cookies:
        response["cookies"] = cookies
    return response
