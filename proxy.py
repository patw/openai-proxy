"""
Proxy forwarding logic — sends requests to the real backend, captures usage,
and falls back only to a model's explicitly configured ``fallback``.

Upstream content encoding: never advertise zstd upstream (see
``_build_forward_headers``). Some backends sit behind a CDN that compresses a
zstd-negotiated response but omits ``Content-Encoding``, so the body arrives as
bare zstd frames. A client that then hands those bytes to ``json.loads`` dies
with a UnicodeDecodeError, which turn handlers tend to swallow as an empty
answer. Asking only for ``gzip, deflate`` keeps every response decodable and
correctly labelled.
"""

import atexit
import json
import os
import re
import threading
import time
import httpx
from urllib.parse import urlparse
from flask import Response, stream_with_context, jsonify

from usage_tracker import extract_usage_from_json, extract_usage_from_sse_line, record_usage
from models_config import get_model, get_model_by_tag
from storage import get_settings
from api_adapters import (api_format, prepare_request, normalize_response, upstream_path,
                          StreamAdapter, TranslationError)


def get_timeout(settings: dict) -> httpx.Timeout:
    """Build an httpx timeout from global settings."""
    seconds = int(settings.get("proxy_timeout_seconds", 120))
    if seconds <= 0:
        seconds = 120
    return httpx.Timeout(connect=10.0, read=seconds, write=seconds, pool=10.0)


# ---------------------------------------------------------------------------
# Shared HTTP client
# ---------------------------------------------------------------------------
# One long-lived client for the whole process so TCP + TLS connections to the
# backends are pooled and reused.  Building a fresh httpx.Client per request
# meant a full handshake on every call — typically 100-300ms of dead time
# against a remote provider.
#
# httpx.Client is thread-safe, so waitress's worker threads can share it.  The
# timeout is *not* baked into the client (it comes from settings and can change
# at runtime), so every call passes `timeout=` explicitly.

_client_lock = threading.Lock()
_shared_client: httpx.Client | None = None


def get_http_client() -> httpx.Client:
    """Return the process-wide pooled HTTP client, creating it on first use."""
    global _shared_client
    with _client_lock:
        if _shared_client is None:
            # The pool must be at least as large as the server's worker thread
            # count, or it — not the threads — becomes the concurrency ceiling,
            # and requests start failing with PoolTimeout once the pool is
            # saturated for longer than the pool timeout.
            threads = int(os.getenv("PROXY_THREADS", 32))
            max_conns = max(100, threads * 2)
            _shared_client = httpx.Client(
                limits=httpx.Limits(max_keepalive_connections=max(20, threads),
                                    max_connections=max_conns,
                                    keepalive_expiry=90.0),
            )
        return _shared_client


def reset_http_client() -> None:
    """Close and drop the shared client (used at shutdown and by tests)."""
    global _shared_client
    with _client_lock:
        if _shared_client is not None:
            try:
                _shared_client.close()
            except Exception:
                pass
        _shared_client = None


atexit.register(reset_http_client)


# ---------------------------------------------------------------------------
# Unsupported-option sanitization
# ---------------------------------------------------------------------------

REASONING_TOP_LEVEL_KEYS = {
    "reasoning_effort",
    "reasoning",
    "reasoning_history",
    "thinking",
    "reasoning_format",
    "include_reasoning",
}

REASONING_MESSAGE_KEYS = {
    "reasoning",
    "reasoning_content",
    "reasoning_details",
}

UNSUPPORTED_OPTION_ERROR_MARKERS = (
    "reasoning_effort",
    "reasoning_history",
    "reasoning_content",
    "reasoning_details",
    "include_reasoning",
    "reasoning_format",
    "stream_options",
    "unsupported parameter",
    "unknown parameter",
    "unknown field",
    "extra inputs are not permitted",
    "unrecognized request argument",
)

# Backwards-compatible alias — the marker list covers more than reasoning now.
UNSUPPORTED_REASONING_ERROR_MARKERS = UNSUPPORTED_OPTION_ERROR_MARKERS


def _sanitize_unsupported_options(body: bytes) -> tuple[bytes, bool]:
    """Strip optional request fields a backend may reject, for a retry.

    Covers the reasoning-specific request/message fields and ``stream_options``
    (which we inject ourselves for usage tracking — see ``_rewrite_body_model``,
    and which older/local backends often reject).

    Returns (new_body, changed). If the body isn't JSON/object, returns it
    unchanged.
    """
    try:
        data = json.loads(body)
    except Exception:
        return body, False
    if not isinstance(data, dict):
        return body, False

    changed = False
    for key in list(REASONING_TOP_LEVEL_KEYS):
        if key in data:
            data.pop(key, None)
            changed = True

    if "stream_options" in data:
        data.pop("stream_options", None)
        changed = True

    messages = data.get("messages")
    if isinstance(messages, list):
        for msg in messages:
            if isinstance(msg, dict):
                for key in list(REASONING_MESSAGE_KEYS):
                    if key in msg:
                        msg.pop(key, None)
                        changed = True

    if not changed:
        return body, False
    return json.dumps(data).encode("utf-8"), True


def _would_inject_usage(body: bytes, settings: dict) -> bool:
    """True if _rewrite_body_model would add stream_options to this body."""
    if not settings.get("stream_include_usage", True):
        return False
    try:
        data = json.loads(body)
    except Exception:
        return False
    return (isinstance(data, dict) and bool(data.get("stream"))
            and "stream_options" not in data)


def _unsupported_responses_sampling_option(resp, body: bytes) -> str | None:
    """Retry only when Responses explicitly rejects a sent sampling parameter.

    Do not retry unknown 400s: a retry could duplicate a request the provider
    actually processed. Even this retry is limited to named unsupported fields.
    """
    if getattr(resp, "status_code", None) != 400:
        return None
    try:
        sent = json.loads(body)
        error = resp.json().get("error", {})
        if not isinstance(error, dict):
            return None
        message = error.get("message", "")
        param = error.get("param")
        if (error.get("type") != "invalid_request_error"
                or not re.search(r"\b(?:not supported|unsupported)\b", message, re.I)):
            return None
        for option in ("temperature", "top_p"):
            if option in sent and (param == option or (not param and re.search(rf"\b{option}\b", message))):
                return option
    except (ValueError, TypeError, AttributeError):
        return None
    return None


def _looks_like_unsupported_option_error(resp) -> bool:
    """Heuristic for providers that reject unknown optional parameters."""
    if resp is None or getattr(resp, "status_code", None) != 400:
        return False
    try:
        text = resp.text.lower()
    except Exception:
        return False
    return any(marker in text for marker in UNSUPPORTED_OPTION_ERROR_MARKERS)

# ---------------------------------------------------------------------------
# Path resolution (ported from original)
# ---------------------------------------------------------------------------

def _resolve_path(incoming_path: str, base_url: str) -> str:
    """Stitch the incoming path onto the base URL, avoiding duplicate segments."""
    incoming = [s for s in incoming_path.split("/") if s]
    parsed = urlparse(base_url)
    base_segments = [s for s in parsed.path.split("/") if s]

    if incoming and base_segments and incoming[0] == base_segments[-1]:
        incoming = incoming[1:]

    remainder = "/".join(incoming)
    base = base_url.rstrip("/")
    return f"{base}/{remainder}" if remainder else base


# ---------------------------------------------------------------------------
# Model lookup
# ---------------------------------------------------------------------------

def resolve_model(requested_model: str | None) -> dict | None:
    """
    Resolve the requested model name to a full config dict.
    Returns None if the model is unknown.
    """
    if not requested_model:
        return None

    if requested_model in ("fast", "smart", "local"):
        return get_model_by_tag(requested_model)

    return get_model(requested_model)


# ---------------------------------------------------------------------------
# Cost calculation
# ---------------------------------------------------------------------------

def calculate_cost(model: dict, usage: dict, duration_seconds: float, settings: dict) -> float:
    """
    Calculate the cost of a request.

    For remote models:  token-based pricing.
    For local models:   wattage × duration × electricity cost.
    """
    if model.get("type") == "local":
        wattage = settings.get("local_model_max_wattage", 300)
        price_kwh = settings.get("electricity_cost_per_kwh", 0.12)
        hours = duration_seconds / 3600.0
        kwh = (wattage / 1000.0) * hours
        return kwh * price_kwh

    # Remote model — token pricing
    it = usage.get("input_tokens", 0)
    ot = usage.get("output_tokens", 0)
    ct = usage.get("cached_tokens", 0)

    iprice = model.get("input_price_per_million", 0)
    oprice = model.get("output_price_per_million", 0)
    cprice = model.get("cached_price_per_million", 0)

    # NOTE: input_tokens from OpenAI includes cached tokens.
    # We must exclude them here since they're priced separately
    # at the cached rate — otherwise they'd be double-counted.
    non_cached_input = max(it - ct, 0)

    cost = (non_cached_input / 1_000_000) * iprice
    cost += (ot / 1_000_000) * oprice
    cost += (ct / 1_000_000) * cprice
    return cost


# ---------------------------------------------------------------------------
# Request building (shared by streaming and non-streaming paths)
# ---------------------------------------------------------------------------

def _rewrite_body_model(body: bytes, model: dict, method: str,
                        settings: dict | None = None,
                        inject_usage: bool = True):
    """Rewrite the JSON `model` field to the backend's expected name.

    Also opts the request into streaming usage reporting: OpenAI-compatible
    backends only emit a `usage` block mid-stream when the request carries
    `stream_options: {"include_usage": true}`, and most clients never send it.
    Without this, every streaming request would be recorded as costing $0 —
    which defeats the point of the tracker.  Controlled by the
    `stream_include_usage` setting, and skipped on a retry (`inject_usage`)
    after a backend has rejected the option.

    Returns (new_body, requested_model_name). Leaves the body untouched if
    it isn't a POST with a JSON object.
    """
    new_body = body
    requested_model = "?"
    if method == "POST" and body:
        try:
            data = json.loads(body)
            requested_model = data.get("model", "?")
            data["model"] = model["api_model_name"]

            want_usage = (settings or {}).get("stream_include_usage", True)
            if (inject_usage and want_usage and data.get("stream")
                    and "stream_options" not in data):
                data["stream_options"] = {"include_usage": True}

            new_body = json.dumps(data).encode("utf-8")
        except Exception as exc:  # noqa: BLE001 - never fail a request here
            # Silent before 2026-11-03. A body we cannot rewrite is forwarded
            # verbatim, so the backend sees it and reports its own parse error while
            # this proxy logs nothing - which is how a truncated body reached the
            # engine with no trace of where it was mangled.
            print(f"[body] could not rewrite the model field ({len(body)} bytes): "
                  f"{type(exc).__name__}: {exc} - forwarding the body unchanged",
                  flush=True)
    return new_body, requested_model


def _build_forward_headers(headers: dict, model: dict, method: str) -> dict:
    """Copy client headers, dropping hop-by-hop ones and overriding auth/host.

    Supports two authentication styles via the optional ``api_key_header`` field:
      - Default (unset or empty): ``Authorization: Bearer <key>`` (OpenAI-style)
      - ``"api-key"``: ``api-key: <key>`` (Azure OpenAI-style)
      - Any other value: that header name, raw key value (custom providers)
    """
    fwd_headers = {}
    for k, v in headers.items():
        kl = k.lower()
        if kl in ("host", "content-length", "transfer-encoding", "connection",
                  "authorization", "accept-encoding"):
            continue
        fwd_headers[k] = v

    # Also drop the custom auth header if the client is sending one — we'll
    # replace it with the model's own key.
    api_key_header = model.get("api_key_header", "").strip()
    if api_key_header:
        for k in list(fwd_headers.keys()):
            if k.lower() == api_key_header.lower():
                del fwd_headers[k]

    # Ensure Content-Type is set for POST requests
    if method == "POST" and "content-type" not in {k.lower() for k in fwd_headers}:
        fwd_headers["Content-Type"] = "application/json"

    # Ask only for encodings we can always decode, whatever the client negotiated
    # (see the module note). httpx builds that advertise zstd make this necessary:
    # an unlabelled zstd body forwarded to them is unparseable JSON.
    fwd_headers["accept-encoding"] = "gzip, deflate"

    fwd_headers["host"] = urlparse(model["base_url"]).netloc
    if api_format(model) == "anthropic_messages" and method == "POST":
        # Do not forward client-specific keys/version headers or Bearer tokens.
        for k in list(fwd_headers):
            if k.lower() in ("x-api-key", "anthropic-version", "anthropic-beta"):
                del fwd_headers[k]
        fwd_headers["anthropic-version"] = "2023-06-01"
        api_key_header = "x-api-key"
    if model.get("api_key"):
        if api_key_header:
            fwd_headers[api_key_header] = model["api_key"]
        else:
            fwd_headers["authorization"] = f"Bearer {model['api_key']}"
    return fwd_headers


# ---------------------------------------------------------------------------
# Forwarding — non-streaming
# ---------------------------------------------------------------------------

def _forward_non_streaming(model: dict, method: str, path: str,
                           headers: dict, body: bytes, settings: dict,
                           inject_usage: bool = True):
    """
    Forward a non-streaming request to the backend.

    Returns (response, usage_dict_or_None).
    """
    if path == "/v1/chat/completions" and api_format(model) != "chat_completions":
        target_path, new_body = prepare_request(model, path, body)
        requested_model = json.loads(body).get("model", "?")
    else:
        target_path = path
        new_body, requested_model = _rewrite_body_model(body, model, method, settings,
                                                        inject_usage=inject_usage)
    url = _resolve_path(target_path, model["base_url"])
    fwd_headers = _build_forward_headers(headers, model, method)
    if target_path != path:
        for key in list(fwd_headers):
            if key.lower() in ("stream-options", "openai-organization", "openai-project"):
                del fwd_headers[key]

    # flush=True: stdout is a pipe to journald, so an unflushed print can sit in
    # the buffer for hours. That hid the request log for a whole diagnosis
    # (2026-11-10) while error paths printed immediately and appeared alone.
    print(f"[{model['name']}] {method} {url}  (requested: '{requested_model}' "
          f"→ using: '{model['api_model_name']}')", flush=True)

    resp = get_http_client().request(method, url, headers=fwd_headers,
                                     content=new_body,
                                     timeout=get_timeout(settings))

    # Log response for non-2xx so we can diagnose backend errors
    if resp.status_code >= 400:
        try:
            body_preview = resp.text[:500]
            print(f"[{model['name']}] ← {resp.status_code}: {body_preview}", flush=True)
        except Exception:
            print(f"[{model['name']}] ← {resp.status_code} (body unreadable)")

    # Try to extract usage from response body
    usage = None
    if resp.status_code < 400:
        try:
            resp_data = resp.json()
            if path == "/v1/chat/completions" and api_format(model) != "chat_completions":
                resp_data = normalize_response(model, resp_data)
            usage = extract_usage_from_json(resp_data)
        except Exception:
            pass

    return resp, usage


# ---------------------------------------------------------------------------
# Forwarding — streaming (SSE)
# ---------------------------------------------------------------------------

def _open_upstream_stream(model: dict, method: str, path: str,
                          headers: dict, body: bytes, settings: dict,
                          inject_usage: bool = True):
    """
    Open a streaming request to the backend and return (stream_ctx, resp)
    with the response status/headers available but the body not yet consumed.

    This lets the caller inspect resp.status_code *before* committing a status
    to the client — which is what makes streaming error-passthrough and
    fallback possible. The caller owns closing stream_ctx (via _close_stream)
    or handing it to the streaming generator.

    Raises the usual httpx errors if the connection can't be established.
    """
    if path == "/v1/chat/completions" and api_format(model) != "chat_completions":
        target_path, new_body = prepare_request(model, path, body)
        requested_model = json.loads(body).get("model", "?")
    else:
        target_path = path
        new_body, requested_model = _rewrite_body_model(body, model, method, settings,
                                                        inject_usage=inject_usage)
    url = _resolve_path(target_path, model["base_url"])
    fwd_headers = _build_forward_headers(headers, model, method)
    if target_path != path:
        for key in list(fwd_headers):
            if key.lower() in ("stream-options", "openai-organization", "openai-project"):
                del fwd_headers[key]

    print(f"[{model['name']}] {method} {url} (stream)  (requested: '{requested_model}' "
          f"→ using: '{model['api_model_name']}')", flush=True)

    stream_ctx = get_http_client().stream(method, url, headers=fwd_headers,
                                          content=new_body,
                                          timeout=get_timeout(settings))
    resp = stream_ctx.__enter__()  # sends the request, reads status + headers
    return stream_ctx, resp


def _close_stream(stream_ctx) -> None:
    """Release an upstream streaming connection back to the shared pool.

    The client itself is process-wide and must NOT be closed here.
    """
    try:
        stream_ctx.__exit__(None, None, None)
    except Exception:
        pass


def _stream_response(stream_ctx, up_resp, model: dict,
                     settings: dict, t0: float, path: str = "/v1/chat/completions") -> Response:
    """
    Build a Flask streaming Response that proxies SSE bytes from an already-open
    upstream response, then records usage once the stream completes.

    This is the fix for streaming usage tracking: usage is recorded inside the
    generator's finally block (after the client has consumed the stream), not
    before streaming begins.
    """
    native = path == "/v1/chat/completions" and api_format(model) != "chat_completions"

    def generate():
        usage = None
        adapter = StreamAdapter(model) if native else None
        event = None
        pending_data = []
        try:
            for line in up_resp.iter_lines():
                if not native:
                    yield (line + "\n").encode("utf-8")
                    if line.startswith("data: "):
                        parsed = extract_usage_from_sse_line(line[6:])
                        if parsed:
                            usage = parsed
                    continue
                if line.startswith("event:"):
                    event = line[6:].strip()
                elif line.startswith("data:"):
                    pending_data.append(line[5:].lstrip())
                elif line == "" and pending_data:
                    payload = "\n".join(pending_data)
                    pending_data = []
                    if payload != "[DONE]":
                        data = json.loads(payload)
                        for chunk in adapter.feed(event or data.get("type"), data):
                            yield f"data: {json.dumps(chunk)}\n\n".encode("utf-8")
                            if chunk.get("usage"):
                                usage = extract_usage_from_json(chunk)
                    event = None
            if native:
                if pending_data:
                    payload = "\n".join(pending_data)
                    if payload != "[DONE]":
                        data = json.loads(payload)
                        for chunk in adapter.feed(event or data.get("type"), data):
                            yield f"data: {json.dumps(chunk)}\n\n".encode("utf-8")
                            if chunk.get("usage"):
                                usage = extract_usage_from_json(chunk)
                if not adapter.received_terminal:
                    print(f"[{model['name']}] upstream stream ended without a completion event")
                    yield b"data: {\"error\": \"Upstream stream ended without a completion event\"}\n\n"
                else:
                    yield b"data: [DONE]\n\n"
        except (TranslationError, ValueError, KeyError, TypeError) as exc:
            print(f"[{model['name']}] stream translation failed: {exc}")
            yield f"data: {json.dumps({'error': str(exc)})}\n\n".encode("utf-8")
        finally:
            _close_stream(stream_ctx)
            try:
                duration = time.time() - t0
                record_usage_for_model(model, usage, duration, settings)
            except Exception as e:
                print(f"[{model['name']}] failed to record streaming usage: {e}")

    return Response(
        stream_with_context(generate()),
        status=200,
        headers={"Content-Type": "text/event-stream", "Cache-Control": "no-cache"},
    )


# ---------------------------------------------------------------------------
# Top-level proxy handler
# ---------------------------------------------------------------------------

def handle_proxy_request(method: str, path: str, headers: dict, body: bytes):
    """
    Full proxy request handler.

    1. Resolve the requested model to a backend config.
    2. Forward the request (to the model's explicit fallback if one is set).
    3. Capture and record usage.
    4. Return a Flask Response.
    """
    # ---- Parse the body ----
    # An unreadable body is a *client* error and must say so. Until 2026-11-03 it
    # fell through as requested_model=None, so every malformed POST answered
    # "Unknown model: 'None'" - which blames the model for a body problem and cost
    # an hour of chasing a phantom chunked-encoding bug (chunked was fine all along).
    if not body:
        print("[proxy] request body is empty", flush=True)
        return jsonify({"error": "request body is empty"}), 400
    try:
        req_data = json.loads(body)
    except (ValueError, TypeError) as exc:
        print(f"[proxy] unparseable request body ({len(body)} bytes): {exc}", flush=True)
        return jsonify({"error": f"request body is not valid JSON: {exc}"}), 400
    if not isinstance(req_data, dict):
        print("[proxy] request body is not a JSON object", flush=True)
        return jsonify({"error": "request body must be a JSON object"}), 400
    requested_model = req_data.get("model")

    # ---- Resolve model ----
    model = resolve_model(requested_model)
    if model is None:
        return jsonify({"error": f"Unknown model: '{requested_model}'"}), 400

    if not model.get("enabled", True):
        return jsonify({"error": f"Model '{requested_model}' is disabled."}), 400

    is_streaming = bool(req_data.get("stream", False))

    settings = get_settings()
    if path == "/v1/chat/completions" and api_format(model) != "chat_completions":
        try:
            prepare_request(model, path, body)
        except TranslationError as exc:
            return jsonify({"error": exc.as_error(api_format(model))}), 400

    # ---- Determine fallback ----
    primary = model
    fallback = None
    # No automatic `fast` <-> `smart` failover (removed 2026-11-10).
    #
    # The pairing retried a 429/5xx on the other tag with the same body. In an
    # agent harness that inverts the cost model: a long chat is 90%+ cached input
    # on the primary, so the first fallback pays full input price on a route that
    # has never seen the history, and when the client retries the primary -- the
    # failure was transient -- the primary's prefix cache is invalidated too, so
    # the same history is billed at full price twice. Any tool result big enough
    # to move past the cache threshold makes that the common case, not the edge.
    #
    # A model may still opt in explicitly by naming another model in its
    # `fallback` field. That is a deliberate choice, so there is no capability
    # guessing: the fallback gets the request as-is (native adapters translate
    # images into their own format). If it refuses, the error below names both
    # routes instead of relaying the fallback's verdict as the caller's fault.
    # Nothing sets the field today, so 429/5xx reaches the client with its real
    # status (and Retry-After) and the client's own retry does the work -- which
    # is what Pengy, the OpenAI SDK and most agents implement.
    explicit = (primary.get("fallback") or "").strip()
    if explicit and explicit != primary["name"]:
        fallback = get_model(explicit)
        if fallback is None:
            print(f"[fallback] '{primary['name']}' names an unknown fallback "
                  f"'{explicit}'; ignoring it", flush=True)

    # ---- Forward to primary ----
    resp, usage, duration, error = _attempt_forward(
        primary, method, path, headers, body, is_streaming, settings
    )

    # ---- Fallback on failure ----
    if error and fallback:
        print(f"[fallback] Primary '{primary['name']}' failed ({error}), "
              f"trying '{fallback['name']}'...")
        primary_resp = resp
        try:
            if path == "/v1/chat/completions" and api_format(fallback) != "chat_completions":
                prepare_request(fallback, path, body)
        except TranslationError as exc:
            return _build_error_response(f"Fallback request unsupported: {exc}", primary_resp)
        resp, usage, duration, error2 = _attempt_forward(
            fallback, method, path, headers, body, is_streaming, settings
        )
        if error2:
            # Both failed — pass through whichever upstream response we have,
            # preferring the fallback's (it is the more recent attempt).
            return _build_error_response(error, resp or primary_resp)
        if resp is not None and resp.status_code >= 400:
            # The fallback answered with a non-retryable status. That is the
            # *fallback's* verdict on a request it was never picked for, not the
            # client's error: reporting it verbatim told the caller its request
            # was bad ("400 Invalid image or video input") when the route it
            # asked for had merely been busy (measured 2026-11-10). Keep the
            # primary's status so client backoff still sees 429/5xx.
            detail = resp.get_data(as_text=True)[:300]
            status = primary_resp.status_code if primary_resp is not None else 502
            # The upstream's own words beat "HTTP 429" in a message a human reads.
            primary_detail = ""
            if primary_resp is not None:
                try:
                    primary_detail = (json.loads(primary_resp.get_data(as_text=True))
                                      .get("error") or {}).get("message") or ""
                except (ValueError, AttributeError):
                    primary_detail = primary_resp.get_data(as_text=True)[:200]
            print(f"[fallback] '{fallback['name']}' also failed "
                  f"(HTTP {resp.status_code}): {detail}", flush=True)
            headers = {"Content-Type": "application/json"}
            if primary_resp is not None and primary_resp.headers.get("Retry-After"):
                headers["Retry-After"] = primary_resp.headers["Retry-After"]
            return Response(json.dumps({"error": {
                "message": (f"Primary '{primary['name']}' failed ({error}"
                            + (f": {primary_detail}" if primary_detail else "")
                            + f"); fallback '{fallback['name']}' answered HTTP "
                              f"{resp.status_code}: {detail}"),
                "type": "proxy_error",
                "primary_status": primary_resp.status_code if primary_resp is not None else None,
                "fallback_status": resp.status_code,
            }}), status=status, headers=headers)
        # Fallback succeeded — record usage under the fallback model
        record_usage_for_model(fallback, usage, duration, settings)
        return resp

    if error:
        return _build_error_response(error, resp)

    # Primary succeeded
    record_usage_for_model(primary, usage, duration, settings)
    return resp


def _attempt_forward_streaming(model: dict, method: str, path: str, headers: dict,
                               body: bytes, settings: dict, t0: float):
    """
    Attempt a streaming forward.

    Returns (response, usage, duration, error) like _attempt_forward. On
    success the response streams the body and records usage itself, so the
    returned usage is always None (record_usage_for_model no-ops on None).

    Because we inspect the upstream status before emitting any bytes, an
    error status can trigger fallback (5xx/429) or be surfaced to the client
    (other 4xx) instead of being masked as a 200 stream.
    """
    attempt_body = body
    inject_usage = True
    removed_sampling = set()
    for option_retry in range(3 if api_format(model) == "openai_responses" else 2):
        try:
            stream_ctx, up = _open_upstream_stream(
                model, method, path, headers, attempt_body, settings,
                inject_usage=inject_usage,
            )
        except TranslationError as e:
            return None, None, time.time() - t0, f"Invalid upstream request: {e}"
        except httpx.ConnectError as e:
            return None, None, time.time() - t0, f"Connection error: {e}"
        except httpx.ReadTimeout as e:
            return None, None, time.time() - t0, f"Timeout: {e}"
        except httpx.RemoteProtocolError as e:
            return None, None, time.time() - t0, f"Protocol error: {e}"

        status = up.status_code

        if status < 400:
            # Success — stream the body; usage is recorded when it completes.
            resp = _stream_response(stream_ctx, up, model, settings, t0, path)
            return resp, None, time.time() - t0, None

        # Error response — buffer its (small) body so we can inspect/forward it.
        try:
            err_body = up.read()
        except Exception:
            err_body = b""
        err_headers = _filter_response_headers(up.headers)
        _close_stream(stream_ctx)

        if api_format(model) == "openai_responses" and status == 400:
            class _ErrorCarrier:
                status_code = status

                def json(self):
                    return json.loads(err_body)
            option = _unsupported_responses_sampling_option(_ErrorCarrier(), attempt_body)
            if option and option not in removed_sampling and option_retry < 2:
                removed_sampling.add(option)
                updated = json.loads(attempt_body)
                updated.pop(option)
                attempt_body = json.dumps(updated).encode("utf-8")
                print(f"[{model['name']}] retrying Responses stream without unsupported {option}")
                continue

        # Chat-completions path: retry without optional parameters on explicit
        # rejection, while the upstream stream is still uncommitted.
        if (api_format(model) == "chat_completions" and option_retry == 0 and status == 400
                and any(m in err_body.decode("utf-8", "replace").lower()
                        for m in UNSUPPORTED_OPTION_ERROR_MARKERS)):
            sanitized_body, changed = _sanitize_unsupported_options(body)
            # Dropping our injected stream_options also makes the retry
            # different, even when the client's own body is unchanged.
            if changed or _would_inject_usage(body, settings):
                print(f"[{model['name']}] retrying without unsupported options (stream)")
                attempt_body = sanitized_body if changed else body
                inject_usage = False  # don't re-add stream_options on the retry
                continue

        duration = time.time() - t0
        # Keep the upstream response as the error carrier. If no fallback is
        # configured it is passed through verbatim, so clients still see the
        # real status (and headers like Retry-After on a 429) instead of a
        # synthetic 502.
        err_resp = Response(err_body, status=status, headers=err_headers)
        if _should_fallback(status):
            return err_resp, None, duration, f"HTTP {status}"
        # Non-retryable error — surface it to the client (no fallback).
        return err_resp, None, duration, None


def _attempt_forward(model: dict, method: str, path: str, headers: dict,
                     body: bytes, is_streaming: bool, settings: dict):
    """
    Try to forward a request to *model*.

    Returns (response, usage_dict, duration_seconds, error_str).
    Exactly one of (response, usage) or error will be meaningful.
    """
    t0 = time.time()

    try:
        if is_streaming:
            return _attempt_forward_streaming(model, method, path, headers, body, settings, t0)
        else:
            hx_resp, usage = _forward_non_streaming(model, method, path, headers, body, settings)
            if path == "/v1/chat/completions" and api_format(model) == "openai_responses":
                attempt_body = body
                removed_sampling = set()
                for _ in range(2):
                    option = _unsupported_responses_sampling_option(hx_resp, attempt_body)
                    if not option or option in removed_sampling:
                        break
                    removed_sampling.add(option)
                    updated = json.loads(attempt_body)
                    updated.pop(option)
                    attempt_body = json.dumps(updated).encode("utf-8")
                    print(f"[{model['name']}] retrying Responses without unsupported {option}")
                    hx_resp, usage = _forward_non_streaming(
                        model, method, path, headers, attempt_body, settings,
                    )
            if api_format(model) == "chat_completions" and _looks_like_unsupported_option_error(hx_resp):
                sanitized_body, changed = _sanitize_unsupported_options(body)
                if changed or _would_inject_usage(body, settings):
                    print(f"[{model['name']}] retrying without unsupported options")
                    hx_resp, usage = _forward_non_streaming(
                        model, method, path, headers,
                        sanitized_body if changed else body, settings,
                        inject_usage=False,
                    )
            duration = time.time() - t0

            status = hx_resp.status_code
            # Convert httpx.Response → Flask Response
            resp_headers = _filter_response_headers(hx_resp.headers)
            content = hx_resp.content
            if (status < 400 and path == "/v1/chat/completions"
                    and api_format(model) != "chat_completions"):
                try:
                    content = json.dumps(normalize_response(model, hx_resp.json())).encode("utf-8")
                except (TranslationError, ValueError, KeyError, TypeError) as exc:
                    return None, None, duration, f"Invalid upstream response: {exc}"
                resp_headers["Content-Type"] = "application/json"
                for key in list(resp_headers):
                    if key.lower() in ("content-range", "etag", "content-md5"):
                        del resp_headers[key]
            flask_resp = Response(
                content,
                status=status,
                headers=resp_headers,
            )

            # Even when the status is fallback-eligible we hand the response
            # back as the error carrier, so a failure with no fallback
            # configured reaches the client with its real status and headers.
            if _should_fallback(status):
                return flask_resp, usage, duration, f"HTTP {status}"
            return flask_resp, usage, duration, None

    except httpx.ConnectError as e:
        return None, None, time.time() - t0, f"Connection error: {e}"
    except httpx.ReadTimeout as e:
        return None, None, time.time() - t0, f"Timeout: {e}"
    except httpx.RemoteProtocolError as e:
        return None, None, time.time() - t0, f"Protocol error: {e}"
    except Exception as e:
        return None, None, time.time() - t0, f"Unexpected error: {e}"


_HOP_BY_HOP_RESPONSE_HEADERS = (
    "connection", "keep-alive", "proxy-authenticate", "proxy-authorization",
    "te", "trailers", "transfer-encoding", "upgrade", "content-encoding",
    "content-length",
)


def _filter_response_headers(headers) -> dict:
    """Strip hop-by-hop headers that a WSGI app is not allowed to set (PEP 3333)."""
    return {k: v for k, v in headers.items() if k.lower() not in _HOP_BY_HOP_RESPONSE_HEADERS}


def _should_fallback(status_code: int) -> bool:
    return status_code >= 500 or status_code == 429


def _build_error_response(error: str, resp):
    """Return the client's error response when a forward attempt failed.

    *resp*, when present, is the already-converted Flask Response holding the
    upstream status, body and headers — pass it through untouched so clients
    keep the real status code (429 vs 500) and any Retry-After header, which
    is what their backoff logic keys off.  Only when the request never
    produced a response at all (connection error, timeout) do we synthesize
    a 502.
    """
    if resp is not None:
        return resp
    return jsonify({"error": error}), 502


def record_usage_for_model(model: dict, usage: dict | None,
                           duration_seconds: float, settings: dict):
    """Persist usage data, if available."""
    if usage is None:
        return

    cost = calculate_cost(model, usage, duration_seconds, settings)
    record_usage(
        model_name=model["name"],
        model_display=model.get("display_name", model["name"]),
        model_type=model.get("type", "remote"),
        input_tokens=usage.get("input_tokens", 0),
        output_tokens=usage.get("output_tokens", 0),
        cached_tokens=usage.get("cached_tokens", 0),
        cost=cost,
        duration_seconds=duration_seconds,
    )
