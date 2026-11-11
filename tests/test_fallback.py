"""Tests for the fast <-> smart tag fallback.

Two behaviours, both found on 2026-11-10 when a chat with one screenshot in its
history failed on `fast` with "Invalid image or video input":

1. A tag fallback is capability-blind. `fast` (DeepSeek) hiccuped with a
   retryable status, the proxy retried the same body on `smart` (Fireworks' GLM
   router), which rejects *any* image - a 1x1 PNG included - with
   `400 Invalid image or video input`. An image-bearing request must not be
   handed to a fallback that was never chosen for it.

2. The fallback's rejection used to be returned verbatim, hiding the primary's
   429/5xx. The client therefore saw a non-retryable 400 and gave up, instead of
   backing off and retrying the route it actually asked for.
"""

import json

import proxy
from models_config import save_model


class _FakeResp:
    def __init__(self, status, payload):
        self.status_code = status
        self.content = json.dumps(payload).encode("utf-8")
        self.headers = {"content-type": "application/json"}

    @property
    def text(self):
        return self.content.decode("utf-8")


def _fake_client(routes, calls):
    """routes: {host_substring: (status_code, json_payload)}; calls records hosts."""
    class _FakeClient:
        def __init__(self, *a, **k):
            pass

        def request(self, method, url, headers=None, content=None, timeout=None):
            for host, (status, payload) in routes.items():
                if host in url:
                    calls.append(host)
                    return _FakeResp(status, payload)
            raise AssertionError(f"no fake route for {url}")

        def close(self):
            pass

    return _FakeClient


def _save(name, tag, base_url, fallback=None):
    save_model({
        "name": name, "display_name": name, "provider": "test",
        "type": "remote", "tags": [tag] if tag else [],
        "base_url": base_url, "api_key": "k", "api_model_name": name,
        "input_price_per_million": 1.0, "output_price_per_million": 2.0,
        "cached_price_per_million": 0.0, "enabled": True,
        "fallback": fallback,
    })


def _image_request(model="fast-model"):
    return {"model": model, "messages": [{"role": "user", "content": [
        {"type": "text", "text": "what is this?"},
        {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,AAAA"}},
    ]}]}


def test_tags_alone_never_fall_back(client, monkeypatch):
    """`fast` + `smart` tags are routing labels, not a failover instruction.

    Removed 2026-11-10. A fallback pays full input price on a route that has
    never seen the history (~10x a 90%-cached turn), and the client's retry of
    the primary then pays full price again because the primary's prefix cache
    was invalidated by the detour. A transient 429/5xx has to surface instead.
    """
    _save("fast-model", "fast", "https://fast.test")
    _save("smart-model", "smart", "https://smart.test")
    calls = []
    monkeypatch.setattr(proxy.httpx, "Client", _fake_client({
        "fast.test": (503, {"error": {"message": "upstream overloaded"}}),
        "smart.test": (200, {"choices": [{"message": {"content": "should not be used"}}]}),
    }, calls))

    resp = client.post("/v1/chat/completions", json={
        "model": "fast-model", "messages": [{"role": "user", "content": "hi"}]})

    assert calls == ["fast.test"], f"a tag pair still failed over: {calls}"
    assert resp.status_code == 503, "the caller's own retry needs the real status"
    assert "upstream overloaded" in resp.get_data(as_text=True)


def test_explicit_fallback_receives_an_image_request(client, monkeypatch):
    """No capability guessing: an opted-in fallback gets the request as-is.

    The guard against image-bearing requests existed only because the tag
    pairing picked a fallback nobody chose. With the pairing gone, a `fallback`
    field is a deliberate decision (e.g. a vision-capable route), so the body is
    forwarded untouched.
    """
    _save("fast-model", "fast", "https://fast.test", fallback="smart-model")
    _save("smart-model", "smart", "https://smart.test")
    calls = []
    monkeypatch.setattr(proxy.httpx, "Client", _fake_client({
        "fast.test": (503, {"error": {"message": "upstream overloaded"}}),
        "smart.test": (200, {"choices": [{"message": {"content": "fallback saw the image"}}]}),
    }, calls))

    resp = client.post("/v1/chat/completions", json=_image_request())

    assert calls == ["fast.test", "smart.test"], "an explicit fallback must be tried"
    assert resp.status_code == 200


def test_text_request_still_falls_back(client, monkeypatch):
    _save("fast-model", "fast", "https://fast.test", fallback="smart-model")
    _save("smart-model", "smart", "https://smart.test")
    calls = []
    monkeypatch.setattr(proxy.httpx, "Client", _fake_client({
        "fast.test": (503, {"error": {"message": "upstream overloaded"}}),
        "smart.test": (200, {"choices": [{"message": {"content": "fallback-ok"}}]}),
    }, calls))

    resp = client.post("/v1/chat/completions", json={
        "model": "fast-model", "messages": [{"role": "user", "content": "hi"}]})

    assert calls == ["fast.test", "smart.test"]
    assert resp.status_code == 200
    assert "fallback-ok" in resp.get_data(as_text=True)


def test_fallback_rejection_reports_the_primary_failure(client, monkeypatch):
    """A 4xx from the fallback is the fallback's verdict, not the request's.

    Before this, the client got `400 Invalid image or video input` and no
    retryable status, so the turn died instead of backing off on `fast`.
    """
    _save("fast-model", "fast", "https://fast.test", fallback="smart-model")
    _save("smart-model", "smart", "https://smart.test")
    calls = []
    monkeypatch.setattr(proxy.httpx, "Client", _fake_client({
        "fast.test": (429, {"error": {"message": "rate limited"}}),
        "smart.test": (400, {"error": {"message": "Invalid image or video input"}}),
    }, calls))

    resp = client.post("/v1/chat/completions", json={
        "model": "fast-model", "messages": [{"role": "user", "content": "hi"}]})

    body = json.loads(resp.get_data(as_text=True))
    message = body["error"]["message"]
    assert resp.status_code == 429, "the primary's retryable status must survive"
    assert body["error"]["type"] == "proxy_error"
    assert body["error"]["fallback_status"] == 400
    assert "fast-model" in message and "rate limited" in message
    assert "Invalid image or video input" in message, "the fallback's complaint is still reported"
