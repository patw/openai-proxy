"""Upstream Accept-Encoding contract — the proxy never negotiates zstd.

Regression test for the 2026-11-26 fix. Some backends sit behind a CDN that
answers a zstd-negotiated response with raw zstd frames and no
``Content-Encoding`` header. Clients that advertise zstd (httpx builds do)
then hand those bytes to ``json.loads`` and die with ``UnicodeDecodeError``,
which turn handlers surfaced as an empty answer. The proxy therefore always
asks upstream for ``gzip, deflate``, whatever the client negotiated.
"""
import json

import pytest

import proxy
from models_config import save_model

ZSTD_ACCEPT = "gzip, deflate, br, zstd"

MODEL = {"name": "m", "base_url": "https://upstream.test/v1", "api_key": "k",
         "api_key_header": "", "api_format": "chat_completions"}


def _save(name):
    save_model({
        "name": name, "display_name": name, "provider": "test", "type": "remote",
        "tags": [], "base_url": f"https://{name}.test/v1", "api_key": "k",
        "api_model_name": name, "api_format": "chat_completions",
        "input_price_per_million": 1.0, "output_price_per_million": 2.0,
        "cached_price_per_million": 0.0, "enabled": True, "fallback": None,
    })


def _accept_encoding(headers):
    """The accept-encoding value the upstream will actually see."""
    found = [v for k, v in headers.items() if k.lower() == "accept-encoding"]
    assert len(found) == 1, f"expected exactly one accept-encoding, got {found}"
    return found[0]


# ---------------------------------------------------------------------------
# Unit — _build_forward_headers
# ---------------------------------------------------------------------------

def test_client_zstd_advert_is_replaced():
    fwd = proxy._build_forward_headers({"Accept-Encoding": ZSTD_ACCEPT}, MODEL, "POST")
    assert _accept_encoding(fwd) == "gzip, deflate"


def test_unrelated_headers_are_preserved():
    """Control: narrowing accept-encoding must not drop anything else.

    Passes with and without the fix by design — it guards the *shape* of the
    header filter rather than the encoding rule itself.
    """
    fwd = proxy._build_forward_headers(
        {"Accept-Encoding": ZSTD_ACCEPT, "X-Client": "kept",
         "OpenAI-Beta": "assistants=v2", "Authorization": "Bearer client-token"},
        MODEL, "POST")
    assert fwd.get("X-Client") == "kept"
    assert fwd.get("OpenAI-Beta") == "assistants=v2"
    # the client's own credential is still replaced by the model's key
    assert "client-token" not in json.dumps(fwd)
    assert fwd.get("authorization") == "Bearer k"


def test_encoding_is_set_when_client_sends_none():
    fwd = proxy._build_forward_headers({}, MODEL, "POST")
    assert _accept_encoding(fwd) == "gzip, deflate"


@pytest.mark.parametrize("sent", ["ACCEPT-ENCODING", "Accept-Encoding",
                                  "accept-encoding", "aCcEpT-EnCoDiNg"])
def test_encoding_is_matched_case_insensitively(sent):
    fwd = proxy._build_forward_headers({sent: ZSTD_ACCEPT}, MODEL, "POST")
    assert _accept_encoding(fwd) == "gzip, deflate"


# ---------------------------------------------------------------------------
# End to end — both forward paths
# ---------------------------------------------------------------------------

class FakeResponse:
    def __init__(self, status, data, headers=None):
        self.status_code = status
        self.content = json.dumps(data).encode()
        self.headers = headers or {"content-type": "application/json"}

    def json(self):
        return json.loads(self.content)

    @property
    def text(self):
        return self.content.decode()


class FakeStreamResponse(FakeResponse):
    def __init__(self, status, lines):
        super().__init__(status, {}, {"content-type": "text/event-stream"})
        self.lines = lines

    def iter_lines(self):
        return iter(self.lines)

    def read(self):
        return b""


class _Ctx:
    def __init__(self, resp):
        self.resp = resp

    def __enter__(self):
        return self.resp

    def __exit__(self, *args):
        return False


class FakeClient:
    """Records the headers the proxy sends upstream."""

    def __init__(self, reply):
        self.reply = reply
        self.sent = []

    def request(self, method, url, headers, content, timeout):
        self.sent.append(headers)
        return self.reply

    def stream(self, method, url, headers, content, timeout):
        self.sent.append(headers)
        return _Ctx(self.reply)

    def close(self):
        pass


REPLY = {"id": "chatcmpl-1", "object": "chat.completion", "model": "enc-model",
         "choices": [{"index": 0, "finish_reason": "stop",
                      "message": {"role": "assistant", "content": "ok"}}],
         "usage": {"prompt_tokens": 3, "completion_tokens": 1}}


def test_never_forwards_zstd_nonstream(client, monkeypatch):
    _save("enc-model")
    fake = FakeClient(FakeResponse(200, REPLY))
    monkeypatch.setattr(proxy, "get_http_client", lambda: fake)

    resp = client.post(
        "/v1/chat/completions",
        json={"model": "enc-model", "messages": [{"role": "user", "content": "hi"}]},
        headers={"Accept-Encoding": ZSTD_ACCEPT})

    assert resp.status_code == 200
    assert resp.get_json()["choices"][0]["message"]["content"] == "ok"
    assert _accept_encoding(fake.sent[0]) == "gzip, deflate"


def test_never_forwards_zstd_streaming(client, monkeypatch):
    _save("enc-model")
    lines = ['data: {"choices":[{"delta":{"content":"ok"}}]}', "data: [DONE]", ""]
    fake = FakeClient(FakeStreamResponse(200, lines))
    monkeypatch.setattr(proxy, "get_http_client", lambda: fake)

    resp = client.post(
        "/v1/chat/completions",
        json={"model": "enc-model", "stream": True,
              "messages": [{"role": "user", "content": "hi"}]},
        headers={"Accept-Encoding": ZSTD_ACCEPT})

    assert resp.status_code == 200
    assert "ok" in resp.get_data(as_text=True)
    assert _accept_encoding(fake.sent[0]) == "gzip, deflate"
