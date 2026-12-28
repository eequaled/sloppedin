"""Tests for the optional Ardia URL fetcher adapter."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from sloppedin.fetchers import (
    FetchedDocument,
    FetcherError,
    FetcherUnavailable,
    UnsupportedUrlError,
    fetch_url,
    validate_url,
)
from sloppedin.fetchers import ardia as ardia_module
from sloppedin.fetchers.ardia import (
    ArdiaFetcher,
    _build_script,
    parse_ardia_output,
)


def _wrapped(payload: dict, nonce: str = "abc123") -> str:
    return (
        "some diagnostic line\n"
        f"<<<UNTRUSTED_PAGE_CONTENT nonce={nonce}>>>\n"
        + json.dumps(payload)
        + f"\n<<<END_UNTRUSTED_PAGE_CONTENT nonce={nonce}>>>\n"
    )


def test_parse_ardia_output_strips_nonce_wrapper():
    payload = {"url": "https://www.linkedin.com/posts/x", "title": "Post", "text": "Hello"}
    parsed = parse_ardia_output(_wrapped(payload))
    assert parsed == payload


def test_parse_ardia_output_accepts_raw_fenced_and_rejects_bad():
    payload = {"url": "https://example.com", "title": "T", "text": "Body"}
    assert parse_ardia_output(json.dumps(payload)) == payload
    fenced = "```json\n" + json.dumps(payload) + "\n```"
    assert parse_ardia_output(fenced) == payload
    with pytest.raises(FetcherError):
        parse_ardia_output("")
    with pytest.raises(FetcherError):
        parse_ardia_output("not json at all")
    with pytest.raises(FetcherError):
        parse_ardia_output("[1, 2, 3]")


def test_build_script_has_post_selectors_and_safe_url_embedding():
    url = 'https://www.linkedin.com/posts/x?q="a"'
    script = _build_script(url, max_chars=12000)
    assert 'main [data-testid="expandable-text-box"]' in script
    assert ".feed-shared-update-v2__description" in script
    assert ".update-components-text" in script
    assert "article" in script
    assert "withTab(" in script
    # URL is JSON-encoded, not interpolated raw.
    assert json.dumps(url) in script
    assert "save(" not in script.lower()
    assert "localStorage" not in script


def test_validate_url():
    assert validate_url(" https://example.com/a ") == "https://example.com/a"
    assert validate_url("http://example.com") == "http://example.com"
    with pytest.raises(UnsupportedUrlError):
        validate_url("ftp://example.com/file")
    with pytest.raises(UnsupportedUrlError):
        validate_url("file:///etc/passwd")
    with pytest.raises(UnsupportedUrlError):
        validate_url("https://")


def test_missing_ardia_returns_helpful_fallback(monkeypatch):
    monkeypatch.setattr(ardia_module.shutil, "which", lambda _name: None)
    fetcher = ArdiaFetcher()
    assert not fetcher.available()
    message = fetcher.fallback_message("https://example.com/post")
    assert "Ardia is not available" in message
    assert "Paste the text directly" in message
    assert "stdin" in message
    assert "Install" in message
    with pytest.raises(FetcherUnavailable) as excinfo:
        fetcher.fetch("https://example.com/post")
    assert "Paste the text directly" in str(excinfo.value)


def test_fetch_url_uses_ardia_and_handles_missing(monkeypatch):
    monkeypatch.setattr(ardia_module.shutil, "which", lambda _name: "/usr/bin/ardia")
    payload = {"url": "https://example.com/final", "title": "Example", "text": "Post body"}
    calls = {}

    def fake_run(cmd, **kwargs):
        calls["cmd"] = cmd
        calls["input"] = kwargs.get("input")
        calls["timeout"] = kwargs.get("timeout")
        return SimpleNamespace(returncode=0, stdout=_wrapped(payload), stderr="")

    monkeypatch.setattr(ardia_module.subprocess, "run", fake_run)
    doc = fetch_url("https://example.com/post", max_chars=20000, timeout=12.0)
    assert isinstance(doc, FetchedDocument)
    assert doc.url == "https://example.com/post"
    assert doc.resolved_url == "https://example.com/final"
    assert doc.title == "Example"
    assert doc.text == "Post body"
    assert doc.via == "ardia"
    assert calls["cmd"][:4] == ["ardia", "browse", "script", "--close"]
    assert calls["cmd"][4] == "-e"
    assert calls["timeout"] == 12.0
    assert doc.to_dict()["via"] == "ardia"

    monkeypatch.setattr(ardia_module.shutil, "which", lambda _name: None)
    with pytest.raises(FetcherUnavailable):
        fetch_url("https://example.com/post")


def test_fetch_url_unknown_fetcher_and_bad_url(monkeypatch):
    with pytest.raises(UnsupportedUrlError):
        fetch_url("javascript:alert(1)")
    with pytest.raises(FetcherError, match="Unknown fetcher"):
        fetch_url("https://example.com", fetcher="selenium")


def test_ardia_error_exit_and_empty_text(monkeypatch):
    monkeypatch.setattr(ardia_module.shutil, "which", lambda _name: "/usr/bin/ardia")
    fetcher = ArdiaFetcher()

    monkeypatch.setattr(
        ardia_module.subprocess,
        "run",
        lambda *a, **k: SimpleNamespace(returncode=2, stdout="", stderr="cannot connect"),
    )
    with pytest.raises(FetcherError) as excinfo:
        fetcher.fetch("https://example.com")
    assert "not running or unreachable" in str(excinfo.value)

    monkeypatch.setattr(
        ardia_module.subprocess,
        "run",
        lambda *a, **k: SimpleNamespace(returncode=1, stdout="", stderr="boom"),
    )
    with pytest.raises(FetcherError, match="exit 1"):
        fetcher.fetch("https://example.com")

    empty_payload = {"url": "https://example.com", "title": "", "text": "  "}
    monkeypatch.setattr(
        ardia_module.subprocess,
        "run",
        lambda *a, **k: SimpleNamespace(
            returncode=0, stdout=_wrapped(empty_payload), stderr=""
        ),
    )
    with pytest.raises(FetcherError, match="no post/page text"):
        fetcher.fetch("https://example.com")


def test_ardia_timeout_and_missing_binary_at_run_time(monkeypatch):
    fetcher = ArdiaFetcher()

    def raise_timeout(*a, **k):
        raise ardia_module.subprocess.TimeoutExpired(cmd="ardia", timeout=5)

    monkeypatch.setattr(ardia_module.subprocess, "run", raise_timeout)
    monkeypatch.setattr(fetcher, "available", lambda: True)
    with pytest.raises(FetcherError, match="timed out"):
        fetcher.fetch("https://example.com", timeout=5)

    def raise_fnf(*a, **k):
        raise FileNotFoundError("ardia")

    monkeypatch.setattr(ardia_module.subprocess, "run", raise_fnf)
    with pytest.raises(FetcherUnavailable):
        fetcher.fetch("https://example.com")
