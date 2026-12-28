"""URL text fetchers with a pluggable interface."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable
from urllib.parse import urlsplit


class FetcherError(RuntimeError):
    """A fetch could not be completed."""


class FetcherUnavailable(FetcherError):
    """No usable fetcher is installed/available."""


class UnsupportedUrlError(FetcherError):
    """The URL scheme or shape is not supported."""


@dataclass(frozen=True)
class FetchedDocument:
    url: str
    resolved_url: str
    title: str
    text: str
    via: str

    def to_dict(self) -> dict:
        return {
            "url": self.url,
            "resolved_url": self.resolved_url,
            "title": self.title,
            "text": self.text,
            "via": self.via,
        }


@runtime_checkable
class Fetcher(Protocol):
    name: str

    def available(self) -> bool: ...

    def fetch(self, url: str, *, max_chars: int = 50000, timeout: float = 90.0) -> FetchedDocument: ...


def validate_url(url: str) -> str:
    """Validate an http(s) URL and return it stripped."""
    cleaned = url.strip()
    parts = urlsplit(cleaned)
    if parts.scheme.lower() not in {"http", "https"} or not parts.netloc:
        raise UnsupportedUrlError(f"Unsupported URL (expected http:// or https://): {url!r}")
    return cleaned


def fetch_url(
    url: str,
    *,
    fetcher: str = "auto",
    max_chars: int = 50000,
    timeout: float = 90.0,
) -> FetchedDocument:
    """Fetch page text using the requested fetcher (default: Ardia adapter)."""
    cleaned = validate_url(url)
    from sloppedin.fetchers.ardia import ArdiaFetcher

    if fetcher not in {"auto", "ardia"}:
        raise FetcherError(f"Unknown fetcher {fetcher!r}. Available: ardia")
    adapter = ArdiaFetcher()
    if not adapter.available():
        raise FetcherUnavailable(adapter.fallback_message(cleaned))
    return adapter.fetch(cleaned, max_chars=max_chars, timeout=timeout)
