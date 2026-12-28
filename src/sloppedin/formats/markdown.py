"""Markdown prose extractor (preserves original line numbers)."""

from __future__ import annotations

import re

_FENCED_CODE_RE = re.compile(r"```.*?```", re.DOTALL)
_INLINE_CODE_RE = re.compile(r"`([^`]+)`")
_IMAGE_RE = re.compile(r"!\[([^\]]*)\]\([^)]+\)")
_LINK_RE = re.compile(r"\[([^\]]+)\]\([^)]+\)")
_HEADING_RE = re.compile(r"^[ \t]{0,3}#{1,6}[ \t]+", re.MULTILINE)
_BLOCKQUOTE_RE = re.compile(r"^[ \t]*>[ \t]?", re.MULTILINE)
_LIST_MARKER_RE = re.compile(r"^[ \t]*(?:[-*+]|\d+\.)[ \t]+", re.MULTILINE)
_ASTERISK_EMPHASIS_RE = re.compile(r"(\*\*|\*)(.*?)\1")
_UNDERSCORE_EMPHASIS_RE = re.compile(r"(?<!\w)(__|_)(.*?)\1")
_DUNDER_IDENTIFIERS = frozenset(
    name for name in dir(object) if name.startswith("__") and name.endswith("__")
) | {
    "__name__",
    "__main__",
    "__file__",
    "__doc__",
    "__package__",
    "__loader__",
    "__spec__",
    "__builtins__",
}


def _preserve_newlines(match: re.Match[str]) -> str:
    return "\n" * match.group(0).count("\n")


def _strip_emphasis(match: re.Match[str]) -> str:
    delimiter = match.group(1)
    if delimiter == "__":
        content = match.group(2)
        if match.group(0) in _DUNDER_IDENTIFIERS or "_" in content:
            return match.group(0)
        return match.group(2)
    if delimiter == "_":
        start, end = match.span()
        text = match.string
        before = text[start - 1] if start else ""
        after = text[end] if end < len(text) else ""
        if before.isalnum() or after.isalnum():
            return match.group(0)
    return match.group(2)


def extract(text: str) -> str:
    """Strip Markdown syntax and fenced code blocks while preserving line numbers."""
    cleaned = _FENCED_CODE_RE.sub(_preserve_newlines, text)
    cleaned = _IMAGE_RE.sub(r"\1", cleaned)
    cleaned = _LINK_RE.sub(r"\1", cleaned)
    cleaned = _INLINE_CODE_RE.sub(r"\1", cleaned)
    cleaned = _HEADING_RE.sub("", cleaned)
    cleaned = _BLOCKQUOTE_RE.sub("", cleaned)
    cleaned = _LIST_MARKER_RE.sub("", cleaned)
    cleaned = _ASTERISK_EMPHASIS_RE.sub(r"\2", cleaned)
    cleaned = _UNDERSCORE_EMPHASIS_RE.sub(_strip_emphasis, cleaned)
    return cleaned
