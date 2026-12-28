"""Resolve CLI inputs: literal text, stdin, files, and URLs."""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

from sloppedin.fetchers import FetcherError, fetch_url
from sloppedin.formats import FormatSpec, detect_format, get_format

SUPPORTED_FILE_HINTS = {
    ".md",
    ".markdown",
    ".mdx",
    ".typ",
    ".tex",
    ".latex",
    ".txt",
}


class InputError(RuntimeError):
    """Invalid input specification or unreadable input."""


@dataclass(frozen=True)
class ResolvedInput:
    text: str
    source: str
    kind: str  # "text" | "stdin" | "file" | "url"
    fmt: FormatSpec | None
    fmt_name: str
    path: Path | None = None
    fetcher: str | None = None
    title: str | None = None


def _resolve_format(
    *,
    kind: str,
    path: Path | None,
    format_override: str | None,
    raw: bool,
) -> FormatSpec | None:
    if raw:
        return None
    if format_override:
        if format_override == "plain":
            return None
        spec = get_format(format_override)
        if spec is None:
            known = "markdown, typst, latex, plain"
            raise InputError(f"Unknown format {format_override!r}. Choose from: {known}")
        return spec
    if kind == "file" and path is not None:
        return detect_format(path)
    return None


def _read_file(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8-sig", errors="replace")
    except FileNotFoundError as exc:
        raise InputError(f"File not found: {path}") from exc
    except IsADirectoryError as exc:
        raise InputError(f"Expected a file but got a directory: {path}") from exc
    except OSError as exc:
        raise InputError(f"Could not read {path}: {exc}") from exc


def _read_stdin() -> str:
    try:
        return sys.stdin.read()
    except OSError as exc:
        raise InputError(f"Could not read stdin: {exc}") from exc


def _looks_like_missing_file(arg: str) -> bool:
    if any(ch.isspace() for ch in arg):
        return False
    if arg.startswith(("http://", "https://", "-")):
        return False
    suffix = Path(arg).suffix.lower()
    return suffix in SUPPORTED_FILE_HINTS


def _make_input(
    *,
    text: str,
    source: str,
    kind: str,
    path: Path | None,
    format_override: str | None,
    raw: bool,
    fetcher: str | None = None,
    title: str | None = None,
) -> ResolvedInput:
    if not text or not text.strip():
        raise InputError(f"Input is empty: {source}")
    fmt = _resolve_format(
        kind=kind, path=path, format_override=format_override, raw=raw
    )
    return ResolvedInput(
        text=text,
        source=source,
        kind=kind,
        fmt=fmt,
        fmt_name=fmt.name if fmt else "plain",
        path=path,
        fetcher=fetcher,
        title=title,
    )


def resolve_inputs(
    arguments: list[str],
    *,
    text_mode: bool = False,
    files: list[str] | None = None,
    format_override: str | None = None,
    raw: bool = False,
    max_chars: int = 50000,
    fetch_timeout: float = 90.0,
) -> list[ResolvedInput]:
    """Turn CLI arguments into one or more ResolvedInput objects."""
    files = files or []
    resolved: list[ResolvedInput] = []

    for raw_file in files:
        path = Path(raw_file).expanduser()
        if not path.exists():
            raise InputError(f"File not found: {path}")
        if not path.is_file():
            raise InputError(f"Not a file: {path}")
        resolved.append(
            _make_input(
                text=_read_file(path),
                source=str(path),
                kind="file",
                path=path,
                format_override=format_override,
                raw=raw,
            )
        )

    for arg in arguments:
        if text_mode:
            resolved.append(
                _make_input(
                    text=arg,
                    source="text",
                    kind="text",
                    path=None,
                    format_override=format_override,
                    raw=raw,
                )
            )
            continue

        if arg == "-":
            resolved.append(
                _make_input(
                    text=_read_stdin(),
                    source="stdin",
                    kind="stdin",
                    path=None,
                    format_override=format_override,
                    raw=raw,
                )
            )
            continue

        if arg.lower().startswith(("http://", "https://")):
            try:
                doc = fetch_url(arg, max_chars=max_chars, timeout=fetch_timeout)
            except FetcherError as exc:
                raise InputError(str(exc)) from exc
            resolved.append(
                _make_input(
                    text=doc.text,
                    source=doc.url,
                    kind="url",
                    path=None,
                    format_override=format_override,
                    raw=raw,
                    fetcher=doc.via,
                    title=doc.title,
                )
            )
            continue

        path = Path(arg).expanduser()
        if path.exists():
            if not path.is_file():
                raise InputError(f"Not a file: {path}")
            resolved.append(
                _make_input(
                    text=_read_file(path),
                    source=str(path),
                    kind="file",
                    path=path,
                    format_override=format_override,
                    raw=raw,
                )
            )
            continue

        if _looks_like_missing_file(arg):
            raise InputError(
                f"File not found: {arg} (quote literal text or pass --text to force text)"
            )

        resolved.append(
            _make_input(
                text=arg,
                source="text",
                kind="text",
                path=None,
                format_override=format_override,
                raw=raw,
            )
        )

    if not resolved:
        if sys.stdin.isatty():
            raise InputError(
                "No input provided. Pass text, a file, a URL, or pipe text on stdin."
            )
        resolved.append(
            _make_input(
                text=_read_stdin(),
                source="stdin",
                kind="stdin",
                path=None,
                format_override=format_override,
                raw=raw,
            )
        )

    if len(resolved) > 1 and any(item.kind == "stdin" for item in resolved):
        raise InputError("stdin ('-') cannot be combined with other inputs")

    return resolved
