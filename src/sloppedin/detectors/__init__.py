"""Pluggable detector backends.

Built-in backend: ``desklib`` (ONNX Runtime, local, FP16 default).
Future backends (for example ``tropa-mini``, ``modernbert`` or
``tmr-ai-text-detector``) can be added with ``register_backend`` or exposed as
a setuptools entry point in the ``sloppedin.detectors`` group.
"""

from __future__ import annotations

import importlib.metadata
from typing import Callable, Protocol, runtime_checkable

from sloppedin.config import DEFAULT_BACKEND, DEFAULT_THRESHOLD
from sloppedin.detectors.base import (
    ChunkScore,
    DocumentReport,
    ModelNotAvailableError,
)
from sloppedin.formats import FormatSpec

__all__ = [
    "BackendError",
    "BackendFactory",
    "ChunkScore",
    "DetectorBackend",
    "DocumentReport",
    "DEFAULT_BACKEND",
    "ModelNotAvailableError",
    "get_backend",
    "list_backends",
    "register_backend",
    "reset_registry_for_tests",
]


class BackendError(RuntimeError):
    """Unknown backend or backend construction failure."""


@runtime_checkable
class DetectorBackend(Protocol):
    """Interface every detector backend implements."""

    name: str
    variant: str

    def analyze(
        self,
        text: str,
        *,
        threshold: float = DEFAULT_THRESHOLD,
        fmt: FormatSpec | None = None,
        include_paragraphs: bool = True,
        min_paragraph_words: int = 8,
    ) -> DocumentReport:
        ...


BackendFactory = Callable[[str, int | None], DetectorBackend]

_REGISTRY: dict[str, BackendFactory] = {}
_ENTRYPOINTS_LOADED = False


def register_backend(name: str, factory: BackendFactory) -> None:
    """Register a backend factory under a lowercase name."""
    key = name.strip().lower()
    if not key:
        raise ValueError("Backend name must not be empty")
    _REGISTRY[key] = factory


def _load_entry_points() -> None:
    global _ENTRYPOINTS_LOADED
    if _ENTRYPOINTS_LOADED:
        return
    _ENTRYPOINTS_LOADED = True
    try:
        eps = importlib.metadata.entry_points(group="sloppedin.detectors")
    except Exception:
        return
    for ep in eps:
        try:
            obj = ep.load()
            if callable(obj):
                _REGISTRY.setdefault(ep.name.strip().lower(), obj)
        except Exception:
            # A broken optional plugin must not break built-in detection.
            continue


def list_backends() -> list[str]:
    """Return registered backend names, including discovered entry points."""
    _load_entry_points()
    return sorted(_REGISTRY)


def get_backend(
    name: str = DEFAULT_BACKEND,
    *,
    variant: str = "fp16",
    threads: int | None = None,
) -> DetectorBackend:
    """Instantiate a registered backend or raise BackendError."""
    _load_entry_points()
    key = name.strip().lower()
    factory = _REGISTRY.get(key)
    if factory is None:
        available = ", ".join(list_backends()) or "(none)"
        raise BackendError(f"Unknown detector backend {name!r}. Available: {available}")
    try:
        backend = factory(variant, threads)
    except BackendError:
        raise
    except ModelNotAvailableError:
        raise
    except Exception as exc:
        raise BackendError(f"Could not initialize backend {name!r}: {exc}") from exc
    if not isinstance(backend, DetectorBackend):
        raise BackendError(f"Backend {name!r} does not implement the DetectorBackend protocol")
    return backend


def reset_registry_for_tests() -> None:
    """Reset registry/entry-point loading state (test helper)."""
    global _ENTRYPOINTS_LOADED
    _REGISTRY.clear()
    _ENTRYPOINTS_LOADED = False
    from sloppedin.detectors import desklib

    desklib.register()


# Register the built-in backend lazily on import.
from sloppedin.detectors import desklib  # noqa: E402

desklib.register()
