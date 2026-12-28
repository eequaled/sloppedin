"""Backend-neutral detector result types."""

from __future__ import annotations

from dataclasses import dataclass

from sloppedin.chunker import TextChunk


class ModelNotAvailableError(FileNotFoundError):
    """Detector model files are not present in the cache."""


@dataclass(frozen=True)
class ChunkScore:
    """Probability for one paragraph/sub-chunk."""

    chunk: TextChunk
    probability: float
    is_ai: bool


@dataclass(frozen=True)
class DocumentReport:
    """Document-level score plus optional paragraph scores."""

    overall_probability: float
    is_ai: bool
    threshold: float
    total_words: int
    total_tokens: int
    window_count: int
    chunks: list[ChunkScore]
