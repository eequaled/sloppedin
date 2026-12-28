"""ONNX Runtime backend for desklib/ai-text-detector-v1.01.

Engine adapted from detective (MIT License, Copyright (c) 2026 detective
contributors). FP16 is the default variant; INT8 is available as a faster
coarse pass.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

from sloppedin.chunker import build_chunks, build_document_windows
from sloppedin.config import (
    DEFAULT_THRESHOLD,
    DEFAULT_VARIANT,
    MAX_SEQ_LENGTH,
    MODEL_FILENAMES,
    get_detector_cache_dir,
    get_model_path,
    get_tokenizer_path,
)
from sloppedin.detectors import register_backend
from sloppedin.detectors.base import ChunkScore, DocumentReport, ModelNotAvailableError
from sloppedin.formats import FormatSpec, extract_prose


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


class DesklibBackend:
    """Local CPU ONNX backend wrapping desklib/ai-text-detector-v1.01."""

    name = "desklib"

    def __init__(
        self,
        variant: str = DEFAULT_VARIANT,
        threads: int | None = None,
        cache_dir: Path | None = None,
    ) -> None:
        if variant not in MODEL_FILENAMES:
            known = ", ".join(MODEL_FILENAMES)
            raise ValueError(f"Unknown model variant {variant!r}. Choose from: {known}")
        self.variant = variant
        self.cache_dir = cache_dir or get_detector_cache_dir()
        self.model_path = get_model_path(variant, self.cache_dir)
        self.tokenizer_path = get_tokenizer_path(self.cache_dir)

        if not self.model_path.exists() or not self.tokenizer_path.exists():
            raise ModelNotAvailableError(self._missing_message())

        self.tokenizer = Tokenizer.from_file(str(self.tokenizer_path))
        # tokenizers < 1 is pinned because 1.x removed these methods.
        self.tokenizer.enable_truncation(max_length=MAX_SEQ_LENGTH)
        self.tokenizer.no_padding()

        ort.set_default_logger_severity(3)
        sess_opts = ort.SessionOptions()
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        if threads is not None and threads > 0:
            sess_opts.intra_op_num_threads = threads

        self.session = ort.InferenceSession(
            str(self.model_path),
            sess_options=sess_opts,
            providers=["CPUExecutionProvider"],
        )

    def _missing_message(self) -> str:
        base = self.cache_dir
        missing = []
        if not self.model_path.exists():
            missing.append(str(self.model_path))
        if not self.tokenizer_path.exists():
            missing.append(str(self.tokenizer_path))
        return (
            "Detector model artifacts are missing:\n  "
            + "\n  ".join(missing)
            + "\n\nFix one of these ways:\n"
            "  1. Export the model here (needs the optional export dependencies):\n"
            f"       sloppedin export-model --variants {self.variant}\n"
            "  2. Reuse an existing detective export:\n"
            "       export SLOPPEDIN_DETECTOR_CACHE=~/.cache/detective/desklib-v1.01\n"
            "  3. Point to a directory that has tokenizer.json and model_<variant>.onnx:\n"
            "       export SLOPPEDIN_DETECTOR_CACHE=/path/to/model-dir\n"
            f"\nLooked in: {base}"
        )

    def score_text(self, text: str) -> float:
        """Return AI probability in [0, 1] for one <=768-token sequence."""
        enc = self.tokenizer.encode(text)
        input_ids = np.array([enc.ids], dtype=np.int64)
        attention_mask = np.array([enc.attention_mask], dtype=np.int64)
        logits = self.session.run(
            ["logits"],
            {"input_ids": input_ids, "attention_mask": attention_mask},
        )[0]
        return float(_sigmoid(logits).squeeze())

    def analyze(
        self,
        text: str,
        *,
        threshold: float = DEFAULT_THRESHOLD,
        fmt: FormatSpec | None = None,
        include_paragraphs: bool = True,
        min_paragraph_words: int = 8,
    ) -> DocumentReport:
        """Score full-document windows and optionally each paragraph."""
        windows = build_document_windows(
            text,
            self.tokenizer,
            max_tokens=MAX_SEQ_LENGTH,
            fmt=fmt,
        )
        if not windows:
            return DocumentReport(
                overall_probability=0.0,
                is_ai=False,
                threshold=threshold,
                total_words=0,
                total_tokens=0,
                window_count=0,
                chunks=[],
            )

        # Token-length-weighted average across packed document windows.
        window_probs: list[float] = []
        window_weights: list[int] = []
        total_tokens = 0
        for win in windows:
            tok_len = len(self.tokenizer.encode(win, add_special_tokens=True).ids)
            total_tokens += tok_len
            window_probs.append(self.score_text(win))
            window_weights.append(max(tok_len, 1))

        overall_prob = float(np.average(window_probs, weights=window_weights))

        chunk_scores: list[ChunkScore] = []
        if include_paragraphs:
            chunks = build_chunks(
                text,
                self.tokenizer,
                max_tokens=MAX_SEQ_LENGTH,
                fmt=fmt,
                min_words=min_paragraph_words,
            )
            if len(chunks) == 1 and len(windows) == 1:
                chunk_scores.append(
                    ChunkScore(
                        chunk=chunks[0],
                        probability=overall_prob,
                        is_ai=overall_prob >= threshold,
                    )
                )
            else:
                for chunk in chunks:
                    prob = self.score_text(chunk.text)
                    chunk_scores.append(
                        ChunkScore(
                            chunk=chunk,
                            probability=prob,
                            is_ai=prob >= threshold,
                        )
                    )

        prose_words = len(extract_prose(text, fmt).split())
        return DocumentReport(
            overall_probability=overall_prob,
            is_ai=overall_prob >= threshold,
            threshold=threshold,
            total_words=prose_words,
            total_tokens=total_tokens,
            window_count=len(windows),
            chunks=chunk_scores,
        )


def _factory(variant: str = DEFAULT_VARIANT, threads: int | None = None) -> DesklibBackend:
    return DesklibBackend(variant=variant, threads=threads)


def register() -> None:
    register_backend("desklib", _factory)
