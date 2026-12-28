"""Unit and optional integration tests for the semantic guard."""

from __future__ import annotations

import numpy as np
import pytest

from sloppedin.config import semantic_model_installed
from sloppedin.fidelity import guard_text
from sloppedin.semantic import (
    SemanticUnavailableError,
    compute_semantic_metrics,
    load_semantic_embedder,
    split_sentences,
)


class StubEmbedder:
    """Maps topical keyword counts onto orthogonal axes and normalizes."""

    def __init__(self) -> None:
        self.axes = [
            {"cat", "kitten", "feline", "pet"},
            {"stock", "bond", "market", "yield", "tokyo"},
            {"invoice", "billing", "payment"},
        ]

    def embed(self, texts: list[str]) -> np.ndarray:
        rows = []
        for text in texts:
            low = text.lower()
            tokens = set(low.replace(".", " ").replace(",", " ").split())
            vec = np.array(
                [float(len(tokens & axis)) for axis in self.axes], dtype=np.float32
            )
            if not np.any(vec):
                # Stable fallback axis derived from the text length.
                vec = np.array([0.0, 0.0, 0.0, 1.0 + (len(text) % 7)], dtype=np.float32)
            norm = float(np.linalg.norm(vec))
            rows.append(vec / norm if norm else vec)
        return np.vstack(rows)


def test_split_sentences():
    text = "First sentence here! Second one? Third line\nFourth sentence."
    sentences = split_sentences(text)
    assert sentences[0].startswith("First sentence")
    assert any("Second one" in s for s in sentences)
    assert len([s for s in sentences if len(s) >= 3]) >= 3


def test_compute_metrics_similar_and_unrelated():
    embedder = StubEmbedder()
    original = "The cat sat on the mat. The kitten slept."
    paraphrase = "The feline rested. The cat sat."
    unrelated = "Bond yields rose in Tokyo."
    same = compute_semantic_metrics(embedder, original, original)
    assert same["doc_similarity"] == pytest.approx(1.0, abs=1e-4)
    assert same["sentence_coverage"] == pytest.approx(1.0, abs=1e-4)

    para = compute_semantic_metrics(embedder, original, paraphrase)
    assert para["doc_similarity"] > 0.5
    assert para["sentence_coverage"] > 0.3

    other = compute_semantic_metrics(embedder, original, unrelated)
    assert other["doc_similarity"] <= 0.05
    assert other["sentence_coverage"] <= 0.05
    assert other["min_sentence_coverage"] <= 0.05


def test_semantic_guard_rejects_unrelated_sentence_with_stub():
    embedder = StubEmbedder()
    original = "The cat sat on the mat. The invoice was paid."
    unrelated = "The cat sat on the mat. Bond yields rose in Tokyo."
    # The coverage check must catch the unrelated second sentence.
    report = guard_text(
        original,
        unrelated,
        embedder=embedder,
        semantic_mode="required",
    )
    assert report.semantic and report.semantic["ran"]
    critical_codes = {f.code for f in report.critical}
    assert "semantic_coverage" in critical_codes
    assert report.semantic["min_sentence_coverage"] <= 0.05
    assert not report.passed


def test_semantic_guard_accepts_paraphrase_with_stub():
    embedder = StubEmbedder()
    original = "The cat sat on the mat. The kitten slept."
    candidate = "The cat sat on the mat. The kitten slept soundly."
    report = guard_text(
        original,
        candidate,
        embedder=embedder,
        semantic_mode="required",
    )
    assert report.passed
    assert report.semantic and report.semantic["ran"]


def test_missing_semantic_model_auto_warns_and_required_raises(monkeypatch, tmp_path):
    monkeypatch.setenv("SLOPPEDIN_SEMANTIC_CACHE", str(tmp_path))
    original = "The patch fixes the crash."
    candidate = "The crash is fixed by the patch."
    report = guard_text(original, candidate, semantic_mode="auto")
    assert report.passed
    assert report.semantic and report.semantic["ran"] is False
    assert report.semantic["status"] == "unavailable"
    assert "semantic_unavailable" in {f.code for f in report.findings}
    assert all(f.severity == "warning" for f in report.findings)

    with pytest.raises(SemanticUnavailableError):
        guard_text(original, candidate, semantic_mode="required")
    with pytest.raises(SemanticUnavailableError):
        load_semantic_embedder(required=True)


@pytest.mark.skipif(
    not semantic_model_installed(),
    reason="optional MiniLM semantic guard model is not installed",
)
def test_real_minilm_semantic_guard():
    original = (
        "The migration copies customer invoices to the archive bucket every night."
    )
    paraphrase = (
        "Every night, the migration copies customer invoices to the archive bucket."
    )
    report = guard_text(original, paraphrase, semantic_mode="required")
    assert report.semantic and report.semantic["ran"]
    assert report.semantic["doc_similarity"] > 0.6
    assert report.passed

    unrelated = (
        "Bond yields rose sharply in Tokyo after the central bank changed its forecast."
    )
    report = guard_text(original, unrelated, semantic_mode="required")
    assert not report.passed
    assert "semantic_similarity" in {f.code for f in report.critical}
    assert report.semantic["doc_similarity"] < 0.6
