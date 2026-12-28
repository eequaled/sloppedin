"""Tests for the detector backend registry and the desklib ONNX backend."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from sloppedin.config import (
    DEFAULT_VARIANT,
    get_detector_cache_dir,
    get_model_path,
    get_tokenizer_path,
)
from sloppedin.detectors import (
    BackendError,
    DetectorBackend,
    ModelNotAvailableError,
    get_backend,
    list_backends,
    register_backend,
    reset_registry_for_tests,
)
from sloppedin.detectors.base import DocumentReport
from sloppedin.detectors.desklib import DesklibBackend

FIXTURES = Path(__file__).parent / "fixtures"


class FakeBackend:
    name = "fake"
    variant = "fake"

    def analyze(
        self,
        text: str,
        *,
        threshold: float = 0.5,
        fmt=None,
        include_paragraphs: bool = True,
        min_paragraph_words: int = 8,
    ) -> DocumentReport:
        prob = 0.9 if "slop" in text else 0.1
        return DocumentReport(
            overall_probability=prob,
            is_ai=prob >= threshold,
            threshold=threshold,
            total_words=len(text.split()),
            total_tokens=len(text.split()),
            window_count=1,
            chunks=[],
        )


@pytest.fixture(autouse=True)
def _clean_registry():
    reset_registry_for_tests()
    yield
    reset_registry_for_tests()


def test_default_variant_is_fp16():
    assert DEFAULT_VARIANT == "fp16"
    assert get_model_path("fp16").name == "model_fp16.onnx"
    assert get_model_path("int8").name == "model_int8.onnx"


def test_register_and_get_fake_backend():
    calls = {}

    def factory(variant: str, threads: int | None):
        calls["variant"] = variant
        calls["threads"] = threads
        return FakeBackend()

    register_backend("Fake", factory)
    assert "fake" in list_backends()
    backend = get_backend("fake", variant="fp16", threads=2)
    assert isinstance(backend, DetectorBackend)
    assert calls == {"variant": "fp16", "threads": 2}
    report = backend.analyze("some slop text", threshold=0.5)
    assert report.is_ai and report.overall_probability == 0.9


def test_unknown_backend_lists_available():
    with pytest.raises(BackendError) as excinfo:
        get_backend("nope")
    message = str(excinfo.value)
    assert "Unknown detector backend" in message
    assert "desklib" in message


def test_backend_factory_exception_is_wrapped():
    def broken(variant, threads):
        raise RuntimeError("cannot start")

    register_backend("broken", broken)
    with pytest.raises(BackendError, match="cannot start"):
        get_backend("broken")


def test_entry_point_plugins_are_loaded(monkeypatch):
    class FakeEP:
        name = "epfake"

        def load(self):
            return lambda variant, threads: FakeBackend()

    class BrokenEP:
        name = "brokenep"

        def load(self):
            raise RuntimeError("bad plugin")

    def fake_entry_points(group=None):
        assert group == "sloppedin.detectors"
        return [FakeEP(), BrokenEP()]

    monkeypatch.setattr(
        "sloppedin.detectors.importlib.metadata.entry_points", fake_entry_points
    )
    assert "epfake" in list_backends()
    # A broken optional plugin does not break built-in detection.
    assert "desklib" in list_backends()
    assert isinstance(get_backend("epfake"), DetectorBackend)


def test_missing_model_artifacts_raise_helpful_error(monkeypatch, tmp_path):
    monkeypatch.setenv("SLOPPEDIN_DETECTOR_CACHE", str(tmp_path))
    with pytest.raises(ModelNotAvailableError) as excinfo:
        get_backend("desklib", variant="fp16")
    message = str(excinfo.value)
    assert "export-model" in message
    assert "SLOPPEDIN_DETECTOR_CACHE" in message
    assert str(tmp_path) in message


def test_invalid_variant_rejected():
    with pytest.raises(BackendError, match="Unknown model variant"):
        get_backend("desklib", variant="int4")


def test_desklib_backend_rejects_unknown_variant_without_files(tmp_path):
    with pytest.raises(ValueError, match="Unknown model variant"):
        DesklibBackend(variant="nope", cache_dir=tmp_path)


MODEL_READY = (
    get_model_path("fp16").is_file() and get_tokenizer_path().is_file()
)


@pytest.fixture(scope="module")
def desklib_backend():
    if not MODEL_READY:
        pytest.skip("desklib fp16 ONNX cache not present")
    return get_backend("desklib", variant="fp16")


@pytest.mark.skipif(not MODEL_READY, reason="desklib fp16 ONNX cache not present")
def test_real_detector_scores_slop_vs_human(desklib_backend):
    slop_text = (FIXTURES / "ai_slop.txt").read_text(encoding="utf-8")
    human_text = (FIXTURES / "human_note.txt").read_text(encoding="utf-8")

    slop = desklib_backend.analyze(slop_text, threshold=0.5)
    human = desklib_backend.analyze(human_text, threshold=0.5)

    assert slop.overall_probability > human.overall_probability
    assert slop.overall_probability >= 0.5
    assert slop.is_ai
    assert 0.0 <= human.overall_probability <= 1.0
    assert slop.total_words > 20
    assert slop.chunks and slop.chunks[0].chunk.start_line == 1


@pytest.mark.skipif(not MODEL_READY, reason="desklib fp16 ONNX cache not present")
def test_real_detector_format_aware_line_numbers(desklib_backend):
    md_text = (FIXTURES / "sample.md").read_text(encoding="utf-8")
    from sloppedin.formats import get_format

    report = desklib_backend.analyze(
        md_text,
        threshold=0.5,
        fmt=get_format("markdown"),
        include_paragraphs=True,
        min_paragraph_words=5,
    )
    assert report.window_count >= 1
    assert report.total_words > 0
    assert any(cs.chunk.start_line == 3 for cs in report.chunks)
    # Code fence contents are stripped by the markdown extractor.
    assert all("sloppedin check" not in cs.chunk.text for cs in report.chunks)


@pytest.mark.skipif(not MODEL_READY, reason="desklib fp16 ONNX cache not present")
def test_real_detector_no_paragraphs(desklib_backend):
    text = (FIXTURES / "human_note.txt").read_text(encoding="utf-8")
    report = desklib_backend.analyze(text, include_paragraphs=False)
    assert report.chunks == []
    assert report.total_words > 0


INT8_READY = get_model_path("int8").is_file() and get_tokenizer_path().is_file()


@pytest.mark.skipif(not INT8_READY, reason="desklib int8 ONNX cache not present")
def test_real_detector_int8_variant_scores_slop():
    backend = get_backend("desklib", variant="int8")
    assert backend.variant == "int8"
    text = (FIXTURES / "ai_slop.txt").read_text(encoding="utf-8")
    report = backend.analyze(text, threshold=0.5)
    assert report.overall_probability >= 0.5
    assert report.is_ai
