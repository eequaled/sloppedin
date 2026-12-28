"""Regression tests for literal text in Rich reports."""

from types import SimpleNamespace
import io

from rich.console import Console

from sloppedin.chunker import TextChunk
from sloppedin.cli import _render_loop_summary
from sloppedin.detectors.base import ChunkScore, DocumentReport
from sloppedin.report import render_report


def _console() -> Console:
    return Console(file=io.StringIO(), width=120)


def _report(preview: str) -> DocumentReport:
    chunk = TextChunk(
        index=1,
        text=preview,
        token_count=1,
        word_count=1,
        start_line=1,
        end_line=1,
    )
    return DocumentReport(
        overall_probability=0.9,
        is_ai=True,
        threshold=0.5,
        total_words=1,
        total_tokens=1,
        window_count=1,
        chunks=[ChunkScore(chunk=chunk, probability=0.9, is_ai=True)],
    )


def test_report_rendering_treats_source_and_preview_as_literal_text():
    console = _console()
    render_report(console, "bad [/]", _report("preview [/]"), 1, fmt_name="plain")

    output = console.file.getvalue()
    assert "bad [/]" in output
    assert "preview [/]" in output


def test_loop_summary_treats_reason_and_detail_as_literal_text():
    result = SimpleNamespace(
        initial_probability=0.9,
        final_probability=0.8,
        threshold=0.5,
        passed=False,
        acceptances=0,
        rejections=1,
        passes=[
            {
                "pass": 1,
                "accepted": False,
                "probability_before": 0.9,
                "probability_after": None,
                "reason": "bad [/]",
                "detail": "detail [/]",
            }
        ],
    )
    console = _console()
    _render_loop_summary(console, result, "source")

    output = console.file.getvalue()
    assert "bad [/]" in output
    assert "detail [/]" in output
