"""Unit tests for the bounded humanizing loop and rewriter protocol."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from sloppedin.detectors.base import DocumentReport
from sloppedin.loop import (
    REWRITE_PROTOCOL,
    CommandRewriter,
    LoopConfig,
    RewriterError,
    parse_rewriter_output,
    run_bounded_loop,
)

ORIG = "The release adds 3 retry options to the client."
C1 = "The release adds 3 retry options for the client."
C2 = "The release adds 3 retry options for clients."
BAD_DROP_NUMBER = "The release adds retry options for the client."


class FakeDetector:
    name = "fake"
    variant = "fake"

    def __init__(self, scores: dict[str, float], default: float = 0.1) -> None:
        self.scores = scores
        self.default = default
        self.analyzed: list[str] = []

    def analyze(
        self,
        text: str,
        *,
        threshold: float = 0.5,
        fmt=None,
        include_paragraphs: bool = True,
        min_paragraph_words: int = 8,
    ) -> DocumentReport:
        self.analyzed.append(text)
        prob = self.scores.get(text, self.default)
        return DocumentReport(
            overall_probability=prob,
            is_ai=prob >= threshold,
            threshold=threshold,
            total_words=len(text.split()),
            total_tokens=len(text.split()),
            window_count=1,
            chunks=[],
        )


def _cfg(**overrides) -> LoopConfig:
    defaults = dict(
        max_passes=2,
        threshold=0.5,
        target_threshold=None,
        semantic_mode="off",
    )
    defaults.update(overrides)
    return LoopConfig(**defaults)


def test_accepts_improving_candidate_and_stops_below_target():
    detector = FakeDetector({ORIG: 0.9, C1: 0.3})
    payloads = []

    def rewriter(payload):
        payloads.append(payload)
        return C1

    result = run_bounded_loop(ORIG, ORIG, detector, rewriter, config=_cfg())
    assert result.passed
    assert result.final_text == C1
    assert result.final_probability == pytest.approx(0.3)
    assert result.acceptances == 1
    assert result.rejections == 0
    assert len(result.passes) == 1
    assert result.passes[0]["accepted"] is True
    assert result.passes[0]["reason"] == "accepted"
    assert len(payloads) == 1
    payload = payloads[0]
    assert payload["protocol"] == REWRITE_PROTOCOL
    assert payload["pass"] == 1 and payload["max_passes"] == 2
    assert payload["text"] == ORIG and payload["original_text"] == ORIG
    assert payload["detector"]["overall_probability"] == pytest.approx(0.9)
    assert payload["guard_feedback"] == []

    data = result.to_dict()
    assert data["original"] == ORIG
    assert data["final_text"] == C1
    assert data["passed"] is True
    assert data["verdict"] == "human"
    assert data["acceptances"] == 1 and data["rejections"] == 0
    assert data["passes"][0]["accepted"] is True


def test_already_below_target_skips_rewriter():
    detector = FakeDetector({ORIG: 0.2})

    def rewriter(payload):
        raise AssertionError("rewriter must not be called when already below target")

    result = run_bounded_loop(ORIG, ORIG, detector, rewriter, config=_cfg())
    assert result.passed
    assert result.final_text == ORIG
    assert result.passes == []
    assert result.acceptances == 0


def test_guard_failure_rolls_back_and_feeds_feedback_to_next_pass():
    detector = FakeDetector({ORIG: 0.9, C1: 0.2, BAD_DROP_NUMBER: 0.01})
    payloads = []
    answers = [BAD_DROP_NUMBER, C1]

    def rewriter(payload):
        payloads.append(payload)
        return answers[len(payloads) - 1]

    result = run_bounded_loop(ORIG, ORIG, detector, rewriter, config=_cfg())
    assert result.final_text == C1
    assert result.acceptances == 1
    assert result.rejections == 1
    assert len(result.passes) == 2
    first = result.passes[0]
    assert first["accepted"] is False
    assert first["reason"] == "guard_failed"
    assert any(f["code"] == "number" for f in first["guard"]["critical"])
    # Rejected candidate is never scored by the detector.
    assert BAD_DROP_NUMBER not in detector.analyzed
    # Guard feedback is delivered to the next pass.
    codes = {f["code"] for f in payloads[1]["guard_feedback"]}
    assert "number" in codes
    assert result.passes[1]["accepted"] is True


def test_non_improving_candidate_is_rolled_back():
    detector = FakeDetector({ORIG: 0.9, C1: 0.95})
    result = run_bounded_loop(ORIG, ORIG, detector, lambda _p: C1, config=_cfg(max_passes=1))
    assert result.final_text == ORIG
    assert result.final_probability == pytest.approx(0.9)
    assert result.passed is False
    assert result.acceptances == 0
    assert result.rejections == 1
    assert result.passes[0]["reason"] == "no_improvement"
    assert result.final_report.overall_probability == pytest.approx(0.9)


def test_allow_no_improve_accepts_equal_score():
    detector = FakeDetector({ORIG: 0.9, C1: 0.9})
    result = run_bounded_loop(
        ORIG,
        ORIG,
        detector,
        lambda _p: C1,
        config=_cfg(max_passes=1, allow_no_improve=True),
    )
    assert result.final_text == C1
    assert result.acceptances == 1
    assert result.passed is False  # still at/above the 0.5 threshold


def test_min_improvement_is_enforced():
    detector = FakeDetector({ORIG: 0.9, C1: 0.89995})
    result = run_bounded_loop(
        ORIG,
        ORIG,
        detector,
        lambda _p: C1,
        config=_cfg(max_passes=1, min_improvement=0.001),
    )
    assert result.final_text == ORIG
    assert result.passes[0]["reason"] == "no_improvement"


def test_max_passes_bounds_iterations():
    detector = FakeDetector({ORIG: 0.9, C1: 0.7, C2: 0.6})
    answers = [C1, C2]
    payloads = []

    def rewriter(payload):
        payloads.append(payload)
        return answers[len(payloads) - 1]

    result = run_bounded_loop(ORIG, ORIG, detector, rewriter, config=_cfg(max_passes=2))
    assert len(payloads) == 2
    assert [p["pass"] for p in payloads] == [1, 2]
    assert len(result.passes) == 2
    assert result.acceptances == 2
    assert result.final_text == C2
    assert result.final_probability == pytest.approx(0.6)
    assert result.passed is False
    assert result.target_threshold == 0.5
    # Second pass received the first accepted candidate as current text.
    assert payloads[1]["text"] == C1
    assert payloads[1]["original_text"] == ORIG


def test_identical_candidate_is_rejected_with_feedback():
    detector = FakeDetector({ORIG: 0.9, C1: 0.2})
    payloads = []
    answers = [ORIG, C1]

    def rewriter(payload):
        payloads.append(payload)
        return answers[len(payloads) - 1]

    result = run_bounded_loop(ORIG, ORIG, detector, rewriter, config=_cfg())
    assert result.rejections == 1
    assert result.acceptances == 1
    assert result.passes[0]["reason"] == "identical"
    assert payloads[1]["guard_feedback"][0]["code"] == "identical"
    assert result.final_text == C1


def test_empty_candidate_is_rejected_without_scoring():
    detector = FakeDetector({ORIG: 0.9, C1: 0.2})
    answers = ["   ", C1]
    calls = []

    def rewriter(payload):
        calls.append(payload)
        return answers[len(calls) - 1]

    result = run_bounded_loop(ORIG, ORIG, detector, rewriter, config=_cfg())
    assert result.passes[0]["reason"] == "empty_candidate"
    assert result.acceptances == 1
    assert detector.analyzed.count(ORIG) == 1
    assert "" not in detector.analyzed


def test_rewriter_error_is_rejected_and_fed_back():
    detector = FakeDetector({ORIG: 0.9, C1: 0.2})
    payloads = []

    def rewriter(payload):
        payloads.append(payload)
        if len(payloads) == 1:
            raise RewriterError("boom")
        return C1

    result = run_bounded_loop(ORIG, ORIG, detector, rewriter, config=_cfg())
    assert result.passes[0]["reason"] == "rewriter_error"
    assert "boom" in result.passes[0]["detail"]
    assert payloads[1]["guard_feedback"][0]["code"] == "rewriter_error"
    assert result.acceptances == 1
    assert result.final_text == C1


def test_target_threshold_can_be_below_detector_threshold():
    detector = FakeDetector({ORIG: 0.4, C1: 0.2})
    result = run_bounded_loop(
        ORIG,
        ORIG,
        detector,
        lambda _p: C1,
        config=_cfg(threshold=0.5, target_threshold=0.3, max_passes=3),
    )
    assert result.passes, "should run because 0.4 is not below target 0.3"
    assert result.final_text == C1
    assert result.passed is True


def test_max_passes_must_be_positive():
    with pytest.raises(ValueError):
        run_bounded_loop(
            ORIG,
            ORIG,
            FakeDetector({ORIG: 0.9}),
            lambda _p: C1,
            config=_cfg(max_passes=0),
        )


def test_parse_rewriter_output_formats():
    assert parse_rewriter_output('{"text": "hello"}') == "hello"
    assert parse_rewriter_output('```json\n{"text": "hello"}\n```') == "hello"
    assert parse_rewriter_output('"hello"') == "hello"
    assert parse_rewriter_output("plain text output") == "plain text output"
    with pytest.raises(RewriterError):
        parse_rewriter_output("")
    with pytest.raises(RewriterError):
        parse_rewriter_output("   ")
    with pytest.raises(RewriterError):
        parse_rewriter_output('{"not_text": 1}')
    with pytest.raises(RewriterError):
        parse_rewriter_output('{"text": ""}')
    with pytest.raises(RewriterError):
        parse_rewriter_output("[1, 2, 3]")
    with pytest.raises(RewriterError):
        parse_rewriter_output('"   "')


def _write_script(tmp_path: Path, body: str) -> Path:
    script = tmp_path / "rewriter.py"
    script.write_text(body, encoding="utf-8")
    return script


def test_command_rewriter_roundtrip(tmp_path):
    script = _write_script(
        tmp_path,
        (
            "import json, sys\n"
            "payload = json.load(sys.stdin)\n"
            "assert payload['protocol'] == 'sloppedin-rewrite/v1'\n"
            "assert payload['pass'] == 1\n"
            "print(json.dumps({'text': payload['text'].replace(' to ', ' for ')}))\n"
        ),
    )
    detector = FakeDetector({ORIG: 0.9, C1: 0.2})
    rewriter = CommandRewriter(f"{sys.executable} {script}", timeout=30)
    result = run_bounded_loop(ORIG, ORIG, detector, rewriter, config=_cfg())
    assert result.final_text == C1
    assert result.passed


def test_command_rewriter_error_paths(tmp_path):
    failing = _write_script(
        tmp_path,
        "import sys\nsys.stderr.write('bad input')\nsys.exit(3)\n",
    )
    rewriter = CommandRewriter(f"{sys.executable} {failing}", timeout=30)
    with pytest.raises(RewriterError) as excinfo:
        rewriter({"protocol": REWRITE_PROTOCOL})
    assert "exit" in str(excinfo.value).lower() or "code 3" in str(excinfo.value)

    bad_output = _write_script(tmp_path, "print('{\"nope\": 1}')\n")
    rewriter = CommandRewriter(f"{sys.executable} {bad_output}", timeout=30)
    with pytest.raises(RewriterError):
        rewriter({})

    with pytest.raises(RewriterError):
        CommandRewriter("definitely-not-a-real-command-xyz")(
            {"protocol": REWRITE_PROTOCOL}
        )
    with pytest.raises(RewriterError):
        CommandRewriter("   ")
