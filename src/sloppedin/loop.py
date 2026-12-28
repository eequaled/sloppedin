"""Bounded, fidelity-guarded humanizing loop."""

from __future__ import annotations

import json
import re
import shlex
import subprocess
from dataclasses import dataclass, field
from typing import Any, Callable

from sloppedin.detectors.base import DocumentReport
from sloppedin.fidelity import GuardConfig, GuardReport, guard_text

REWRITE_PROTOCOL = "sloppedin-rewrite/v1"

_DEFAULT_INSTRUCTIONS = (
    "Apply the bundled sloppedin humanizing skill. Return the full rewritten text, "
    "not commentary. Preserve every number, date, URL, email, handle, direct quote, "
    "code/identifier, acronym, proper noun, technical term, negation, hedge/certainty, "
    "quantity limit, and conclusion. Add no facts. Prefer clear, plain prose over "
    "blind synonym swaps. If no safe edit improves the text, return it unchanged."
)


class RewriterError(RuntimeError):
    """Rewriter command failed or returned unusable output."""


@dataclass
class LoopConfig:
    max_passes: int = 2
    threshold: float = 0.5
    target_threshold: float | None = None
    min_improvement: float = 0.0001
    allow_no_improve: bool = False
    rewriter_timeout: float = 180.0
    guard_config: GuardConfig = field(default_factory=GuardConfig)
    semantic_mode: str = "auto"
    embedder: Any | None = None
    extra_instructions: str = ""

    def resolved_target(self) -> float:
        return self.threshold if self.target_threshold is None else self.target_threshold


@dataclass
class LoopResult:
    original: str
    initial_text: str
    final_text: str
    initial_probability: float
    final_probability: float
    threshold: float
    target_threshold: float
    passed: bool
    acceptances: int
    rejections: int
    passes: list[dict]
    final_report: DocumentReport

    def to_dict(self, *, include_text: bool = True) -> dict:
        payload = {
            "schema_version": 1,
            "command": "humanize",
            "protocol": REWRITE_PROTOCOL,
            "passed": self.passed,
            "threshold": self.threshold,
            "target_threshold": self.target_threshold,
            "initial_probability": round(self.initial_probability, 4),
            "final_probability": round(self.final_probability, 4),
            "verdict": "human" if self.final_probability < self.threshold else "ai",
            "acceptances": self.acceptances,
            "rejections": self.rejections,
            "passes": self.passes,
        }
        if include_text:
            payload["original"] = self.original
            payload["final_text"] = self.final_text
        return payload


RewriterFn = Callable[[dict], str]


class CommandRewriter:
    """Call an external rewriter command using JSON stdin/stdout."""

    def __init__(self, command: str, timeout: float = 180.0) -> None:
        self.command = command
        self.timeout = timeout
        try:
            self.argv = shlex.split(command)
        except ValueError as exc:
            raise RewriterError(f"Invalid --rewriter-cmd: {exc}") from exc
        if not self.argv:
            raise RewriterError("--rewriter-cmd must not be empty")

    def __call__(self, payload: dict) -> str:
        try:
            proc = subprocess.run(
                self.argv,
                input=json.dumps(payload),
                capture_output=True,
                text=True,
                timeout=self.timeout,
                check=False,
            )
        except FileNotFoundError as exc:
            raise RewriterError(f"Rewriter command not found: {self.argv[0]}") from exc
        except subprocess.TimeoutExpired as exc:
            raise RewriterError(
                f"Rewriter command timed out after {self.timeout:.0f}s"
            ) from exc
        except OSError as exc:
            raise RewriterError(f"Could not run rewriter command: {exc}") from exc

        if proc.returncode != 0:
            detail = (proc.stderr or proc.stdout or "").strip()
            raise RewriterError(
                f"Rewriter exited with code {proc.returncode}: {detail[:400]}"
            )
        return parse_rewriter_output(proc.stdout or "")


def parse_rewriter_output(stdout: str) -> str:
    """Parse JSON {"text": ...}, a bare JSON string, or plain text."""
    raw = stdout.strip()
    if not raw:
        raise RewriterError("Rewriter returned empty output")
    body = raw
    if body.startswith("```"):
        body = re.sub(r"^```[a-zA-Z0-9_-]*\s*", "", body)
        body = re.sub(r"\s*```$", "", body).strip()
    try:
        parsed = json.loads(body)
    except json.JSONDecodeError:
        # Convenience: accept plain-text rewriter output as-is.
        return raw
    if isinstance(parsed, str):
        if not parsed.strip():
            raise RewriterError("Rewriter returned an empty string")
        return parsed
    if isinstance(parsed, dict):
        text = parsed.get("text")
        if not isinstance(text, str) or not text.strip():
            raise RewriterError('Rewriter JSON must contain a non-empty string "text"')
        return text
    raise RewriterError("Rewriter JSON must be an object with a \"text\" field or a string")


def _detector_payload(report: DocumentReport) -> dict:
    return {
        "overall_probability": round(report.overall_probability, 4),
        "verdict": "ai" if report.is_ai else "human",
        "threshold": report.threshold,
        "total_words": report.total_words,
        "paragraphs": [
            {
                "index": cs.chunk.index,
                "lines": [cs.chunk.start_line, cs.chunk.end_line],
                "probability": round(cs.probability, 4),
                "preview": cs.chunk.text[:160],
            }
            for cs in report.chunks
        ],
    }


def _guard_summary(report: GuardReport) -> dict:
    return {
        "passed": report.passed,
        "critical": [f.to_dict() for f in report.critical],
        "warnings": [f.to_dict() for f in report.warnings],
        "semantic": report.semantic,
        "metrics": report.metrics,
    }


def run_bounded_loop(
    original: str,
    current_text: str,
    detector,
    rewriter: RewriterFn,
    *,
    config: LoopConfig | None = None,
) -> LoopResult:
    """Humanize text with guard + detector acceptance and bounded passes."""
    cfg = config or LoopConfig()
    if cfg.max_passes < 1:
        raise ValueError("max_passes must be at least 1")
    target = cfg.resolved_target()

    initial_report = detector.analyze(
        current_text,
        threshold=cfg.threshold,
        include_paragraphs=True,
    )
    current_probability = initial_report.overall_probability
    current_report = initial_report
    initial_probability = current_probability
    passes: list[dict] = []
    acceptances = 0
    rejections = 0
    guard_feedback: list[dict] = []

    if current_probability < target:
        return LoopResult(
            original=original,
            initial_text=current_text,
            final_text=current_text,
            initial_probability=initial_probability,
            final_probability=current_probability,
            threshold=cfg.threshold,
            target_threshold=target,
            passed=current_probability < cfg.threshold,
            acceptances=0,
            rejections=0,
            passes=[],
            final_report=initial_report,
        )

    for pass_no in range(1, cfg.max_passes + 1):
        instructions = _DEFAULT_INSTRUCTIONS
        if cfg.extra_instructions.strip():
            instructions = instructions + " " + cfg.extra_instructions.strip()
        payload = {
            "protocol": REWRITE_PROTOCOL,
            "pass": pass_no,
            "max_passes": cfg.max_passes,
            "text": current_text,
            "original_text": original,
            "detector": _detector_payload(current_report),
            "guard_feedback": guard_feedback,
            "instructions": instructions,
        }
        record: dict[str, Any] = {
            "pass": pass_no,
            "accepted": False,
            "probability_before": round(current_probability, 4),
            "probability_after": None,
            "reason": "",
            "detail": "",
        }

        try:
            candidate = rewriter(payload)
        except Exception as exc:
            rejections += 1
            record["reason"] = "rewriter_error"
            record["detail"] = str(exc)[:400]
            passes.append(record)
            guard_feedback = [
                {
                    "code": "rewriter_error",
                    "severity": "warning",
                    "message": f"Previous pass failed: {str(exc)[:300]}. Return JSON {{\"text\": ...}}.",
                }
            ]
            continue

        if not candidate or not candidate.strip():
            rejections += 1
            record["reason"] = "empty_candidate"
            record["detail"] = "Rewriter returned empty text."
            passes.append(record)
            guard_feedback = []
            continue

        if candidate.strip() == current_text.strip():
            rejections += 1
            record["reason"] = "identical"
            record["detail"] = "Candidate is identical to the current text."
            record["candidate_preview"] = candidate[:160]
            passes.append(record)
            guard_feedback = [
                {
                    "code": "identical",
                    "severity": "warning",
                    "message": "Previous pass returned the current text unchanged; make a safe, substantive edit.",
                }
            ]
            continue

        guard_report = guard_text(
            original,
            candidate,
            config=cfg.guard_config,
            semantic_mode=cfg.semantic_mode,
            embedder=cfg.embedder,
        )
        record["guard"] = _guard_summary(guard_report)
        record["candidate_preview"] = candidate[:160]

        if not guard_report.passed:
            rejections += 1
            critical = guard_report.critical
            record["reason"] = "guard_failed"
            record["detail"] = "; ".join(
                f"{f.code}: {f.message}" for f in critical[:5]
            )[:600]
            passes.append(record)
            guard_feedback = [f.to_dict() for f in critical[:10]]
            continue

        candidate_report = detector.analyze(
            candidate,
            threshold=cfg.threshold,
            include_paragraphs=True,
        )
        candidate_probability = candidate_report.overall_probability
        record["probability_after"] = round(candidate_probability, 4)

        improved = candidate_probability < current_probability - cfg.min_improvement
        if cfg.allow_no_improve:
            improved = candidate_probability <= current_probability
        if not improved:
            rejections += 1
            record["reason"] = "no_improvement"
            record["detail"] = (
                f"Candidate score {candidate_probability:.4f} did not improve on "
                f"{current_probability:.4f}; rolled back."
            )
            passes.append(record)
            guard_feedback = [
                {
                    "code": "no_improvement",
                    "severity": "warning",
                    "message": (
                        f"Previous rewrite scored {candidate_probability:.4f} vs "
                        f"{current_probability:.4f}; keep all facts and reduce AI-sounding "
                        "patterns more directly."
                    ),
                }
            ]
            continue

        # Accept candidate.
        acceptances += 1
        record["accepted"] = True
        record["reason"] = "accepted"
        record["detail"] = (
            f"Fidelity guard passed; score improved {current_probability:.4f} -> "
            f"{candidate_probability:.4f}."
        )
        passes.append(record)
        current_text = candidate
        current_report = candidate_report
        current_probability = candidate_probability
        guard_feedback = []
        if current_probability < target:
            break

    return LoopResult(
        original=original,
        initial_text=original,
        final_text=current_text,
        initial_probability=initial_probability,
        final_probability=current_probability,
        threshold=cfg.threshold,
        target_threshold=target,
        passed=current_probability < cfg.threshold,
        acceptances=acceptances,
        rejections=rejections,
        passes=passes,
        final_report=current_report,
    )
