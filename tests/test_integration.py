"""End-to-end integration tests using the real detector/semantic models when cached.

These tests run the actual CLI in a subprocess (or in-process `cli.main`) so the
shipped entry point, JSON contract, exit codes, guard, and bounded loop are
exercised together. Tests skip cleanly when optional model artifacts are absent.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from sloppedin import cli
from sloppedin.config import (
    get_model_path,
    get_tokenizer_path,
    semantic_model_installed,
)

REPO_ROOT = Path(__file__).parent.parent
FIXTURES = Path(__file__).parent / "fixtures"

MODEL_READY = get_model_path("fp16").is_file() and get_tokenizer_path().is_file()
SEMANTIC_READY = semantic_model_installed()

needs_model = pytest.mark.skipif(
    not MODEL_READY, reason="desklib fp16 ONNX cache not present"
)
needs_semantic = pytest.mark.skipif(
    not SEMANTIC_READY, reason="optional MiniLM semantic guard model not present"
)


def _clean_env(**overrides: str) -> dict[str, str]:
    env = dict(os.environ)
    env["NO_COLOR"] = "1"
    env.pop("SLOPPEDIN_DETECTOR_CACHE", None)
    env.pop("SLOPPEDIN_SEMANTIC_CACHE", None)
    env.update(overrides)
    return env


def _run(argv: list[str], *, env: dict[str, str] | None = None, input_text: str | None = None):
    return subprocess.run(
        [sys.executable, "-m", "sloppedin", *argv],
        cwd=REPO_ROOT,
        env=env if env is not None else _clean_env(),
        input=input_text,
        capture_output=True,
        text=True,
        timeout=240,
    )


@needs_model
def test_real_cli_scores_fixtures_and_formats():
    env = _clean_env()
    slop = _run(["check", str(FIXTURES / "ai_slop.txt"), "--json"], env=env)
    assert slop.returncode == 1, slop.stderr
    slop_data = json.loads(slop.stdout)
    human = _run(["check", str(FIXTURES / "human_note.txt"), "--json"], env=env)
    assert human.returncode in (0, 1), human.stderr
    human_data = json.loads(human.stdout)
    assert slop_data["overall_probability"] > human_data["overall_probability"]

    # Markdown file is extracted with line numbers and code fences removed.
    md = _run(["check", str(FIXTURES / "sample.md"), "--json", "--no-fail-on-ai"], env=env)
    assert md.returncode == 0, md.stderr
    md_data = json.loads(md.stdout)
    assert md_data["format"] == "markdown"
    assert md_data["kind"] == "file"
    assert md_data["paragraphs"]

    # Typst and LaTeX extract too.
    for suffix, expected in (("typ", "typst"), ("tex", "latex")):
        proc = _run(
            ["check", str(FIXTURES / f"sample.{suffix}"), "--json", "--no-fail-on-ai"],
            env=env,
        )
        assert proc.returncode == 0, proc.stderr
        assert json.loads(proc.stdout)["format"] == expected


@needs_model
def test_real_cli_stdin_smoke():
    text = (FIXTURES / "ai_slop.txt").read_text(encoding="utf-8")
    proc = _run(["check", "--json"], input_text=text)
    assert proc.returncode == 1, proc.stderr
    data = json.loads(proc.stdout)
    assert data["kind"] == "stdin"
    assert data["source"] == "stdin"
    assert data["verdict"] == "ai"
    assert data["backend"] == "desklib"
    assert data["variant"] == "fp16"
    assert data["overall_probability"] >= 0.5


def test_real_cli_missing_ardia_url_fallback_subprocess():
    # PATH without ardia forces the optional-dependency fallback path.
    env = _clean_env(PATH="/nonexistent-bin")
    proc = _run(
        ["check", "https://www.linkedin.com/posts/example", "--json"],
        env=env,
    )
    assert proc.returncode == 2
    assert proc.stdout == ""
    assert "Ardia is not available" in proc.stderr
    assert "Paste the text directly" in proc.stderr
    assert "stdin" in proc.stderr

    fetch = _run(["fetch", "https://www.linkedin.com/posts/example"], env=env)
    assert fetch.returncode == 2
    assert "Ardia is not available" in fetch.stderr


@needs_semantic
def test_real_cli_guard_semantic_paraphrase_pass_and_drift_fail(tmp_path):
    original = "The migration copies customer invoices to the archive bucket every night."
    paraphrase = "Every night, the migration copies customer invoices to the archive bucket."
    unrelated = "Bond yields rose sharply in Tokyo after the central bank changed its forecast."
    orig = tmp_path / "original.txt"
    para = tmp_path / "paraphrase.txt"
    drift = tmp_path / "drift.txt"
    orig.write_text(original, encoding="utf-8")
    para.write_text(paraphrase, encoding="utf-8")
    drift.write_text(unrelated, encoding="utf-8")

    good = _run(
        [
            "guard",
            "--original-file",
            str(orig),
            "--candidate-file",
            str(para),
            "--semantic",
            "required",
            "--json",
        ],
        env=_clean_env(),
    )
    assert good.returncode == 0, good.stderr
    good_data = json.loads(good.stdout)
    assert good_data["passed"] is True
    assert good_data["semantic"]["ran"] is True
    assert good_data["semantic"]["doc_similarity"] > 0.6

    bad = _run(
        [
            "guard",
            "--original-file",
            str(orig),
            "--candidate-file",
            str(drift),
            "--semantic",
            "required",
            "--json",
        ],
        env=_clean_env(),
    )
    assert bad.returncode == 1, bad.stderr
    bad_data = json.loads(bad.stdout)
    assert bad_data["passed"] is False
    assert "semantic_similarity" in {f["code"] for f in bad_data["critical"]}


@needs_model
def test_real_cli_guard_rejects_fact_corrupting_rewrite(tmp_path):
    original = (
        "We shipped 3 releases in 2025 for 42 customers, including the billing fix "
        "and the export job on March 5, 2026."
    )
    corrupt = (
        "We shipped several releases last year for our customers, including the "
        "billing fix and the export job."
    )
    orig = tmp_path / "orig.txt"
    cand = tmp_path / "cand.txt"
    orig.write_text(original, encoding="utf-8")
    cand.write_text(corrupt, encoding="utf-8")

    proc = _run(
        [
            "guard",
            "--original-file",
            str(orig),
            "--candidate-file",
            str(cand),
            "--semantic",
            "off",
            "--json",
        ],
        env=_clean_env(),
    )
    assert proc.returncode == 1, proc.stderr
    data = json.loads(proc.stdout)
    assert data["passed"] is False
    critical = {f["code"] for f in data["critical"]}
    assert {"number", "date"} <= critical
    assert any("42" in f["evidence"] for f in data["critical"] if f["code"] == "number")
    assert any("2025" in f["evidence"] for f in data["critical"] if f["code"] == "number")


@needs_model
def test_real_cli_humanize_rolls_back_guard_failing_rewriter(tmp_path):
    original = (
        "Thrilled to announce that we have launched our groundbreaking platform for "
        "3 teams on March 5, 2026! In today's fast-paced world, it is crucial to "
        "leverage robust, seamless solutions that empower teams to unlock their full "
        "potential. This milestone is a testament to our commitment to innovation, "
        "and we are excited to shape the future of the landscape together."
    )
    bad_rewrite = (
        "We launched a platform for several teams. It uses robust solutions that "
        "help teams reach their potential. This shows our commitment to innovation "
        "and the future looks bright."
    )
    script = tmp_path / "bad_rewriter.py"
    script.write_text(
        "import json, sys\n"
        "payload = json.load(sys.stdin)\n"
        f"print(json.dumps({{'text': {bad_rewrite!r}}}))\n",
        encoding="utf-8",
    )

    proc = _run(
        [
            "humanize",
            original,
            "--text",
            "--rewriter-cmd",
            f"{sys.executable} {script}",
            "--max-passes",
            "2",
            "--semantic",
            "off",
            "--json",
        ],
        env=_clean_env(),
    )
    assert proc.returncode == 1, proc.stderr + proc.stdout
    data = json.loads(proc.stdout)
    assert data["initial_probability"] >= 0.5
    assert data["final_text"] == original
    assert data["final_probability"] == data["initial_probability"]
    assert data["passed"] is False
    assert data["acceptances"] == 0
    assert data["rejections"] == 2
    assert len(data["passes"]) == 2
    for item in data["passes"]:
        assert item["accepted"] is False
        assert item["reason"] == "guard_failed"
        assert {"number", "date"} <= {f["code"] for f in item["guard"]["critical"]}


@needs_model
def test_real_cli_humanize_accepts_improving_guarded_pass_then_stops(tmp_path):
    original = (
        "In today's fast-paced world, our team shipped 3 updates on March 5, 2026. "
        "Additionally, we fixed the login bug, improved the export job, and added "
        "2 tests to verify the changes. This milestone is a testament to our "
        "commitment to innovation."
    )
    candidate = (
        "Our team shipped 3 updates on March 5, 2026. We fixed the login bug, "
        "improved the export job, and added 2 tests to verify the changes. This "
        "milestone is part of our commitment to innovation."
    )
    script = tmp_path / "improving_rewriter.py"
    script.write_text(
        "import json, sys\n"
        "payload = json.load(sys.stdin)\n"
        f"print(json.dumps({{'text': {candidate!r}}}))\n",
        encoding="utf-8",
    )
    source = tmp_path / "moderate.txt"
    source.write_text(original, encoding="utf-8")

    proc = _run(
        [
            "humanize",
            str(source),
            "--rewriter-cmd",
            f"{sys.executable} {script}",
            "--max-passes",
            "2",
            "--semantic",
            "auto",
            "--json",
        ],
        env=_clean_env(),
    )
    # Improvement accepted, but the bounded loop ends still at/above threshold.
    assert proc.returncode == 1, proc.stderr + proc.stdout
    data = json.loads(proc.stdout)
    assert data["initial_probability"] > data["final_probability"] >= data["threshold"]
    assert data["final_text"] == candidate
    assert data["acceptances"] == 1
    assert data["rejections"] == 1
    assert data["passed"] is False
    first, second = data["passes"]
    assert first["accepted"] is True and first["reason"] == "accepted"
    assert first["guard"]["passed"] is True
    assert first["guard"]["semantic"]["ran"] is True
    assert first["guard"]["semantic"]["doc_similarity"] > 0.6
    assert second["accepted"] is False and second["reason"] == "identical"


@needs_model
def test_real_cli_humanize_already_human_no_rewriter(capsys):
    human = (FIXTURES / "human_note.txt").read_text(encoding="utf-8")
    code = cli.main(
        ["humanize", human, "--text", "--semantic", "off", "--json"]
    )
    captured = capsys.readouterr()
    data = json.loads(captured.out)
    assert data["passes"] == []
    assert data["final_text"] == human
    assert code == (1 if data["final_probability"] >= data["threshold"] else 0)


@needs_model
def test_real_cli_setup_check_succeeds_with_cached_detector():
    proc = _run(["setup", "--check"], env=_clean_env())
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "tokenizer.json: present" in proc.stdout
    assert "fp16: present" in proc.stdout
