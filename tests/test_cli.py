"""Unit and integration tests for the sloppedin CLI."""

from __future__ import annotations

import importlib.util
import io
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from sloppedin import cli
from sloppedin.chunker import TextChunk
from sloppedin.config import get_model_path, get_tokenizer_path
from sloppedin.detectors import ModelNotAvailableError
from sloppedin.detectors.base import ChunkScore, DocumentReport
from sloppedin.fetchers import ardia as ardia_module

REPO_ROOT = Path(__file__).parent.parent
FIXTURES = Path(__file__).parent / "fixtures"


class MappingBackend:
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
        chunks = []
        if include_paragraphs:
            chunk = TextChunk(
                index=1,
                text=text,
                token_count=len(text.split()),
                word_count=len(text.split()),
                start_line=1,
                end_line=1,
            )
            chunks = [
                ChunkScore(
                    chunk=chunk,
                    probability=prob,
                    is_ai=prob >= threshold,
                )
            ]
        return DocumentReport(
            overall_probability=prob,
            is_ai=prob >= threshold,
            threshold=threshold,
            total_words=len(text.split()),
            total_tokens=len(text.split()),
            window_count=1,
            chunks=chunks,
        )


@pytest.fixture
def backend(monkeypatch):
    b = MappingBackend({})
    monkeypatch.setattr(cli, "get_backend", lambda *a, **k: b)
    return b


def _run_json(capsys, argv):
    code = cli.main(argv)
    out = capsys.readouterr()
    return code, json.loads(out.out), out.err


def _write_rewriter(tmp_path: Path, answers: dict[int, str], name: str = "rewriter.py") -> Path:
    script = tmp_path / name
    script.write_text(
        (
            "import json, sys\n"
            "payload = json.load(sys.stdin)\n"
            f"answers = {json.dumps(answers)}\n"
            "text = answers.get(str(payload['pass']), payload['text'])\n"
            "print(json.dumps({'text': text}))\n"
        ),
        encoding="utf-8",
    )
    return script


def _rewriter_cmd(script: Path) -> str:
    return f"{sys.executable} {script}"


# ---------------------------------------------------------------------------
# check


def test_check_literal_json_and_exit_codes(backend, capsys):
    backend.scores["This draft is pure slop."] = 0.9
    code, data, err = _run_json(capsys, ["This draft is pure slop.", "--json"])
    assert code == 1
    assert data["schema_version"] == 1
    assert data["command"] == "check"
    assert data["source"] == "text"
    assert data["kind"] == "text"
    assert data["format"] == "plain"
    assert data["backend"] == "fake"
    assert data["variant"] == "fake"
    assert data["overall_probability"] == 0.9
    assert data["verdict"] == "ai"
    assert data["threshold"] == 0.5
    assert data["fetcher"] is None
    assert data["paragraphs"][0]["probability"] == 0.9
    assert data["paragraphs"][0]["lines"] == [1, 1]

    code, data, _ = _run_json(
        capsys, ["This draft is pure slop.", "--json", "--no-fail-on-ai"]
    )
    assert code == 0
    assert data["verdict"] == "ai"

    code, data, _ = _run_json(capsys, ["Ordinary human note here.", "--json"])
    assert code == 0
    assert data["verdict"] == "human"
    assert data["overall_probability"] == 0.1


def test_check_threshold_and_no_paragraphs(backend, capsys):
    text = "Some borderline text here."
    backend.scores[text] = 0.55
    code, data, _ = _run_json(capsys, [text, "--json", "--threshold", "0.6"])
    assert code == 0
    assert data["verdict"] == "human"
    assert data["threshold"] == 0.6

    code, data, _ = _run_json(capsys, [text, "--json", "--no-paragraphs", "--threshold", "0.5"])
    assert code == 1
    assert data["paragraphs"] == []


def test_check_file_format_auto_and_overrides(backend, capsys):
    path = FIXTURES / "sample.md"
    code, data, _ = _run_json(capsys, [str(path), "--json", "--no-fail-on-ai"])
    assert code == 0
    assert data["kind"] == "file"
    assert data["source"] == str(path)
    assert data["format"] == "markdown"

    code, data, _ = _run_json(
        capsys, [str(path), "--format", "plain", "--json", "--no-fail-on-ai"]
    )
    assert data["format"] == "plain"

    code, data, _ = _run_json(
        capsys, ["--text", "report.md", "--json", "--no-fail-on-ai"]
    )
    assert code == 0
    assert data["kind"] == "text"
    assert data["format"] == "plain"

    typ = FIXTURES / "sample.typ"
    code, data, _ = _run_json(capsys, [str(typ), "--json", "--no-fail-on-ai"])
    assert data["format"] == "typst"

    tex = FIXTURES / "sample.tex"
    code, data, _ = _run_json(capsys, [str(tex), "--json", "--no-fail-on-ai"])
    assert data["format"] == "latex"


def test_check_text_mode_requires_literal_text(backend, capsys):
    # --text forces text even when the argument is an existing file path.
    code, data, _ = _run_json(
        capsys, ["--text", str(FIXTURES / "human_note.txt"), "--json", "--no-fail-on-ai"]
    )
    assert code == 0
    assert data["kind"] == "text"
    assert data["format"] == "plain"


def test_check_missing_files(backend, capsys):
    code = cli.main(["check", "--file", "/no/such/file.txt"])
    captured = capsys.readouterr()
    assert code == 2
    assert "File not found" in captured.err

    code = cli.main(["check", "/no/such/draft.md"])
    captured = capsys.readouterr()
    assert code == 2
    assert "File not found" in captured.err


def test_check_stdin(backend, capsys, monkeypatch):
    backend.scores["Piped slop text here."] = 0.8
    monkeypatch.setattr(sys, "stdin", io.StringIO("Piped slop text here."))
    code, data, _ = _run_json(capsys, ["--json"])
    assert code == 1
    assert data["source"] == "stdin"
    assert data["kind"] == "stdin"
    assert data["overall_probability"] == 0.8

    monkeypatch.setattr(sys, "stdin", io.StringIO("Piped slop text here."))
    code, data, _ = _run_json(capsys, ["check", "-", "--json"])
    assert code == 1
    assert data["kind"] == "stdin"


def test_check_empty_stdin_is_error(backend, capsys, monkeypatch):
    monkeypatch.setattr(sys, "stdin", io.StringIO("   \n"))
    code = cli.main(["check"])
    captured = capsys.readouterr()
    assert code == 2
    assert "empty" in captured.err.lower()


def test_check_multiple_inputs_json_array(backend, capsys):
    backend.scores["first passage here"] = 0.9
    backend.scores["second passage here"] = 0.1
    code, data, _ = _run_json(
        capsys, ["check", "first passage here", "second passage here", "--json"]
    )
    assert code == 1
    assert isinstance(data, list) and len(data) == 2
    assert [item["overall_probability"] for item in data] == [0.9, 0.1]


def test_check_unknown_backend_and_missing_model(backend, capsys, monkeypatch):
    monkeypatch.undo()  # use the real registry lookup for the unknown backend
    code = cli.main(["check", "some text here", "--backend", "nope", "--no-fail-on-ai"])
    captured = capsys.readouterr()
    assert code == 2
    assert "Unknown detector backend" in captured.err

    def missing(*args, **kwargs):
        raise ModelNotAvailableError(
            "Detector model artifacts are missing. Run: sloppedin export-model"
        )

    monkeypatch.setattr(cli, "get_backend", missing)
    code = cli.main(["check", "some text here", "--json"])
    captured = capsys.readouterr()
    assert code == 2
    assert "export-model" in captured.err


def test_check_threshold_bounds(backend, capsys):
    code = cli.main(["check", "some text here", "--threshold", "1.5", "--no-fail-on-ai"])
    captured = capsys.readouterr()
    assert code == 2
    assert "threshold" in captured.err.lower()


def test_check_watch_validation(backend, capsys):
    code = cli.main(["check", "--watch", "not-a-file"])
    captured = capsys.readouterr()
    assert code == 2
    assert "--watch" in captured.err

    code = cli.main(["check", "--watch", "one.txt", "two.txt"])
    captured = capsys.readouterr()
    assert code == 2
    assert "one file" in captured.err

    code = cli.main(["check", "--watch", "--text", "literal"])
    captured = capsys.readouterr()
    assert code == 2


def test_check_watch_file_option_uses_existing_path(backend, tmp_path, monkeypatch):
    path = tmp_path / "watched.txt"
    path.write_text("Watched prose.", encoding="utf-8")
    watched = []
    monkeypatch.setattr(
        cli,
        "_run_watch",
        lambda args, backend_obj, target: watched.append(target) or 0,
    )

    code = cli.main(["check", "--watch", "--file", str(path)])

    assert code == 0
    assert watched == [path]


def test_check_url_missing_ardia_fallback(backend, capsys, monkeypatch):
    monkeypatch.setattr(ardia_module.shutil, "which", lambda _name: None)
    code = cli.main(["check", "https://www.linkedin.com/posts/example", "--json"])
    captured = capsys.readouterr()
    assert code == 2
    assert "Ardia is not available" in captured.err
    assert "Paste the text directly" in captured.err
    assert captured.out == ""


def test_check_renders_panel_without_json(backend, capsys):
    backend.scores["This draft is pure slop."] = 0.9
    code = cli.main(["check", "This draft is pure slop."])
    captured = capsys.readouterr()
    assert code == 1
    assert "AI-GENERATED" in captured.out
    assert "90.0%" in captured.out


# ---------------------------------------------------------------------------
# fetch


def test_fetch_missing_ardia_and_bad_url(capsys, monkeypatch):
    monkeypatch.setattr(ardia_module.shutil, "which", lambda _name: None)
    code = cli.main(["fetch", "https://www.linkedin.com/posts/example"])
    captured = capsys.readouterr()
    assert code == 2
    assert "Ardia is not available" in captured.err
    assert "stdin" in captured.err

    code = cli.main(["fetch", "ftp://example.com/file"])
    captured = capsys.readouterr()
    assert code == 2
    assert "Unsupported URL" in captured.err


def test_fetch_success_json_and_text(capsys, monkeypatch):
    monkeypatch.setattr(ardia_module.shutil, "which", lambda _name: "/usr/bin/ardia")
    payload = {
        "url": "https://www.linkedin.com/posts/resolved",
        "title": "Resolved title",
        "text": "Fetched post body",
    }
    wrapped = (
        "<<<UNTRUSTED_PAGE_CONTENT nonce=n1>>>\n"
        + json.dumps(payload)
        + "\n<<<END_UNTRUSTED_PAGE_CONTENT nonce=n1>>>\n"
    )
    monkeypatch.setattr(
        ardia_module.subprocess,
        "run",
        lambda *a, **k: type(
            "P", (), {"returncode": 0, "stdout": wrapped, "stderr": ""}
        )(),
    )
    code = cli.main(["fetch", "https://www.linkedin.com/posts/x", "--json"])
    captured = capsys.readouterr()
    assert code == 0
    data = json.loads(captured.out)
    assert data == {
        "url": "https://www.linkedin.com/posts/x",
        "resolved_url": payload["url"],
        "title": payload["title"],
        "text": payload["text"],
        "via": "ardia",
    }

    code = cli.main(["fetch", "https://www.linkedin.com/posts/x"])
    captured = capsys.readouterr()
    assert code == 0
    assert captured.out.strip() == "Fetched post body"


# ---------------------------------------------------------------------------
# guard


GOOD_ORIG = "The release adds 3 retry options to the client on March 5, 2026."
GOOD_CAND = "The release adds 3 retry options for the client on March 5, 2026."
BAD_CAND = "The release adds retry options for the client later."


def test_guard_cli_files_pass_and_fail(tmp_path, capsys, monkeypatch):
    monkeypatch.setenv("SLOPPEDIN_SEMANTIC_CACHE", str(tmp_path / "empty-cache"))
    orig = tmp_path / "orig.txt"
    good = tmp_path / "good.txt"
    bad = tmp_path / "bad.txt"
    orig.write_text(GOOD_ORIG, encoding="utf-8")
    good.write_text(GOOD_CAND, encoding="utf-8")
    bad.write_text(BAD_CAND, encoding="utf-8")

    code, data, _ = _run_json(
        capsys,
        [
            "guard",
            "--original-file",
            str(orig),
            "--candidate-file",
            str(good),
            "--semantic",
            "off",
            "--json",
        ],
    )
    assert code == 0
    assert data["passed"] is True
    assert data["findings"] == []

    code, data, _ = _run_json(
        capsys,
        [
            "guard",
            "--original-file",
            str(orig),
            "--candidate-file",
            str(bad),
            "--semantic",
            "off",
            "--json",
        ],
    )
    assert code == 1
    assert data["passed"] is False
    critical_codes = {f["code"] for f in data["critical"]}
    assert {"number", "date"} <= critical_codes

    # auto mode without a model records a warning but still passes on
    # deterministic checks alone.
    code, data, _ = _run_json(
        capsys,
        [
            "guard",
            "--original-file",
            str(orig),
            "--candidate-file",
            str(good),
            "--semantic",
            "auto",
            "--json",
        ],
    )
    assert code == 0
    assert data["passed"] is True
    assert data["semantic"]["ran"] is False
    assert data["semantic"]["status"] == "unavailable"
    assert "semantic_unavailable" in {f["code"] for f in data["warnings"]}


def test_guard_cli_positional_text_and_errors(tmp_path, capsys, monkeypatch):
    code = cli.main(["guard", GOOD_ORIG, GOOD_CAND, "--semantic", "off"])
    captured = capsys.readouterr()
    assert code == 0
    assert "PASS" in captured.out

    code = cli.main(["guard", GOOD_ORIG, BAD_CAND, "--semantic", "off"])
    captured = capsys.readouterr()
    assert code == 1
    assert "FAIL" in captured.out

    code = cli.main(
        ["guard", GOOD_ORIG, GOOD_CAND, "--original-file", "x", "--semantic", "off"]
    )
    captured = capsys.readouterr()
    assert code == 2
    assert "not both" in captured.err

    code = cli.main(["guard", GOOD_ORIG, "--semantic", "off"])
    captured = capsys.readouterr()
    assert code == 2

    code = cli.main(
        [
            "guard",
            "--original-file",
            str(tmp_path / "missing.txt"),
            "--candidate-file",
            str(tmp_path / "also-missing.txt"),
            "--semantic",
            "off",
        ]
    )
    captured = capsys.readouterr()
    assert code == 2
    assert "not found" in captured.err


def test_guard_positional_reads_existing_file_paths(tmp_path, capsys):
    orig = tmp_path / "o.txt"
    cand = tmp_path / "c.txt"
    orig.write_text(GOOD_ORIG, encoding="utf-8")
    cand.write_text(BAD_CAND, encoding="utf-8")
    code, data, _ = _run_json(
        capsys, ["guard", str(orig), str(cand), "--semantic", "off", "--json"]
    )
    assert code == 1
    assert data["passed"] is False


def test_guard_semantic_required_missing_exits_2(tmp_path, capsys, monkeypatch):
    monkeypatch.setenv("SLOPPEDIN_SEMANTIC_CACHE", str(tmp_path / "empty"))
    code = cli.main(
        ["guard", GOOD_ORIG, GOOD_CAND, "--semantic", "required", "--json"]
    )
    captured = capsys.readouterr()
    assert code == 2
    assert "semantic" in captured.err.lower()
    assert captured.out == ""


# ---------------------------------------------------------------------------
# humanize


H_ORIG = "The release adds 3 retry options to the client."
H_C1 = "The release adds 3 retry options for the client."
H_C2 = "The release adds 3 retry options for clients."
H_BAD = "The release adds retry options for the client."


def test_humanize_cli_accepts_improving_passes_json(tmp_path, capsys, monkeypatch):
    orig_file = tmp_path / "draft.txt"
    orig_text = H_ORIG + "\n"
    orig_file.write_text(orig_text, encoding="utf-8")
    script = _write_rewriter(tmp_path, {1: H_C1, 2: H_C2})
    backend = MappingBackend({orig_text: 0.9, H_C1: 0.6, H_C2: 0.3})
    monkeypatch.setattr(cli, "get_backend", lambda *a, **k: backend)

    code, data, _ = _run_json(
        capsys,
        [
            "humanize",
            str(orig_file),
            "--rewriter-cmd",
            _rewriter_cmd(script),
            "--semantic",
            "off",
            "--json",
            "--max-passes",
            "2",
        ],
    )
    assert code == 0
    assert data["command"] == "humanize"
    assert data["protocol"] == "sloppedin-rewrite/v1"
    assert data["original"] == orig_text
    assert data["final_text"] == H_C2
    assert data["initial_probability"] == 0.9
    assert data["final_probability"] == 0.3
    assert data["verdict"] == "human"
    assert data["passed"] is True
    assert data["acceptances"] == 2
    assert data["rejections"] == 0
    assert len(data["passes"]) == 2
    assert [p["accepted"] for p in data["passes"]] == [True, True]
    assert data["source"] == str(orig_file)
    assert data["backend"] == "fake"
    # Both candidates were scored; guard ran before each score.
    assert backend.analyzed == [orig_text, H_C1, H_C2]


def test_humanize_cli_rollback_on_guard_failure(tmp_path, capsys, monkeypatch):
    script = _write_rewriter(tmp_path, {1: H_BAD, 2: H_C1})
    backend = MappingBackend({H_ORIG: 0.9, H_BAD: 0.01, H_C1: 0.2})
    monkeypatch.setattr(cli, "get_backend", lambda *a, **k: backend)

    code, data, _ = _run_json(
        capsys,
        [
            "humanize",
            H_ORIG,
            "--text",
            "--rewriter-cmd",
            _rewriter_cmd(script),
            "--semantic",
            "off",
            "--json",
        ],
    )
    assert code == 0
    assert data["final_text"] == H_C1
    assert data["acceptances"] == 1
    assert data["rejections"] == 1
    first, second = data["passes"]
    assert first["accepted"] is False
    assert first["reason"] == "guard_failed"
    assert any(f["code"] == "number" for f in first["guard"]["critical"])
    assert second["accepted"] is True
    # The guard-rejected candidate never reached the detector.
    assert H_BAD not in backend.analyzed


def test_humanize_cli_rollback_on_no_improvement(tmp_path, capsys, monkeypatch):
    script = _write_rewriter(tmp_path, {1: H_C1})
    backend = MappingBackend({H_ORIG: 0.9, H_C1: 0.95})
    monkeypatch.setattr(cli, "get_backend", lambda *a, **k: backend)

    argv = [
        "humanize",
        H_ORIG,
        "--text",
        "--rewriter-cmd",
        _rewriter_cmd(script),
        "--semantic",
        "off",
        "--json",
        "--max-passes",
        "1",
    ]
    code, data, _ = _run_json(capsys, argv)
    assert code == 1
    assert data["final_text"] == H_ORIG
    assert data["final_probability"] == 0.9
    assert data["passed"] is False
    assert data["acceptances"] == 0
    assert data["rejections"] == 1
    assert data["passes"][0]["reason"] == "no_improvement"

    code, data, _ = _run_json(capsys, argv + ["--no-fail-on-ai"])
    assert code == 0
    assert data["final_text"] == H_ORIG


def test_humanize_cli_out_file_and_early_flagged_exit(tmp_path, capsys, monkeypatch):
    script = _write_rewriter(tmp_path, {1: H_C1})
    backend = MappingBackend({H_ORIG: 0.9, H_C1: 0.6})
    monkeypatch.setattr(cli, "get_backend", lambda *a, **k: backend)
    out_path = tmp_path / "nested" / "clean.txt"
    code = cli.main(
        [
            "humanize",
            H_ORIG,
            "--text",
            "--rewriter-cmd",
            _rewriter_cmd(script),
            "--semantic",
            "off",
            "--max-passes",
            "1",
            "--out",
            str(out_path),
        ]
    )
    captured = capsys.readouterr()
    assert code == 1  # still at/above threshold after the bounded loop
    assert "wrote" in captured.err
    assert captured.out.strip() == H_C1
    assert out_path.read_text(encoding="utf-8") == H_C1 + "\n"
    assert "HUMAN" not in captured.err or "AI-GENERATED" in captured.err


def test_humanize_cli_requires_rewriter_only_when_flagged(capsys, monkeypatch):
    backend = MappingBackend({H_ORIG: 0.9})
    monkeypatch.setattr(cli, "get_backend", lambda *a, **k: backend)
    code = cli.main(["humanize", H_ORIG, "--text", "--semantic", "off"])
    captured = capsys.readouterr()
    assert code == 2
    assert "--rewriter-cmd" in captured.err

    backend.scores[H_ORIG] = 0.1
    code, data, _ = _run_json(
        capsys, ["humanize", H_ORIG, "--text", "--semantic", "off", "--json"]
    )
    assert code == 0
    assert data["final_text"] == H_ORIG
    assert data["passes"] == []
    assert data["passed"] is True


def test_humanize_cli_validation_errors(capsys, monkeypatch):
    backend = MappingBackend({H_ORIG: 0.9})
    monkeypatch.setattr(cli, "get_backend", lambda *a, **k: backend)

    code = cli.main(["humanize", H_ORIG, "--text", "--max-passes", "0"])
    captured = capsys.readouterr()
    assert code == 2
    assert "max-passes" in captured.err

    code = cli.main(["humanize", "one input", "two input", "--semantic", "off"])
    captured = capsys.readouterr()
    assert code == 2
    assert "exactly one" in captured.err

    code = cli.main(["humanize", H_ORIG, "--text", "--threshold", "2"])
    captured = capsys.readouterr()
    assert code == 2

    code = cli.main(
        ["humanize", H_ORIG, "--text", "--target-threshold", "-0.1", "--semantic", "off"]
    )
    captured = capsys.readouterr()
    assert code == 2


def test_humanize_cli_semantic_required_missing(tmp_path, capsys, monkeypatch):
    monkeypatch.setenv("SLOPPEDIN_SEMANTIC_CACHE", str(tmp_path / "empty"))
    backend = MappingBackend({H_ORIG: 0.9})
    monkeypatch.setattr(cli, "get_backend", lambda *a, **k: backend)
    code = cli.main(
        ["humanize", H_ORIG, "--text", "--semantic", "required", "--rewriter-cmd", "true"]
    )
    captured = capsys.readouterr()
    assert code == 2
    assert "semantic" in captured.err.lower()


# ---------------------------------------------------------------------------
# informational commands and setup


def test_version_formats_and_backends(capsys):
    code = cli.main(["--version"])
    captured = capsys.readouterr()
    assert code == 0
    assert "sloppedin 0.1.0" in captured.out

    code = cli.main(["formats"])
    captured = capsys.readouterr()
    assert code == 0
    for name in ("markdown", "typst", "latex"):
        assert name in captured.out

    code = cli.main(["backends"])
    captured = capsys.readouterr()
    assert code == 0
    assert "desklib" in captured.out


def test_setup_check_status(tmp_path, capsys, monkeypatch):
    detector_dir = tmp_path / "detector"
    semantic_dir = tmp_path / "semantic"
    detector_dir.mkdir()
    semantic_dir.mkdir()
    monkeypatch.setenv("SLOPPEDIN_DETECTOR_CACHE", str(detector_dir))
    monkeypatch.setenv("SLOPPEDIN_SEMANTIC_CACHE", str(semantic_dir))

    code = cli.main(["setup", "--check"])
    captured = capsys.readouterr()
    assert code == 1
    assert "tokenizer.json: missing" in captured.out
    assert "MiniLM semantic guard: not installed" in captured.out

    (detector_dir / "tokenizer.json").write_text("{}", encoding="utf-8")
    (detector_dir / "model_fp16.onnx").write_bytes(b"fake")
    code = cli.main(["setup", "--check"])
    captured = capsys.readouterr()
    assert code == 0
    assert "tokenizer.json: present" in captured.out
    assert "fp16: present" in captured.out
    assert "int8: missing" in captured.out

    (semantic_dir / "model_quantized.onnx").write_bytes(b"fake")
    (semantic_dir / "tokenizer.json").write_text("{}", encoding="utf-8")
    code = cli.main(["setup", "--check"])
    captured = capsys.readouterr()
    assert code == 0
    assert "MiniLM semantic guard: present" in captured.out


@pytest.mark.skipif(
    importlib.util.find_spec("torch") is not None,
    reason="export extra dependencies are installed",
)
def test_export_model_missing_dependencies(capsys):
    code = cli.main(["export-model"])
    captured = capsys.readouterr()
    assert code == 2
    assert "Export dependencies are not installed" in captured.err
    assert "uv sync --extra export" in captured.err


# ---------------------------------------------------------------------------
# Real detector CLI smoke test


MODEL_READY = (
    get_model_path("fp16").is_file() and get_tokenizer_path().is_file()
)


@pytest.mark.skipif(not MODEL_READY, reason="desklib fp16 ONNX cache not present")
def test_real_cli_smoke_json_on_slop_fixture(tmp_path):
    env = dict(os.environ)
    env["NO_COLOR"] = "1"
    env.pop("SLOPPEDIN_DETECTOR_CACHE", None)
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "sloppedin",
            "check",
            str(FIXTURES / "ai_slop.txt"),
            "--json",
        ],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert proc.returncode in (0, 1), proc.stderr
    assert proc.returncode == 1, "the synthetic slop fixture should be flagged"
    data = json.loads(proc.stdout)
    assert data["schema_version"] == 1
    assert data["command"] == "check"
    assert data["kind"] == "file"
    assert data["format"] == "plain"
    assert data["backend"] == "desklib"
    assert data["variant"] == "fp16"
    assert data["overall_probability"] >= 0.5
    assert data["verdict"] == "ai"
    assert data["total_words"] > 20
    assert isinstance(data["paragraphs"], list) and data["paragraphs"]
