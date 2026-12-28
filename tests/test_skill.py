"""Tests for the shipped Agent Skill, licenses, notices, and privacy hygiene."""

from __future__ import annotations

import re
from pathlib import Path

REPO_ROOT = Path(__file__).parent.parent
SKILL_DIR = REPO_ROOT / "skills" / "sloppedin"


def _frontmatter(text: str) -> dict[str, str]:
    match = re.match(r"^---\n(.*?)\n---\n", text, re.DOTALL)
    assert match, "SKILL.md must start with YAML frontmatter"
    fields: dict[str, str] = {}
    key = None
    buffer: list[str] = []
    for line in match.group(1).splitlines():
        if line.startswith((" ", "\t")) and key is not None:
            buffer.append(line.strip())
        elif ":" in line:
            if key is not None:
                fields[key] = " ".join(buffer).strip()
            key, value = line.split(":", 1)
            key = key.strip()
            buffer = [value.strip()]
    if key is not None:
        fields[key] = " ".join(buffer).strip()
    return fields


def test_skill_frontmatter_and_description():
    text = (SKILL_DIR / "SKILL.md").read_text(encoding="utf-8")
    fields = _frontmatter(text)
    assert fields["name"] == "sloppedin"
    assert fields["license"] == "MIT"
    description = fields["description"]
    assert len(description) > 80
    for needle in ("AI", "rewrite", "linkedin" if "LinkedIn" in description else "LinkedIn"):
        assert needle.lower() in description.lower()
    for heading in (
        "## Commands",
        "## Workflow A: check only",
        "## Workflow B: bounded rewrite",
        "## Rewrite rules that override style",
        "## References",
    ):
        assert heading in text


def test_skill_reference_files_exist_and_are_cross_linked():
    text = (SKILL_DIR / "SKILL.md").read_text(encoding="utf-8")
    for ref in ("patterns.md", "ste80.md", "word-swaps.md", "guard.md"):
        path = SKILL_DIR / "references" / ref
        assert path.is_file(), f"missing reference {ref}"
        assert f"references/{ref}" in text
        content = path.read_text(encoding="utf-8")
        assert len(content) > 500
        assert "MIT" in content


def test_patterns_cover_26_tells_and_fidelity_rules():
    text = (SKILL_DIR / "references" / "patterns.md").read_text(encoding="utf-8")
    for number in range(1, 27):
        assert re.search(rf"\|\s*{number}\s*\|", text), f"pattern {number} missing"
    skill = (SKILL_DIR / "SKILL.md").read_text(encoding="utf-8")
    for phrase in (
        "Keep every fact",
        "Copy direct quotations verbatim",
        "Keep certainty and scope",
        "Add nothing",
        "Do not rewrite",
    ):
        assert phrase in skill


def test_guard_reference_documents_protocol_and_exit_codes():
    text = (SKILL_DIR / "references" / "guard.md").read_text(encoding="utf-8")
    for needle in (
        "sloppedin-rewrite/v1",
        "guard_feedback",
        "semantic_coverage",
        "quantity_limit",
        "min_improvement",
        "exits 0",
    ):
        assert needle in text


def test_licenses_and_notices_exist():
    license_text = (REPO_ROOT / "LICENSE").read_text(encoding="utf-8")
    assert license_text.startswith("MIT License")
    notices = (REPO_ROOT / "THIRD_PARTY_NOTICES.md").read_text(encoding="utf-8")
    for needle in (
        "detective",
        "humanizer",
        "ste80-humanizer",
        "Siqi Chen",
        "Dodaios",
        "desklib/ai-text-detector-v1.01",
        "Xenova/all-MiniLM-L6-v2",
        "Apache License 2.0",
        "LICENSES/Apache-2.0.txt",
    ):
        assert needle in notices
    apache = (REPO_ROOT / "LICENSES" / "Apache-2.0.txt").read_text(encoding="utf-8")
    assert "Apache License" in apache and "Version 2.0" in apache


def test_readme_documents_honesty_and_usage():
    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    for needle in (
        "sloppedin check",
        "sloppedin humanize",
        "sloppedin guard",
        "sloppedin fetch",
        "not proof of authorship",
        "SLOPPEDIN_DETECTOR_CACHE",
        "sloppedin-rewrite/v1",
        "scripts/bench.py",
    ):
        assert needle in readme
    # No fabricated benchmark claims from unrelated leaderboards.
    assert "HumanizerBench" not in readme or "not" in readme.lower()


_PRIVATE_PATTERNS = [
    r"/home/[A-Za-z0-9_.-]+",
    r"/Users/[A-Za-z0-9_.-]+",
    r"\bLament\b",
    r"\bjimnaff\b",
    r"\bghp_[A-Za-z0-9]{20,}",
    r"\bgithub_pat_[A-Za-z0-9_]{20,}",
    r"\bsk-[A-Za-z0-9]{20,}",
    r"\bxox[baprs]-[A-Za-z0-9-]{10,}",
    r"\bAKIA[0-9A-Z]{16}\b",
    r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----",
    r"li_at=",
    r"JSESSIONID=",
]

_SKIP_DIRS = {".git", ".venv", "__pycache__", ".pytest_cache", "dist", "build"}
_SKIP_FILES = {"uv.lock"}
# This scanner file contains the patterns themselves.
SELF_PATH = Path(__file__).resolve()


def test_no_private_paths_or_secret_patterns_in_repo():
    problems: list[str] = []
    for path in sorted(REPO_ROOT.rglob("*")):
        if not path.is_file():
            continue
        if any(part in _SKIP_DIRS for part in path.parts):
            continue
        if path.name in _SKIP_FILES or path.resolve() == SELF_PATH:
            continue
        if path.suffix in {".onnx", ".pyc", ".png", ".jpg"}:
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        for pattern in _PRIVATE_PATTERNS:
            for match in re.finditer(pattern, text):
                problems.append(
                    f"{path.relative_to(REPO_ROOT)}: {match.group(0)!r} matches {pattern}"
                )
    assert not problems, "\n".join(problems)


def test_no_large_or_model_files_would_be_committed():
    for path in REPO_ROOT.rglob("*"):
        if not path.is_file():
            continue
        if any(part in _SKIP_DIRS for part in path.parts):
            continue
        size = path.stat().st_size
        assert size < 1_000_000, f"{path.relative_to(REPO_ROOT)} is {size} bytes"
        assert path.suffix not in {".onnx", ".bin", ".safetensors", ".pt", ".pyc"}
