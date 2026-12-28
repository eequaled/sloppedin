"""Command-line interface for sloppedin."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from rich.console import Console
from rich.markup import escape
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from sloppedin import __version__
from sloppedin.config import (
    DEFAULT_BACKEND,
    DEFAULT_THRESHOLD,
    DEFAULT_VARIANT,
    MODEL_FILENAMES,
    TOKENIZER_FILENAME,
    get_detector_cache_dir,
    get_export_cache_dir,
    get_semantic_cache_dir,
    semantic_model_installed,
)
from sloppedin.detectors import (
    BackendError,
    ModelNotAvailableError,
    get_backend,
    list_backends,
)
from sloppedin.fetchers import FetcherError, fetch_url
from sloppedin.fidelity import GuardConfig, guard_text
from sloppedin.formats import list_formats
from sloppedin.inputs import InputError, ResolvedInput, resolve_inputs
from sloppedin.loop import (
    CommandRewriter,
    LoopConfig,
    RewriterError,
    run_bounded_loop,
)
from sloppedin.report import (
    render_guard_report,
    render_report,
    report_to_dict,
    score_style,
)
from sloppedin.semantic import (
    SemanticUnavailableError,
    download_semantic_model,
    load_semantic_embedder,
)

SUBCOMMANDS = {
    "check",
    "humanize",
    "guard",
    "fetch",
    "formats",
    "backends",
    "setup",
    "export-model",
}

console = Console()
err_console = Console(stderr=True)


def _error(message: str) -> None:
    print(f"error: {message}", file=sys.stderr)


# ---------------------------------------------------------------------------
# Argument helpers


def _add_input_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "inputs",
        nargs="*",
        metavar="INPUT",
        help="Text, file path (.md/.txt/.typ/.tex), URL, or '-' for stdin.",
    )
    parser.add_argument(
        "--text",
        action="store_true",
        help="Treat positional INPUT arguments as literal text (never paths/URLs).",
    )
    parser.add_argument(
        "--file",
        action="append",
        default=[],
        metavar="PATH",
        help="Read a file (repeatable). Missing files are an error.",
    )
    parser.add_argument(
        "--format",
        choices=["markdown", "typst", "latex", "plain"],
        default=None,
        help="Force a format extractor instead of auto-detection by extension.",
    )
    parser.add_argument(
        "--raw",
        action="store_true",
        help="Skip format extraction and score raw text.",
    )
    parser.add_argument(
        "--max-chars",
        type=int,
        default=50000,
        help="Maximum characters kept from a fetched URL (default: 50000).",
    )
    parser.add_argument(
        "--fetch-timeout",
        type=float,
        default=90.0,
        help="Timeout in seconds for a URL fetch (default: 90).",
    )


def _add_backend_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--backend",
        default=DEFAULT_BACKEND,
        help=f"Detector backend name (default: {DEFAULT_BACKEND}).",
    )
    parser.add_argument(
        "--variant",
        choices=["fp16", "int8", "fp32"],
        default=DEFAULT_VARIANT,
        help=f"Model precision variant (default: {DEFAULT_VARIANT}).",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=None,
        help="ONNX Runtime intra-op threads (default: runtime choice).",
    )
    parser.add_argument(
        "-t",
        "--threshold",
        type=float,
        default=DEFAULT_THRESHOLD,
        help=f"AI probability threshold in [0,1] (default: {DEFAULT_THRESHOLD}).",
    )
    parser.add_argument(
        "--min-words",
        type=int,
        default=8,
        help="Minimum words for a paragraph to get its own score (default: 8).",
    )


def _add_guard_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--semantic",
        choices=["auto", "off", "required"],
        default="auto",
        help=(
            "Semantic guard mode: auto (use if MiniLM cache exists), off, or "
            "required (error if missing). Default: auto."
        ),
    )
    parser.add_argument(
        "--min-semantic-similarity",
        type=float,
        default=0.60,
        help="Minimum document cosine similarity for the semantic guard (default: 0.60).",
    )
    parser.add_argument(
        "--min-sentence-coverage",
        type=float,
        default=0.45,
        help="Minimum per-sentence coverage for the semantic guard (default: 0.45).",
    )
    parser.add_argument(
        "--min-length-ratio",
        type=float,
        default=0.6,
        help="Minimum candidate/original word ratio (default: 0.6).",
    )
    parser.add_argument(
        "--max-length-ratio",
        type=float,
        default=1.4,
        help="Maximum candidate/original word ratio (default: 1.4).",
    )
    parser.add_argument(
        "--min-key-term-retention",
        type=float,
        default=0.70,
        help="Minimum retained content-term fraction (default: 0.70).",
    )


def _guard_config(args: argparse.Namespace) -> GuardConfig:
    return GuardConfig(
        min_length_ratio=args.min_length_ratio,
        max_length_ratio=args.max_length_ratio,
        min_key_term_retention=args.min_key_term_retention,
        min_semantic_similarity=args.min_semantic_similarity,
        min_sentence_coverage=args.min_sentence_coverage,
    )


def _resolve(args: argparse.Namespace) -> list[ResolvedInput]:
    return resolve_inputs(
        list(args.inputs),
        text_mode=args.text,
        files=list(args.file),
        format_override=args.format,
        raw=args.raw,
        max_chars=args.max_chars,
        fetch_timeout=args.fetch_timeout,
    )


def _get_backend(args: argparse.Namespace):
    if not (0.0 <= args.threshold <= 1.0):
        raise ValueError("--threshold must be between 0 and 1")
    return get_backend(args.backend, variant=args.variant, threads=args.threads)


def _analyze_input(args: argparse.Namespace, backend, inp: ResolvedInput):
    started = time.perf_counter()
    report = backend.analyze(
        inp.text,
        threshold=args.threshold,
        fmt=inp.fmt,
        include_paragraphs=not getattr(args, "no_paragraphs", False),
        min_paragraph_words=args.min_words,
    )
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    payload = report_to_dict(
        inp.source,
        report,
        elapsed_ms,
        fmt_name=inp.fmt_name,
        kind=inp.kind,
        backend=getattr(backend, "name", args.backend),
        variant=getattr(backend, "variant", args.variant),
        fetcher=inp.fetcher,
        title=inp.title,
    )
    return report, payload


def _emit_check(args: argparse.Namespace, results: list[tuple[object, dict]]) -> None:
    if args.json:
        if len(results) == 1:
            print(json.dumps(results[0][1], indent=2, ensure_ascii=False))
        else:
            print(
                json.dumps(
                    [payload for _, payload in results],
                    indent=2,
                    ensure_ascii=False,
                )
            )
        return
    for report, payload in results:
        render_report(
            console,
            payload["source"],
            report,
            payload["inference_ms"],
            fmt_name=payload["format"],
            show_paragraphs=not args.no_paragraphs,
            flagged_only=args.flagged_only,
        )


# ---------------------------------------------------------------------------
# check


def _watch_path(args: argparse.Namespace) -> Path | None:
    if args.file:
        path = Path(args.file[0]).expanduser()
        return path if path.is_file() else None
    if args.inputs and not args.text:
        candidate = args.inputs[0]
        if not candidate.lower().startswith(("http://", "https://")):
            path = Path(candidate).expanduser()
            if path.is_file():
                return path
    return None


def cmd_check(args: argparse.Namespace) -> int:
    if args.watch:
        if len(args.inputs) + len(args.file) != 1:
            _error("--watch requires exactly one file input")
            return 2
        if args.text:
            _error("--watch cannot be used with --text")
            return 2
        watch_target = _watch_path(args)
        if watch_target is None:
            _error("--watch requires an existing file path (not a URL or literal text)")
            return 2
        try:
            backend = _get_backend(args)
        except (BackendError, ModelNotAvailableError, ValueError) as exc:
            _error(str(exc))
            return 2
        return _run_watch(args, backend, watch_target)

    try:
        inputs = _resolve(args)
    except InputError as exc:
        _error(str(exc))
        return 2

    try:
        backend = _get_backend(args)
        results = [_analyze_input(args, backend, inp) for inp in inputs]
    except (BackendError, ModelNotAvailableError, ValueError) as exc:
        _error(str(exc))
        return 2

    _emit_check(args, results)
    flagged = any(report.is_ai for report, _ in results)
    if flagged and args.fail_on_ai:
        return 1
    return 0


def _run_watch(args: argparse.Namespace, backend, path: Path) -> int:
    try:
        from watchfiles import watch
    except ImportError:
        _error("watchfiles is required for --watch (pip install watchfiles)")
        return 2

    def run_once(first: bool) -> int:
        if not first:
            if args.json:
                print("", flush=True)
            else:
                console.print("[dim]--- file changed, rescoring ---[/dim]")
        try:
            inputs = resolve_inputs(
                [str(path)],
                format_override=args.format,
                raw=args.raw,
                max_chars=args.max_chars,
                fetch_timeout=args.fetch_timeout,
            )
            results = [_analyze_input(args, backend, inp) for inp in inputs]
        except InputError as exc:
            _error(str(exc))
            return 2
        _emit_check(args, results)
        console.file.flush() if hasattr(console, "file") else None
        return 0

    run_once(True)
    try:
        for _changes in watch(str(path)):
            run_once(False)
    except KeyboardInterrupt:
        return 0
    return 0


# ---------------------------------------------------------------------------
# fetch


def cmd_fetch(args: argparse.Namespace) -> int:
    try:
        doc = fetch_url(
            args.url,
            max_chars=args.max_chars,
            timeout=args.timeout,
            fetcher=args.fetcher,
        )
    except FetcherError as exc:
        _error(str(exc))
        return 2
    if args.json:
        print(json.dumps(doc.to_dict(), indent=2, ensure_ascii=False))
    else:
        print(doc.text)
    return 0


# ---------------------------------------------------------------------------
# guard


def _read_guard_value(value: str | None, file_path: str | None, label: str) -> str:
    if file_path is not None:
        path = Path(file_path).expanduser()
        if not path.exists():
            raise InputError(f"{label} file not found: {path}")
        if not path.is_file():
            raise InputError(f"{label} path is not a file: {path}")
        try:
            return path.read_text(encoding="utf-8-sig", errors="replace")
        except OSError as exc:
            raise InputError(f"Could not read {path}: {exc}") from exc
    if value is None:
        raise InputError(f"Missing {label} text/file")
    path = Path(value).expanduser()
    if path.exists() and path.is_file():
        try:
            return path.read_text(encoding="utf-8-sig", errors="replace")
        except OSError as exc:
            raise InputError(f"Could not read {path}: {exc}") from exc
    return value


def _load_embedder_for_mode(mode: str):
    if mode == "off":
        return None
    try:
        embedder, _warning = load_semantic_embedder(required=(mode == "required"))
    except SemanticUnavailableError:
        raise
    return embedder


def cmd_guard(args: argparse.Namespace) -> int:
    if args.original_file is not None or args.candidate_file is not None:
        if args.texts:
            _error(
                "Use either positional ORIGINAL CANDIDATE or "
                "--original-file/--candidate-file, not both"
            )
            return 2
        original_value, candidate_value = None, None
    else:
        if len(args.texts) != 2:
            _error("guard requires ORIGINAL CANDIDATE or --original-file/--candidate-file")
            return 2
        original_value, candidate_value = args.texts

    try:
        original = _read_guard_value(original_value, args.original_file, "original")
        candidate = _read_guard_value(candidate_value, args.candidate_file, "candidate")
    except InputError as exc:
        _error(str(exc))
        return 2

    try:
        embedder = _load_embedder_for_mode(args.semantic)
    except SemanticUnavailableError as exc:
        _error(str(exc))
        return 2

    try:
        report = guard_text(
            original,
            candidate,
            config=_guard_config(args),
            semantic_mode=args.semantic,
            embedder=embedder,
        )
    except SemanticUnavailableError as exc:
        _error(str(exc))
        return 2

    if args.json:
        print(json.dumps(report.to_dict(), indent=2, ensure_ascii=False))
    else:
        render_guard_report(console, original, candidate, report)
    return 0 if report.passed else 1


# ---------------------------------------------------------------------------
# humanize


class _MissingRewriter:
    def __call__(self, payload: dict) -> str:
        raise RewriterError("--rewriter-cmd is required to rewrite flagged text")


def _render_loop_summary(console_obj: Console, result, source: str) -> None:
    pct_before = result.initial_probability * 100
    pct_after = result.final_probability * 100
    style = score_style(result.final_probability, result.threshold)
    verdict = "HUMAN" if result.passed else "AI-GENERATED"
    header = Text()
    header.append(f"{verdict} ", style=style)
    header.append(f"({pct_after:.1f}% AI)  ", style=style)
    header.append(f"{pct_before:.1f}% -> {pct_after:.1f}%\n", style=style)
    header.append(
        f"acceptances: {result.acceptances} · rejections: {result.rejections} · "
        f"passes run: {len(result.passes)}",
        style="dim",
    )
    console_obj.print(
        Panel(header, title=escape(source), title_align="left", expand=False)
    )
    if not result.passes:
        console_obj.print("[dim]No rewrite passes were needed.[/dim]")
        return
    table = Table(show_header=True, header_style="bold", box=None, pad_edge=False)
    table.add_column("Pass", justify="right", width=4)
    table.add_column("Result", width=8)
    table.add_column("Before", justify="right", width=7)
    table.add_column("After", justify="right", width=7)
    table.add_column("Detail", overflow="fold")
    for item in result.passes:
        accepted = item.get("accepted", False)
        after = item.get("probability_after")
        after_str = f"{after * 100:5.1f}%" if isinstance(after, (int, float)) else "-"
        table.add_row(
            str(item.get("pass", "")),
            Text("kept" if accepted else "rolled back", style="green" if accepted else "yellow"),
            f"{item.get('probability_before', 0) * 100:5.1f}%",
            after_str,
            Text(f"{item.get('reason', '')}: {item.get('detail', '')}"),
        )
    console_obj.print(table)


def cmd_humanize(args: argparse.Namespace) -> int:
    if args.max_passes < 1:
        _error("--max-passes must be at least 1")
        return 2
    if not (0.0 <= args.threshold <= 1.0):
        _error("--threshold must be between 0 and 1")
        return 2
    if args.target_threshold is not None and not (0.0 <= args.target_threshold <= 1.0):
        _error("--target-threshold must be between 0 and 1")
        return 2

    try:
        inputs = _resolve(args)
    except InputError as exc:
        _error(str(exc))
        return 2
    if len(inputs) != 1:
        _error("humanize accepts exactly one input (text, file, stdin, or URL)")
        return 2
    inp = inputs[0]

    try:
        backend = _get_backend(args)
    except (BackendError, ModelNotAvailableError, ValueError) as exc:
        _error(str(exc))
        return 2

    target = args.target_threshold if args.target_threshold is not None else args.threshold

    try:
        embedder = _load_embedder_for_mode(args.semantic)
    except SemanticUnavailableError as exc:
        _error(str(exc))
        return 2

    if not args.rewriter_cmd:
        try:
            pre = backend.analyze(
                inp.text,
                threshold=args.threshold,
                fmt=inp.fmt,
                include_paragraphs=False,
                min_paragraph_words=args.min_words,
            )
        except (BackendError, ModelNotAvailableError, ValueError) as exc:
            _error(str(exc))
            return 2
        if pre.overall_probability >= target:
            _error(
                "humanize needs --rewriter-cmd to generate candidate rewrites "
                f"(current score {pre.overall_probability:.4f} is at/above target {target:.2f}). "
                "Pass --rewriter-cmd '<command>' using the sloppedin-rewrite/v1 protocol."
            )
            return 2
        rewriter = _MissingRewriter()
    else:
        try:
            rewriter = CommandRewriter(args.rewriter_cmd, timeout=args.rewriter_timeout)
        except RewriterError as exc:
            _error(str(exc))
            return 2

    cfg = LoopConfig(
        max_passes=args.max_passes,
        threshold=args.threshold,
        target_threshold=args.target_threshold,
        min_improvement=args.min_improvement,
        allow_no_improve=args.allow_no_improve,
        rewriter_timeout=args.rewriter_timeout,
        guard_config=_guard_config(args),
        semantic_mode=args.semantic,
        embedder=embedder,
        extra_instructions=args.instructions,
    )

    try:
        result = run_bounded_loop(inp.text, inp.text, backend, rewriter, config=cfg)
    except SemanticUnavailableError as exc:
        _error(str(exc))
        return 2

    if args.out:
        out_path = Path(args.out).expanduser()
        try:
            out_path.parent.mkdir(parents=True, exist_ok=True)
            text_out = result.final_text
            if not text_out.endswith("\n"):
                text_out += "\n"
            out_path.write_text(text_out, encoding="utf-8")
        except OSError as exc:
            _error(f"Could not write {out_path}: {exc}")
            return 2
        print(f"wrote {out_path}", file=sys.stderr)

    if args.json:
        payload = result.to_dict()
        payload["source"] = inp.source
        payload["kind"] = inp.kind
        payload["format"] = inp.fmt_name
        payload["backend"] = getattr(backend, "name", args.backend)
        payload["variant"] = getattr(backend, "variant", args.variant)
        print(json.dumps(payload, indent=2, ensure_ascii=False))
    else:
        _render_loop_summary(err_console, result, inp.source)
        print(result.final_text)

    flagged = result.final_probability >= result.threshold
    if flagged and args.fail_on_ai:
        return 1
    return 0


# ---------------------------------------------------------------------------
# informational / setup / export


def cmd_formats(args: argparse.Namespace) -> int:
    rows = Table(show_header=True, header_style="bold", box=None, pad_edge=False)
    rows.add_column("Format")
    rows.add_column("Extensions")
    rows.add_column("Description")
    for spec in list_formats():
        rows.add_row(spec.name, ", ".join(spec.extensions), spec.description)
    console.print(rows)
    return 0


def cmd_backends(args: argparse.Namespace) -> int:
    table = Table(show_header=True, header_style="bold", box=None, pad_edge=False)
    table.add_column("Backend")
    table.add_column("Status")
    table.add_column("Notes")
    for name in list_backends():
        if name == "desklib":
            table.add_row(
                name,
                "built-in",
                "ONNX desklib/ai-text-detector-v1.01 (fp16 default, int8/fp32 optional)",
            )
        else:
            table.add_row(name, "plugin", "registered via entry point or register_backend()")
    console.print(table)
    return 0


def cmd_setup(args: argparse.Namespace) -> int:
    if args.check:
        detector_dir = get_detector_cache_dir()
        tokenizer_ok = (detector_dir / TOKENIZER_FILENAME).is_file()
        variants = {
            name: (detector_dir / filename).is_file()
            for name, filename in MODEL_FILENAMES.items()
        }
        semantic_dir = get_semantic_cache_dir()
        detector_ready = tokenizer_ok and any(variants.values())
        print(f"detector cache: {detector_dir}")
        print(f"  tokenizer.json: {'present' if tokenizer_ok else 'missing'}")
        for name, present in variants.items():
            print(f"  {name}: {'present' if present else 'missing'}")
        print(f"semantic cache: {semantic_dir}")
        print(
            f"  MiniLM semantic guard: "
            f"{'present' if semantic_model_installed() else 'not installed (optional)'}"
        )
        if not detector_ready:
            print(
                "Detector artifacts are missing. Run `sloppedin export-model` "
                "(requires the [export] extra) or set SLOPPEDIN_DETECTOR_CACHE."
            )
            return 1
        return 0

    # Default / --semantic: download the optional semantic guard model.
    try:
        base = download_semantic_model(progress=print)
    except Exception as exc:  # network / filesystem
        _error(f"Could not download semantic model: {exc}")
        return 2
    print(f"semantic guard ready in {base}")
    detector_dir = get_detector_cache_dir()
    ready = (detector_dir / TOKENIZER_FILENAME).is_file() and any(
        (detector_dir / filename).is_file() for filename in MODEL_FILENAMES.values()
    )
    print(f"detector cache: {detector_dir} ({'ready' if ready else 'missing artifacts'})")
    if not ready:
        print(
            "Detector artifacts are missing. Run `sloppedin export-model` "
            "(requires the [export] extra) or reuse a detective export via "
            "SLOPPEDIN_DETECTOR_CACHE."
        )
    return 0


def cmd_export_model(args: argparse.Namespace) -> int:
    from sloppedin.export import export_model

    cache_dir = Path(args.cache_dir).expanduser() if args.cache_dir else None
    try:
        exported = export_model(
            cache_dir=cache_dir,
            variants=tuple(args.variants),
            verify=not args.no_verify,
        )
    except (RuntimeError, ValueError, OSError) as exc:
        _error(str(exc))
        return 2
    print("Exported:")
    for name, path in exported.items():
        print(f"  {name}: {path}")
    return 0


# ---------------------------------------------------------------------------
# Parser construction


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="sloppedin",
        description=(
            "Local-first AI-text detector and bounded, fidelity-guarded humanizing loop."
        ),
    )
    parser.add_argument(
        "-V", "--version", action="version", version=f"sloppedin {__version__}"
    )
    sub = parser.add_subparsers(dest="command", metavar="COMMAND")

    # check
    p_check = sub.add_parser(
        "check",
        help="Detect AI-sounding text (default when no subcommand is given).",
        description=(
            "Score a literal string, stdin, file, or URL. Exit 1 if the text is "
            "at/above the AI threshold (disable with --no-fail-on-ai)."
        ),
    )
    _add_input_args(p_check)
    _add_backend_args(p_check)
    p_check.add_argument("--no-paragraphs", action="store_true", help="Skip per-paragraph scoring.")
    p_check.add_argument(
        "--flagged-only",
        action="store_true",
        help="Only show paragraphs at/above the threshold.",
    )
    p_check.add_argument("--json", action="store_true", help="Emit machine-readable JSON.")
    p_check.add_argument(
        "--watch",
        action="store_true",
        help="Rescore a single file whenever it changes (Ctrl-C to stop).",
    )
    p_check.add_argument(
        "--fail-on-ai",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Exit 1 when text is at/above threshold (default: enabled).",
    )
    p_check.set_defaults(func=cmd_check)

    # fetch
    p_fetch = sub.add_parser(
        "fetch",
        help="Fetch page/post text via the optional Ardia browser adapter.",
        description="Fetch text from an http(s) URL via Ardia and print it.",
    )
    p_fetch.add_argument("url", metavar="URL")
    p_fetch.add_argument("--json", action="store_true", help="Emit JSON metadata + text.")
    p_fetch.add_argument("--max-chars", type=int, default=50000, help="Maximum characters to keep.")
    p_fetch.add_argument("--timeout", type=float, default=90.0, help="Fetch timeout in seconds.")
    p_fetch.add_argument("--fetcher", default="auto", help="Fetcher name (default: auto/ardia).")
    p_fetch.set_defaults(func=cmd_fetch)

    # guard
    p_guard = sub.add_parser(
        "guard",
        help="Check a rewrite against the original for fidelity (facts, meaning, length).",
        description=(
            "Validate CANDIDATE against ORIGINAL. Exit 0 if no critical findings, "
            "1 if any critical finding, 2 on operational errors."
        ),
    )
    p_guard.add_argument(
        "texts",
        nargs="*",
        metavar="ORIGINAL_OR_CANDIDATE",
        help="ORIGINAL and CANDIDATE literal text (non-existent file paths are read as files).",
    )
    p_guard.add_argument("--original-file", default=None, metavar="PATH", help="Original text file.")
    p_guard.add_argument("--candidate-file", default=None, metavar="PATH", help="Candidate text file.")
    _add_guard_args(p_guard)
    p_guard.add_argument("--json", action="store_true", help="Emit machine-readable JSON.")
    p_guard.set_defaults(func=cmd_guard)

    # humanize
    p_human = sub.add_parser(
        "humanize",
        help="Run a bounded, fidelity-guarded rewrite loop with an external rewriter.",
        description=(
            "Rewrite flagged text for up to --max-passes using --rewriter-cmd "
            "(sloppedin-rewrite/v1 JSON stdin/stdout protocol). A candidate is accepted "
            "only if the fidelity guard passes and its detector score strictly improves."
        ),
    )
    _add_input_args(p_human)
    _add_backend_args(p_human)
    _add_guard_args(p_human)
    p_human.add_argument(
        "--rewriter-cmd",
        default=None,
        metavar="CMD",
        help="External rewriter command (reads JSON on stdin, prints JSON {\"text\": ...}).",
    )
    p_human.add_argument(
        "--max-passes",
        type=int,
        default=2,
        help="Maximum rewrite passes (default: 2).",
    )
    p_human.add_argument(
        "--target-threshold",
        type=float,
        default=None,
        help="Stop early when the score drops below this (default: --threshold).",
    )
    p_human.add_argument(
        "--min-improvement",
        type=float,
        default=0.0001,
        help="Minimum detector probability decrease to accept a rewrite (default: 0.0001).",
    )
    p_human.add_argument(
        "--allow-no-improve",
        action="store_true",
        help="Accept guard-passing candidates that do not worsen the score (default: require strict improvement).",
    )
    p_human.add_argument(
        "--rewriter-timeout",
        type=float,
        default=180.0,
        help="Timeout in seconds per rewriter call (default: 180).",
    )
    p_human.add_argument(
        "--instructions",
        default="",
        help="Extra instructions appended to the rewriter payload.",
    )
    p_human.add_argument("--out", default=None, metavar="PATH", help="Write final text to PATH.")
    p_human.add_argument(
        "--json",
        action="store_true",
        help="Emit machine-readable JSON (includes original, final_text, passes).",
    )
    p_human.add_argument(
        "--fail-on-ai",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Exit 1 if final text is still at/above threshold (default: enabled).",
    )
    p_human.set_defaults(func=cmd_humanize)

    # formats
    p_formats = sub.add_parser("formats", help="List supported file-format extractors.")
    p_formats.set_defaults(func=cmd_formats)

    # backends
    p_backends = sub.add_parser("backends", help="List registered detector backends.")
    p_backends.set_defaults(func=cmd_backends)

    # setup
    p_setup = sub.add_parser(
        "setup",
        help="Download optional semantic guard files or check caches.",
        description=(
            "By default downloads the optional MiniLM semantic guard model (~23 MB). "
            "Use --check to inspect detector/semantic caches."
        ),
    )
    p_setup.add_argument(
        "--semantic",
        action="store_true",
        help="Download the optional MiniLM semantic guard files.",
    )
    p_setup.add_argument(
        "--check",
        action="store_true",
        help="Only report cache status (exit 1 if detector artifacts are missing).",
    )
    p_setup.set_defaults(func=cmd_setup)

    # export-model
    p_export = sub.add_parser(
        "export-model",
        help="Export desklib/ai-text-detector-v1.01 to ONNX (needs [export] extra).",
        description=(
            "Download the MIT-licensed desklib detector from Hugging Face and export "
            "ONNX variants into the cache (requires `uv sync --extra export`)."
        ),
    )
    p_export.add_argument(
        "--variants",
        nargs="+",
        choices=["fp16", "int8", "fp32"],
        default=["fp16", "int8"],
        help="ONNX variants to export (default: fp16 int8).",
    )
    p_export.add_argument("--no-verify", action="store_true", help="Skip PyTorch parity checks.")
    p_export.add_argument("--cache-dir", default=None, metavar="PATH", help="Output cache directory.")
    p_export.set_defaults(func=cmd_export_model)

    return parser


def main(argv: list[str] | None = None) -> int:
    raw = list(sys.argv[1:] if argv is None else argv)
    if raw and raw[0] in SUBCOMMANDS:
        pass
    elif raw and raw[0] in {"-h", "--help", "-V", "--version"}:
        pass
    else:
        raw = ["check", *raw]

    parser = build_parser()
    try:
        args = parser.parse_args(raw)
    except SystemExit as exc:
        return int(exc.code) if isinstance(exc.code, int) else 2
    if not getattr(args, "command", None):
        parser.print_help()
        return 2
    try:
        return int(args.func(args))
    except BrokenPipeError:
        try:
            sys.stdout.close()
        except Exception:
            pass
        return 0
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
