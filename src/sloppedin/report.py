"""Report serialization and terminal rendering."""

from __future__ import annotations

from rich.console import Console
from rich.markup import escape
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from sloppedin.detectors.base import DocumentReport

SCHEMA_VERSION = 1


def score_style(prob: float, threshold: float) -> str:
    if prob >= max(threshold, 0.75):
        return "bold red"
    if prob >= threshold:
        return "bold yellow"
    if prob >= threshold * 0.6:
        return "cyan"
    return "bold green"


def bar(prob: float, width: int = 20) -> str:
    filled = int(round(prob * width))
    return "█" * filled + "░" * (width - filled)


def verdict_label(prob: float, threshold: float) -> str:
    return "AI-GENERATED" if prob >= threshold else "HUMAN"


def report_to_dict(
    source: str,
    report: DocumentReport,
    elapsed_ms: float,
    *,
    fmt_name: str,
    kind: str = "text",
    backend: str = "desklib",
    variant: str = "fp16",
    fetcher: str | None = None,
    title: str | None = None,
) -> dict:
    payload = {
        "schema_version": SCHEMA_VERSION,
        "command": "check",
        "source": source,
        "kind": kind,
        "format": fmt_name,
        "backend": backend,
        "variant": variant,
        "fetcher": fetcher,
        "overall_probability": round(report.overall_probability, 4),
        "verdict": "ai" if report.is_ai else "human",
        "threshold": report.threshold,
        "total_words": report.total_words,
        "total_tokens": report.total_tokens,
        "window_count": report.window_count,
        "inference_ms": round(elapsed_ms, 1),
        "paragraphs": [
            {
                "index": cs.chunk.index,
                "lines": [cs.chunk.start_line, cs.chunk.end_line],
                "words": cs.chunk.word_count,
                "tokens": cs.chunk.token_count,
                "probability": round(cs.probability, 4),
                "verdict": "ai" if cs.is_ai else "human",
                "preview": cs.chunk.text[:140],
            }
            for cs in report.chunks
        ],
    }
    if title is not None:
        payload["title"] = title
    return payload


def render_report(
    console: Console,
    source: str,
    report: DocumentReport,
    elapsed_ms: float,
    *,
    fmt_name: str,
    show_paragraphs: bool = True,
    flagged_only: bool = False,
) -> None:
    pct = report.overall_probability * 100
    style = score_style(report.overall_probability, report.threshold)
    verdict = verdict_label(report.overall_probability, report.threshold)

    header = Text()
    header.append(f"{verdict} ", style=style)
    header.append(f"({pct:.1f}% AI)  ", style=style)
    header.append(bar(report.overall_probability), style=style)
    header.append(
        f"\n{report.total_words} words · {report.total_tokens} tokens"
        f" · {report.window_count} window(s) · {fmt_name} · {elapsed_ms:.0f} ms",
        style="dim",
    )

    console.print(Panel(header, title=f"[bold]{escape(source)}[/bold]", expand=False))

    if not show_paragraphs or not report.chunks:
        return

    rows = [cs for cs in report.chunks if (cs.is_ai if flagged_only else True)]
    if not rows:
        console.print("[green]No paragraphs exceeded the AI threshold.[/green]")
        return

    table = Table(show_header=True, header_style="bold", box=None, pad_edge=False)
    table.add_column("#", justify="right", style="dim", width=3)
    table.add_column("Lines", justify="right", style="dim", width=7)
    table.add_column("AI %", justify="right", width=7)
    table.add_column("Meter", width=12)
    table.add_column("Preview", overflow="fold")

    for cs in rows:
        p_style = score_style(cs.probability, report.threshold)
        line_range = (
            f"L{cs.chunk.start_line}"
            if cs.chunk.start_line == cs.chunk.end_line
            else f"L{cs.chunk.start_line}-{cs.chunk.end_line}"
        )
        preview = cs.chunk.text
        if len(preview) > 100:
            preview = preview[:97].rstrip() + "..."
        table.add_row(
            str(cs.chunk.index),
            line_range,
            Text(f"{cs.probability * 100:5.1f}%", style=p_style),
            Text(bar(cs.probability, width=10), style=p_style),
            Text(preview),
        )

    console.print(table)


def render_guard_report(console: Console, original: str, candidate: str, report) -> None:
    """Render a fidelity GuardReport for humans."""
    from sloppedin.fidelity import GuardReport  # avoid import cycle at module import

    assert isinstance(report, GuardReport)
    verdict = "PASS" if report.passed else "FAIL"
    style = "bold green" if report.passed else "bold red"

    metrics = report.metrics
    header = Text()
    header.append(f"FIDELITY GUARD: {verdict}\n", style=style)
    header.append(
        "words: "
        f"{metrics.get('word_count_original', 0)} -> {metrics.get('word_count_candidate', 0)}"
        f" (ratio {metrics.get('length_ratio', 0):.2f})",
        style="dim",
    )
    sem = report.semantic or {}
    if sem.get("ran"):
        header.append(
            f"\ndoc similarity: {sem.get('doc_similarity', 0):.3f}"
            f" · sentence coverage: {sem.get('sentence_coverage', 0):.3f}",
            style="dim",
        )
    elif sem:
        header.append(f"\nsemantic guard: {sem.get('status', 'not run')}", style="dim")
    console.print(Panel(header, title="fidelity guard", expand=False))

    if not report.findings:
        console.print("[green]No fidelity findings.[/green]")
        return

    table = Table(show_header=True, header_style="bold", box=None, pad_edge=False)
    table.add_column("Severity", width=9)
    table.add_column("Code", width=20)
    table.add_column("Message", overflow="fold")
    for f in report.findings:
        sev_style = "bold red" if f.severity == "critical" else "yellow"
        table.add_row(Text(f.severity, style=sev_style), f.code, f.message)
    console.print(table)
