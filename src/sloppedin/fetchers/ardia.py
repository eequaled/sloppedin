"""Ardia browser adapter for reading LinkedIn posts and other pages.

Uses the user's running Ardia browser through its read-only ``browse script``
CLI. Ardia is optional: if it is not installed, sloppedin reports a helpful
fallback instead of failing as a hard dependency.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from typing import Any

from sloppedin.fetchers import (
    FetcherError,
    FetchedDocument,
    FetcherUnavailable,
    validate_url,
)

_HEADER_RE = re.compile(r"<<<UNTRUSTED_PAGE_CONTENT[^>]*>>>[^\n]*\n")
_END_RE = re.compile(r"<<<END_UNTRUSTED_PAGE_CONTENT[^>]*>>>")


def _build_script(url: str, max_chars: int) -> str:
    """Build a read-only Ardia script that extracts the main post body."""
    url_json = json.dumps(url)
    limit = max(1000, min(int(max_chars), 50000))
    return f"""
return await withTab({url_json}, async p => {{
  await p.wait(2500);
  try {{
    await p.evaluate(() => {{
      const box = document.querySelector('main [data-testid="expandable-text-box"]');
      if (box) {{
        const p = box.closest('p') || box.parentElement;
        const buttons = p ? Array.from(p.querySelectorAll('button')) : [];
        const more = buttons.find(b => /see more|more|…|\\.\\.\\./i.test(b.innerText || ''));
        if (more) {{ more.click(); return true; }}
      }}
      const legacy = document.querySelector('button.feed-shared-inline-show-more-text__button, .feed-shared-inline-show-more-text button');
      if (legacy) {{ legacy.click(); return true; }}
      return false;
    }});
  }} catch (e) {{}}
  await p.wait(350);
  return await p.evaluate(() => {{
    const pick = sel => document.querySelector(sel);
    const el = pick('main [data-testid="expandable-text-box"]')
      || pick('.feed-shared-update-v2__description')
      || pick('.update-components-text')
      || pick('.feed-shared-inline-show-more-text');
    let text = el ? (el.innerText || el.textContent || '').trim() : '';
    if (!text) {{
      const main = pick('article') || pick('main');
      if (main) {{
        text = (main.innerText || '').trim();
        const feedIdx = text.indexOf('Feed post');
        if (feedIdx >= 0) text = text.slice(feedIdx + 'Feed post'.length).trim();
        const cutMarkers = ['Most relevant', 'Load more comments', 'Comment as'];
        let cut = text.length;
        for (const marker of cutMarkers) {{
          const i = text.indexOf(marker);
          if (i >= 0) cut = Math.min(cut, i);
        }}
        text = text.slice(0, cut).trim();
      }}
    }}
    return {{
      url: location.href,
      title: document.title || '',
      text: text.slice(0, {limit})
    }};
  }});
}});
""".strip()


def parse_ardia_output(stdout: str) -> dict[str, Any]:
    """Strip Ardia's untrusted-page wrapper and JSON-decode the returned value."""
    raw = stdout.strip()
    if not raw:
        raise FetcherError("Ardia returned empty output")

    header = _HEADER_RE.search(raw)
    if header:
        body = raw[header.end() :]
        end = _END_RE.search(body)
        if end:
            body = body[: end.start()]
        body = body.strip()
    else:
        body = raw

    # Tolerate a fenced JSON payload if Ardia wraps it.
    if body.startswith("```"):
        body = re.sub(r"^```[a-zA-Z0-9_-]*\s*", "", body)
        body = re.sub(r"\s*```$", "", body).strip()

    try:
        payload = json.loads(body)
    except json.JSONDecodeError as exc:
        raise FetcherError(
            "Could not parse Ardia output as JSON. Make sure `ardia` is the Ardia CLI "
            f"and is up to date. ({exc})"
        ) from exc

    if not isinstance(payload, dict):
        raise FetcherError("Ardia returned an unexpected payload (expected an object)")
    return payload


class ArdiaFetcher:
    """Fetch a page through the optional `ardia` CLI."""

    name = "ardia"

    def __init__(self, binary: str | None = None) -> None:
        self.binary = binary or "ardia"

    def available(self) -> bool:
        return shutil.which(self.binary) is not None

    def fallback_message(self, url: str) -> str:
        return (
            "Cannot fetch URL because Ardia is not available on PATH.\n"
            f"URL: {url}\n\n"
            "sloppedin never hard-depends on Ardia. Options:\n"
            "  1. Paste the text directly: sloppedin check \"<post text>\"\n"
            "  2. Save the text to a file: sloppedin check post.txt\n"
            "  3. Pipe the text to stdin: pbpaste | sloppedin check\n"
            "  4. Install/start Ardia with browser access, then retry."
        )

    def fetch(
        self,
        url: str,
        *,
        max_chars: int = 50000,
        timeout: float = 90.0,
    ) -> FetchedDocument:
        cleaned = validate_url(url)
        if not self.available():
            raise FetcherUnavailable(self.fallback_message(cleaned))

        script = _build_script(cleaned, max_chars)
        cmd = [self.binary, "browse", "script", "--close", "-e", script]
        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=timeout,
                check=False,
            )
        except FileNotFoundError as exc:
            raise FetcherUnavailable(self.fallback_message(cleaned)) from exc
        except subprocess.TimeoutExpired as exc:
            raise FetcherError(
                f"Ardia timed out after {timeout:.0f}s while reading {cleaned}.\n"
                "Check that the browser is responsive, or paste the text instead."
            ) from exc
        except OSError as exc:
            raise FetcherError(f"Could not run Ardia: {exc}") from exc

        if proc.returncode != 0:
            stderr = (proc.stderr or "").strip()
            stdout = (proc.stdout or "").strip()
            detail = stderr or stdout or "no error detail"
            if proc.returncode == 2:
                detail = (
                    "Ardia is not running or unreachable (exit 2). "
                    "Start/open Ardia and retry.\n" + detail
                )
            raise FetcherError(
                f"Ardia could not read {cleaned} (exit {proc.returncode}).\n{detail[:800]}"
            )

        payload = parse_ardia_output(proc.stdout or "")
        text = str(payload.get("text") or "").strip()
        if not text:
            raise FetcherError(
                f"Ardia opened {cleaned} but found no post/page text. "
                "The post may be private, deleted, or structured differently; paste the text instead."
            )

        resolved = str(payload.get("url") or cleaned)
        title = str(payload.get("title") or "")
        return FetchedDocument(
            url=cleaned,
            resolved_url=resolved,
            title=title,
            text=text,
            via="ardia",
        )
