"""Fidelity guard: deterministic fact checks plus optional semantic drift check.

Checked against the original text before any rewrite is accepted:
numbers/units, dates, URLs/emails/handles/hashtags, direct quotes, code and
technical identifiers, acronyms, proper nouns, key-term retention, negation,
certainty/quantity strength, length ratio, and optional MiniLM semantic
similarity/coverage.

The deterministic checks are intentionally conservative. Any critical finding
rejects the candidate; warnings are informational. This is a drift detector,
not a formal proof of entailment.
"""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from dataclasses import asdict, dataclass, field
from typing import Any

from sloppedin.config import semantic_model_installed
from sloppedin.semantic import (
    SemanticUnavailableError,
    compute_semantic_metrics,
    load_semantic_embedder,
)

# ---------------------------------------------------------------------------
# Dataclasses


@dataclass(frozen=True)
class Finding:
    code: str
    severity: str  # "critical" | "warning"
    message: str
    evidence: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class GuardConfig:
    min_length_ratio: float = 0.6
    max_length_ratio: float = 1.4
    min_key_term_retention: float = 0.70
    min_semantic_similarity: float = 0.60
    min_sentence_coverage: float = 0.45


@dataclass
class GuardReport:
    passed: bool
    findings: list[Finding]
    metrics: dict[str, Any] = field(default_factory=dict)
    semantic: dict[str, Any] | None = None

    @property
    def critical(self) -> list[Finding]:
        return [f for f in self.findings if f.severity == "critical"]

    @property
    def warnings(self) -> list[Finding]:
        return [f for f in self.findings if f.severity == "warning"]

    def to_dict(self) -> dict:
        return {
            "passed": self.passed,
            "findings": [f.to_dict() for f in self.findings],
            "critical": [f.to_dict() for f in self.critical],
            "warnings": [f.to_dict() for f in self.warnings],
            "metrics": self.metrics,
            "semantic": self.semantic,
        }


# ---------------------------------------------------------------------------
# Text normalization helpers


def _norm_quotes(text: str) -> str:
    return (
        text.replace("\u2019", "'")
        .replace("\u2018", "'")
        .replace("\u201c", '"')
        .replace("\u201d", '"')
        .replace("\u2013", "-")
        .replace("\u2014", "-")
        .replace("\u2212", "-")
        .replace("\u00a0", " ")
    )


def _normalize_space(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def _word_count(text: str) -> int:
    return len(text.split())


# ---------------------------------------------------------------------------
# Numbers and units

_UNIT_ALIASES = {
    "s": "s",
    "sec": "s",
    "secs": "s",
    "second": "s",
    "seconds": "s",
    "min": "min",
    "mins": "min",
    "minute": "min",
    "minutes": "min",
    "h": "h",
    "hr": "h",
    "hrs": "h",
    "hour": "h",
    "hours": "h",
    "ms": "ms",
    "millisecond": "ms",
    "milliseconds": "ms",
    "g": "g",
    "gram": "g",
    "grams": "g",
    "kg": "kg",
    "kilogram": "kg",
    "kilograms": "kg",
    "mg": "mg",
    "km": "km",
    "kilometer": "km",
    "kilometers": "km",
    "kilometre": "km",
    "kilometres": "km",
    "m": "m",
    "meter": "m",
    "meters": "m",
    "metre": "m",
    "metres": "m",
    "cm": "cm",
    "mm": "mm",
    "kb": "kb",
    "kilobyte": "kb",
    "kilobytes": "kb",
    "mb": "mb",
    "megabyte": "mb",
    "megabytes": "mb",
    "gb": "gb",
    "gigabyte": "gb",
    "gigabytes": "gb",
    "tb": "tb",
    "terabyte": "tb",
    "terabytes": "tb",
    "kib": "kib",
    "mib": "mib",
    "gib": "gib",
    "px": "px",
    "hz": "hz",
    "khz": "khz",
    "mhz": "mhz",
    "ghz": "ghz",
    "w": "w",
    "kw": "kw",
    "v": "v",
    "a": "a",
    "°c": "°c",
    "°f": "°f",
}
_UNIT_PATTERN = "|".join(
    re.escape(u) for u in sorted(_UNIT_ALIASES, key=len, reverse=True)
)
_NUMBER_TOKEN_RE = re.compile(
    r"(?<![\w])"
    r"(?P<cur>[$€£¥])?\s?"
    r"(?P<num>"
    r"\d{4}[-/]\d{1,2}[-/]\d{1,2}"
    r"|\d{1,2}[-/]\d{1,2}[-/]\d{2,4}"
    r"|\d+(?:[.,]\d+)*(?:\s?[-–—]\s?\d+(?:[.,]\d+)*)?"
    r")"
    r"(?P<suffix>\+|%|st|nd|rd|th)?"
    r"(?:\s?(?P<unit>°[cCfF]|" + _UNIT_PATTERN + r")\b)?"
    r"(?![\w])",
    re.IGNORECASE,
)


def extract_numbers(text: str) -> Counter:
    """Return normalized number+unit tokens as a multiset."""
    text = _norm_quotes(text)
    out: Counter = Counter()
    for m in _NUMBER_TOKEN_RE.finditer(text):
        currency = m.group("cur") or ""
        num = re.sub(r"\s+", "", m.group("num")).lower()
        suffix = (m.group("suffix") or "").lower()
        unit = (m.group("unit") or "").lower()
        unit = _UNIT_ALIASES.get(unit, unit)
        out[f"{currency}{num}{suffix}{unit}"] += 1
    return out


# ---------------------------------------------------------------------------
# Dates

_MONTH_WORDS = {
    "january",
    "february",
    "march",
    "april",
    "may",
    "june",
    "july",
    "august",
    "september",
    "october",
    "november",
    "december",
    "jan",
    "feb",
    "mar",
    "apr",
    "jun",
    "jul",
    "aug",
    "sep",
    "sept",
    "oct",
    "nov",
    "dec",
}
_WEEKDAY_WORDS = {
    "monday",
    "tuesday",
    "wednesday",
    "thursday",
    "friday",
    "saturday",
    "sunday",
    "mon",
    "tue",
    "tues",
    "wed",
    "thu",
    "thur",
    "thurs",
    "fri",
    "sat",
    "sun",
}
_DATE_WORD_RE = re.compile(
    r"\b("
    + "|".join(
        sorted(
            [
                "January",
                "February",
                "March",
                "April",
                "May",
                "June",
                "July",
                "August",
                "September",
                "October",
                "November",
                "December",
                "Jan",
                "Feb",
                "Mar",
                "Apr",
                "Jun",
                "Jul",
                "Aug",
                "Sep",
                "Sept",
                "Oct",
                "Nov",
                "Dec",
                "Monday",
                "Tuesday",
                "Wednesday",
                "Thursday",
                "Friday",
                "Saturday",
                "Sunday",
                "Mon",
                "Tue",
                "Tues",
                "Wed",
                "Thu",
                "Thur",
                "Thurs",
                "Fri",
                "Sat",
                "Sun",
            ],
            key=len,
            reverse=True,
        )
    )
    + r")\b"
)


def extract_dates(text: str) -> Counter:
    return Counter(m.group(1).lower() for m in _DATE_WORD_RE.finditer(text))


# ---------------------------------------------------------------------------
# URLs, emails, handles, hashtags, quotes

_URL_RE = re.compile(r"""https?://[^\s<>"'`]+""", re.IGNORECASE)
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_HANDLE_RE = re.compile(r"(?<![\w@])@[A-Za-z0-9_]{2,}")
_HASHTAG_RE = re.compile(r"(?<![\w#])#[A-Za-z][A-Za-z0-9_]+")

_QUOTE_RE = re.compile(
    r'"([^"\n]{1,500})"|“([^“”\n]{1,500})”|‘([^‘’\n]{1,500})’'
)


def _strip_trailing_url_punctuation(token: str) -> str:
    return token.rstrip(".,;:!?)]}")


def extract_urls(text: str) -> list[str]:
    return sorted({_strip_trailing_url_punctuation(m.group(0)) for m in _URL_RE.finditer(text)})


def extract_emails(text: str) -> list[str]:
    return sorted({m.group(0).lower() for m in _EMAIL_RE.finditer(text)})


def extract_handles(text: str) -> list[str]:
    return sorted({m.group(0) for m in _HANDLE_RE.finditer(text)})


def extract_hashtags(text: str) -> list[str]:
    return sorted({m.group(0) for m in _HASHTAG_RE.finditer(text)})


def extract_quotes(text: str) -> list[str]:
    quotes: list[str] = []
    for m in _QUOTE_RE.finditer(text):
        inner = next((g for g in m.groups() if g is not None), "")
        if inner.strip():
            quotes.append(inner)
    return quotes


# ---------------------------------------------------------------------------
# Code, identifiers, acronyms


def _token_is_protected(tok: str) -> bool:
    if len(tok) >= 2 and tok.isupper() and any(ch.isalpha() for ch in tok):
        return True
    if any(ch.isupper() for ch in tok[1:]) and tok[0].isupper():
        return True
    if re.search(r"[a-z][A-Z]", tok):
        return True
    if any(ch.isdigit() for ch in tok) and any(ch.isalpha() for ch in tok):
        return True
    return False


_CODE_SPAN_RE = re.compile(r"`([^`\n]+)`")
_CLI_FLAG_RE = re.compile(r"(?<![\w-])--[A-Za-z][\w-]*")
_SNAKE_RE = re.compile(r"\b[A-Za-z][A-Za-z0-9]*(?:_[A-Za-z0-9]+)+\b")
_CAMEL_RE = re.compile(r"\b[a-z]+(?:[A-Z][A-Za-z0-9]*)+\b")
_VERSION_RE = re.compile(r"\bv\d+(?:\.\d+)+\b")
_DOTTED_RE = re.compile(r"\b[A-Za-z_][\w-]*(?:\.[A-Za-z_][\w-]*)+\b")
_PATH_RE = re.compile(
    r"(?<![\w])(?:~|\.{1,2})?/[A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+)*"
    r"|\b[\w.-]+/[\w.-]+\.[A-Za-z0-9]{1,8}\b"
)
_ACRONYM_RE = re.compile(
    r"\b(?:[A-Z]{2,}[A-Z0-9]*|[A-Z][a-z]+[A-Z][A-Za-z0-9]*|[A-Za-z]+\d+[A-Za-z0-9]*)\b"
)


def _masked_text(text: str, *, keep_code: bool = False) -> str:
    patterns: list[re.Pattern[str]] = [_URL_RE, _EMAIL_RE, _HANDLE_RE, _HASHTAG_RE, _QUOTE_RE]
    if not keep_code:
        patterns.append(_CODE_SPAN_RE)
    masked = list(text)
    for pattern in patterns:
        for m in pattern.finditer(text):
            for i in range(m.start(), min(m.end(), len(masked))):
                if masked[i] != "\n":
                    masked[i] = " "
    return "".join(masked)


def extract_technical(text: str) -> Counter:
    """Code spans, CLI flags, identifiers, paths, versions, acronyms."""
    out: Counter = Counter()
    for m in _CODE_SPAN_RE.finditer(text):
        out["`" + m.group(1).strip() + "`"] += 1
    # Ignore tokens inside URLs, emails, handles, hashtags, quotes and code spans;
    # those spans have their own checks (quotes must match verbatim).
    cleaned = _masked_text(text)
    for m in _CLI_FLAG_RE.finditer(cleaned):
        out[m.group(0)] += 1
    for m in _SNAKE_RE.finditer(cleaned):
        out[m.group(0)] += 1
    for m in _CAMEL_RE.finditer(cleaned):
        out[m.group(0)] += 1
    for m in _VERSION_RE.finditer(cleaned):
        out[m.group(0)] += 1
    for m in _DOTTED_RE.finditer(cleaned):
        tok = m.group(0)
        if tok.lower() not in {"e.g", "i.e", "etc"}:
            out[tok] += 1
    for m in _PATH_RE.finditer(cleaned):
        out[m.group(0)] += 1
    for m in _ACRONYM_RE.finditer(cleaned):
        tok = m.group(0)
        # Pure numbers like 2026 (no letters) are not acronyms.
        if not any(ch.isalpha() for ch in tok):
            continue
        if tok.lower() in {"i.e", "e.g"}:
            continue
        out[tok] += 1
    return out


# ---------------------------------------------------------------------------
# Proper nouns

_COMMON_SENTENCE_WORDS = {
    "i", "i'm", "i've", "i'll", "i'd", "the", "a", "an", "this", "that",
    "these", "those", "there", "their", "they", "them", "then", "than",
    "there's", "that's", "this's", "we", "our", "ours", "us", "you", "your",
    "yours", "he", "him", "his", "she", "her", "hers", "it", "its", "it's",
    "and", "but", "or", "nor", "so", "yet", "for", "as", "at", "by", "in",
    "of", "on", "to", "with", "from", "into", "onto", "upon", "over", "under",
    "about", "above", "after", "before", "during", "since", "until", "while",
    "when", "where", "which", "who", "whom", "whose", "why", "how", "what",
    "whether", "if", "because", "although", "though", "whereas", "unless",
    "also", "still", "even", "just", "only", "very", "really", "actually",
    "honestly", "frankly", "basically", "simply", "truly", "here", "now",
    "today", "tomorrow", "yesterday", "recently", "earlier", "later", "soon",
    "already", "again", "once", "twice", "never", "always", "often",
    "sometimes", "usually", "generally", "typically", "probably", "possibly",
    "perhaps", "maybe", "certainly", "clearly", "obviously", "apparently",
    "likely", "unlikely", "almost", "nearly", "roughly", "approximately",
    "exactly", "especially", "particularly", "specifically", "mainly",
    "mostly", "partly", "fully", "entirely", "completely", "totally",
    "absolutely", "definitely", "surely", "however", "therefore", "thus",
    "hence", "furthermore", "moreover", "additionally", "meanwhile",
    "overall", "ultimately", "finally", "first", "second", "third", "next",
    "instead", "rather", "despite", "not", "no", "yes", "all", "any", "some",
    "many", "most", "more", "less", "few", "each", "every", "both", "either",
    "neither", "one", "two", "three", "four", "five", "six", "seven", "eight",
    "nine", "ten", "look", "looking", "forward", "thrilled", "excited",
    "happy", "proud", "glad", "grateful", "pleased", "delighted", "sorry",
    "thanks", "thank", "please", "hello", "hi", "dear", "best", "regards",
    "sincerely", "great", "good", "new", "big", "small", "high", "low",
    "let", "let's", "let us", "can", "could", "may", "might", "must",
    "shall", "should", "will", "would", "do", "does", "did", "have", "has",
    "had", "am", "is", "are", "was", "were", "be", "been", "being", "get",
    "got", "make", "made", "go", "going", "went", "come", "came", "see",
    "saw", "seen", "say", "said", "know", "knew", "think", "thought",
    "want", "wanted", "need", "needed", "use", "used", "find", "found",
    "give", "gave", "take", "took", "feel", "felt", "try", "tried", "keep",
    "kept", "work", "worked", "call", "called", "ask", "asked", "seem",
    "seems", "seemed", "help", "helped", "show", "showed", "shown", "write",
    "wrote", "written", "read", "build", "built", "start", "started",
    "stop", "stopped", "open", "opened", "close", "closed", "run", "ran",
    "learn", "learned", "change", "changed", "move", "moved", "live",
    "lived", "believe", "believed", "understand", "understood", "become",
    "became", "leave", "left", "put", "set", "add", "added", "provide",
    "provided", "follow", "followed", "create", "created", "speak", "spoke",
    "allow", "allowed", "lead", "led", "grow", "grew", "lose", "lost",
    "include", "included", "continue", "continued", "remain", "remained",
    "suggest", "suggested", "require", "required", "report", "reported",
    "decide", "decided", "pull", "pushed", "share", "shared", "join",
    "joined", "announce", "announced", "achieve", "achieved", "deliver",
    "delivered", "leverage", "drive", "foster", "connect", "grow",
}
# Note: domain/academic nouns (Artificial, Intelligence, Science, University,
# State, Engineer, ...) are intentionally NOT in the stoplist: when capitalized
# mid-sentence they are treated as proper-name tokens and protected.

_PROPER_STOP = _COMMON_SENTENCE_WORDS | _MONTH_WORDS | _WEEKDAY_WORDS | {
    "alhamdulillah",  # common sentence opener; key-term check still covers it
}


def _is_sentence_start(text: str, start: int) -> bool:
    prefix = text[:start]
    # Line start, optionally after markdown bullet / numbered-list marker / heading marker.
    line_prefix = prefix.rsplit("\n", 1)[-1].strip()
    line_prefix_wo_markers = re.sub(r"^(?:[-*+•]|\d+[.)]|#{1,6})\s*$", "", line_prefix)
    if not line_prefix_wo_markers:
        if not line_prefix:
            return True
        if re.fullmatch(r"(?:[-*+•]|\d+[.)]|#{1,6})", line_prefix):
            return True
    stripped = prefix.rstrip()
    if not stripped:
        return True
    last = stripped[-1]
    if last in ".!?:\n":
        return True
    # Closing quote directly after sentence punctuation: ." / ?"
    if last in {'"', "'", "”", "’"}:
        before = stripped[:-1].rstrip()
        if before and before[-1] in ".!?":
            return True
    return False


_TOKEN_RE = re.compile(r"[^\W\d_][\w'’.-]*", re.UNICODE)


def extract_proper_nouns(text: str) -> Counter:
    """Heuristic named-entity tokens: capitalized words mid-sentence."""
    # Mask spans already handled by stricter checks.
    masked = list(text)
    spans: list[tuple[int, int]] = []
    for pattern in (_URL_RE, _EMAIL_RE, _CODE_SPAN_RE, _QUOTE_RE, _HASHTAG_RE, _HANDLE_RE):
        for m in pattern.finditer(text):
            spans.append((m.start(), m.end()))
    for start, end in spans:
        for i in range(start, min(end, len(masked))):
            if masked[i] != "\n":
                masked[i] = " "
    cleaned = "".join(masked)

    out: Counter = Counter()
    for m in _TOKEN_RE.finditer(cleaned):
        tok = m.group(0).strip("'’.-")
        if len(tok) < 2:
            continue
        start_pos = m.start()
        if not tok[0].isupper():
            # Catch names with an elided article/prefix such as d'Informatique.
            prefix_match = re.fullmatch(r"[dDlLoO]['’]([A-ZÀ-Þ].*)", tok)
            if not prefix_match:
                continue
            tok = prefix_match.group(1)
            start_pos = m.start() + len(m.group(0)) - len(tok)
        if tok.startswith("#") or tok.startswith("@"):
            continue
        # Skip acronyms / camelCase / tech tokens (handled separately).
        if _token_is_protected(tok):
            continue
        if _ACRONYM_RE.fullmatch(tok) or _DOTTED_RE.fullmatch(tok):
            continue
        if any(ch.isdigit() for ch in tok):
            continue
        base = re.sub(r"['’]s$", "", tok).lower()
        if base in _PROPER_STOP:
            continue
        if _is_sentence_start(cleaned, start_pos):
            continue
        out[tok] += 1
    return out


# ---------------------------------------------------------------------------
# Key content-term retention

_STOPWORDS = {
    "a", "about", "above", "after", "again", "against", "all", "also", "am",
    "an", "and", "any", "are", "aren't", "as", "at", "be", "because", "been",
    "before", "being", "below", "between", "both", "but", "by", "can",
    "can't", "cannot", "could", "couldn't", "did", "didn't", "do", "does",
    "doesn't", "doing", "don't", "down", "during", "each", "even", "few",
    "for", "from", "further", "had", "hadn't", "has", "hasn't", "have",
    "haven't", "having", "he", "her", "here", "hers", "herself", "him",
    "himself", "his", "how", "however", "i", "i'd", "i'll", "i'm", "i've",
    "if", "in", "into", "is", "isn't", "it", "it's", "its", "itself", "just",
    "me", "more", "most", "my", "myself", "no", "nor", "not", "now", "of",
    "off", "on", "once", "only", "or", "other", "our", "ours", "ourselves",
    "out", "over", "own", "same", "she", "should", "shouldn't", "so", "some",
    "such", "than", "that", "the", "their", "theirs", "them", "themselves",
    "then", "there", "these", "they", "this", "those", "through", "to",
    "too", "under", "until", "up", "very", "was", "wasn't", "we", "were",
    "weren't", "what", "when", "where", "which", "while", "who", "whom",
    "why", "will", "with", "won't", "would", "wouldn't", "you", "your",
    "yours", "yourself", "yourselves", "actually", "basically", "really",
    "simply", "truly", "quite", "rather", "still", "already", "always",
    "never", "often", "sometimes", "usually", "maybe", "perhaps", "possibly",
    "probably", "likely", "might", "may", "must", "shall", "get", "got",
    "make", "made", "many", "much", "less", "least", "first", "second",
    "third", "new", "old", "good", "bad", "great", "big", "small", "high",
    "low", "one", "two", "three", "four", "five", "six", "seven", "eight",
    "nine", "ten", "etc", "via", "per", "let", "let's", "us", "thank",
    "thanks", "please", "today", "tomorrow", "yesterday",
}


def _stem(word: str) -> str:
    w = word.lower().strip("'’")
    if len(w) > 4 and w.endswith("ies"):
        w = w[:-3] + "y"
    elif len(w) > 5 and w.endswith("ing"):
        w = w[:-3]
    elif len(w) > 4 and w.endswith("ed"):
        w = w[:-2]
    elif len(w) > 4 and w.endswith("es"):
        w = w[:-2]
    elif len(w) > 3 and w.endswith("s") and not w.endswith("ss"):
        w = w[:-1]
    elif len(w) > 5 and w.endswith("ly"):
        w = w[:-2]
    elif len(w) > 6 and w.endswith("ment"):
        w = w[:-4]
    return w


_WORD_RE = re.compile(r"[A-Za-z][A-Za-z'’_-]*")


def _content_terms(text: str) -> set[str]:
    terms: set[str] = set()
    for m in _WORD_RE.finditer(text):
        raw = m.group(0).strip("'’_-")
        low = raw.lower()
        if len(low) < 4 or low in _STOPWORDS:
            continue
        # Skip tokens that are only common verb forms/contractions.
        terms.add(low)
    return terms


def key_term_retention(original: str, candidate: str) -> tuple[float, list[str]]:
    orig = _content_terms(original)
    if not orig:
        return 1.0, []
    cand_stems = {_stem(m.group(0)) for m in _WORD_RE.finditer(candidate)}
    cand_lower = {m.group(0).lower() for m in _WORD_RE.finditer(candidate)}
    missing = sorted(
        term
        for term in orig
        if term not in cand_lower and _stem(term) not in cand_stems
    )
    retention = (len(orig) - len(missing)) / len(orig)
    return retention, missing


# ---------------------------------------------------------------------------
# Negation, certainty, quantity bounds

_NEGATION_RE = re.compile(
    r"\b(?:not|no|never|none|nobody|nothing|neither|nor|without|cannot|"
    r"can['’]?t|don['’]?t|doesn['’]?t|didn['’]?t|isn['’]?t|aren['’]?t|"
    r"wasn['’]?t|weren['’]?t|won['’]?t|wouldn['’]?t|shouldn['’]?t|"
    r"couldn['’]?t|mustn['’]?t|hasn['’]?t|haven['’]?t|hadn['’]?t|ain['’]?t)\b",
    re.IGNORECASE,
)
_RHETORICAL_NOT_RE = re.compile(
    r"\bnot\s+(?:just|only|merely|simply)\b", re.IGNORECASE
)

_HEDGE_GROUPS = {
    "possibility": re.compile(
        r"\b(?:may|might|could|can|possibly|perhaps|maybe)\b", re.IGNORECASE
    ),
    "probability": re.compile(
        r"\b(?:likely|unlikely|probably|presumably|apparently|"
        r"tends?\s+to|in\s+most\s+cases|usually|often|generally|typically|"
        r"seems?\s+to|appears?\s+to)\b",
        re.IGNORECASE,
    ),
    "absolute": re.compile(
        r"\b(?:always|every|all|must|required|only|exactly|guaranteed?|"
        r"will\s+not|no\s+way)\b",
        re.IGNORECASE,
    ),
}
_BOUND_PATTERNS = {
    "upper_bound": re.compile(
        r"\b(?:up\s+to|at\s+most|no\s+more\s+than|maximum(?:\s+of)?|max\.?|"
        r"less\s+than|fewer\s+than)\b|\b(?:under|below)\s+(?=\s*[$€£¥]?\d)",
        re.IGNORECASE,
    ),
    "lower_bound": re.compile(
        r"\b(?:at\s+least|minimum(?:\s+of)?|min\.?|more\s+than)\b|"
        r"\b(?:over|above)\s+(?=\s*[$€£¥]?\d)",
        re.IGNORECASE,
    ),
    "approximate": re.compile(
        r"\b(?:approximately|roughly|nearly|almost)\b|"
        r"\b(?:about|around|some)\s+(?=\s*[$€£¥]?\d)",
        re.IGNORECASE,
    ),
}


def extract_negations(text: str) -> int:
    cleaned = _RHETORICAL_NOT_RE.sub(" ", _norm_quotes(text))
    return len(_NEGATION_RE.findall(cleaned))


def extract_hedges(text: str) -> dict[str, bool]:
    return {name: bool(pattern.search(text)) for name, pattern in _HEDGE_GROUPS.items()}


def extract_bounds(text: str) -> set[str]:
    return {name for name, pattern in _BOUND_PATTERNS.items() if pattern.search(text)}


# ---------------------------------------------------------------------------
# Guard


def _add_missing(
    findings: list[Finding],
    *,
    code: str,
    label: str,
    original: Counter,
    candidate: Counter,
    added_code: str | None = None,
    added_label: str | None = None,
) -> None:
    missing = sorted((original - candidate).elements())
    if missing:
        shown = ", ".join(missing[:8])
        findings.append(
            Finding(
                code=code,
                severity="critical",
                message=f"Missing {label} from original: {shown}",
                evidence=shown[:200],
            )
        )
    if added_code:
        added = sorted((candidate - original).elements())
        if added:
            shown = ", ".join(added[:8])
            findings.append(
                Finding(
                    code=added_code,
                    severity="critical",
                    message=f"New {added_label or label} not in original: {shown}",
                    evidence=shown[:200],
                )
            )


def guard_text(
    original: str,
    candidate: str,
    *,
    config: GuardConfig | None = None,
    semantic_mode: str = "auto",
    embedder: Any | None = None,
) -> GuardReport:
    """Validate candidate against original. Raises only for required semantic errors."""
    cfg = config or GuardConfig()
    findings: list[Finding] = []

    if not candidate or not candidate.strip():
        findings.append(
            Finding("non_empty", "critical", "Candidate rewrite is empty or whitespace only.")
        )
        return GuardReport(passed=False, findings=findings, metrics={"word_count_original": _word_count(original), "word_count_candidate": 0, "length_ratio": 0.0})

    # Length ratio
    orig_words = _word_count(original)
    cand_words = _word_count(candidate)
    ratio = (cand_words / orig_words) if orig_words else (1.0 if not cand_words else 999.0)
    min_ratio = cfg.min_length_ratio if orig_words >= 4 else min(cfg.min_length_ratio, 0.5)
    if orig_words and ratio < min_ratio:
        findings.append(
            Finding(
                "length_ratio",
                "critical",
                f"Rewrite is too short (ratio {ratio:.2f}, minimum {min_ratio:.2f}); content may be dropped.",
                f"{orig_words} -> {cand_words} words",
            )
        )
    elif orig_words and ratio > cfg.max_length_ratio:
        findings.append(
            Finding(
                "length_ratio",
                "critical",
                f"Rewrite is too long (ratio {ratio:.2f}, maximum {cfg.max_length_ratio:.2f}); content may be padded.",
                f"{orig_words} -> {cand_words} words",
            )
        )

    orig_norm = _norm_quotes(original)
    cand_norm = _norm_quotes(candidate)

    # Numbers and units
    orig_numbers = extract_numbers(original)
    cand_numbers = extract_numbers(candidate)
    _add_missing(
        findings,
        code="number",
        label="numbers/units",
        original=orig_numbers,
        candidate=cand_numbers,
        added_code="number_added",
        added_label="numbers/units",
    )

    # Dates
    _add_missing(
        findings,
        code="date",
        label="dates",
        original=extract_dates(original),
        candidate=extract_dates(candidate),
        added_code="date_added",
        added_label="dates",
    )

    # URLs, emails, handles, hashtags
    for code, label, extractor, added, missing_severity in (
        ("url", "URLs", extract_urls, True, "critical"),
        ("email", "emails", extract_emails, True, "critical"),
        ("handle", "handles", extract_handles, True, "critical"),
        ("hashtag", "hashtags", extract_hashtags, False, "warning"),
    ):
        orig_set = extractor(original)
        cand_set = set(extractor(candidate))
        missing = sorted(set(orig_set) - cand_set)
        if missing:
            findings.append(
                Finding(code, missing_severity, f"Missing {label} from original: {', '.join(missing[:6])}", ", ".join(missing[:6])[:200])
            )
        if added:
            extra = sorted(cand_set - set(orig_set))
            if extra:
                findings.append(
                    Finding(f"{code}_added", "critical", f"New {label} not in original: {', '.join(extra[:6])}", ", ".join(extra[:6])[:200])
                )
        elif closed_hashtags := sorted(cand_set - set(orig_set)):
            findings.append(
                Finding("hashtag_added", "warning", f"New hashtags not in original: {', '.join(closed_hashtags[:6])}", ", ".join(closed_hashtags[:6])[:200])
            )

    # Direct quotes must appear verbatim inside the candidate.
    for quote in extract_quotes(original):
        if quote not in cand_norm and quote not in candidate:
            findings.append(
                Finding("quote", "critical", "Direct quote was changed or dropped.", quote[:120])
            )

    # Technical identifiers / acronyms
    orig_tech = extract_technical(original)
    cand_tech = extract_technical(candidate)
    missing_tech = sorted((orig_tech - cand_tech).elements())
    if missing_tech:
        findings.append(
            Finding(
                "code_identifier",
                "critical",
                f"Missing code/acronym/technical term from original: {', '.join(missing_tech[:8])}",
                ", ".join(missing_tech[:8])[:200],
            )
        )

    # Proper nouns (heuristic named entities)
    orig_proper = extract_proper_nouns(original)
    cand_proper = extract_proper_nouns(candidate)
    missing_proper = sorted((orig_proper - cand_proper).elements())
    if missing_proper:
        findings.append(
            Finding(
                "proper_noun",
                "critical",
                f"Missing proper noun/name from original: {', '.join(missing_proper[:8])}",
                ", ".join(missing_proper[:8])[:200],
            )
        )
    added_proper = sorted((cand_proper - orig_proper).elements())
    if added_proper:
        findings.append(
            Finding(
                "proper_noun_added",
                "critical",
                f"New proper noun/name not in original: {', '.join(added_proper[:8])}",
                ", ".join(added_proper[:8])[:200],
            )
        )

    # Key-term retention
    retention, missing_terms = key_term_retention(original, candidate)
    if retention < cfg.min_key_term_retention:
        findings.append(
            Finding(
                "key_terms",
                "critical",
                f"Key content-term retention {retention:.2f} is below {cfg.min_key_term_retention:.2f}.",
                ", ".join(missing_terms[:10])[:200],
            )
        )
    elif missing_terms and retention < 0.85:
        findings.append(
            Finding(
                "key_terms",
                "warning",
                f"Some content terms are not retained (retention {retention:.2f}).",
                ", ".join(missing_terms[:8])[:200],
            )
        )

    # Negation count
    orig_neg = extract_negations(original)
    cand_neg = extract_negations(candidate)
    if orig_neg != cand_neg:
        findings.append(
            Finding(
                "negation",
                "critical",
                f"Negation count changed ({orig_neg} -> {cand_neg}); polarity may have changed.",
                f"{orig_neg} -> {cand_neg}",
            )
        )

    # Hedges / certainty strength
    orig_hedges = extract_hedges(original)
    cand_hedges = extract_hedges(candidate)
    for group, present in orig_hedges.items():
        if present and not cand_hedges.get(group):
            findings.append(
                Finding(
                    "certainty_shift",
                    "critical",
                    f"Original {group} hedge/strength marker is missing; certainty may be overstated.",
                    group,
                )
            )
        elif not present and cand_hedges.get(group):
            findings.append(
                Finding(
                    "certainty_added",
                    "warning",
                    f"Candidate adds a {group} marker not present in the original.",
                    group,
                )
            )

    # Quantity bounds
    orig_bounds = extract_bounds(original)
    cand_bounds = extract_bounds(candidate)
    for bound in sorted(orig_bounds - cand_bounds):
        findings.append(
            Finding(
                "quantity_limit",
                "critical",
                f"Original {bound.replace('_', ' ')} marker is missing; quantity scope may have changed.",
                bound,
            )
        )
    for bound in sorted(cand_bounds - orig_bounds):
        findings.append(
            Finding(
                "quantity_limit_added",
                "warning",
                f"Candidate adds a {bound.replace('_', ' ')} marker not in the original.",
                bound,
            )
        )

    # Semantic guard
    semantic_info: dict[str, Any] | None = None
    if semantic_mode == "off":
        semantic_info = {"mode": "off", "ran": False, "status": "off"}
    else:
        if semantic_mode not in {"auto", "required"}:
            raise ValueError(f"Unknown semantic mode {semantic_mode!r}")
        active_embedder = embedder
        warning: str | None = None
        if active_embedder is None:
            try:
                active_embedder, warning = load_semantic_embedder(
                    required=(semantic_mode == "required")
                )
            except SemanticUnavailableError:
                raise
        if active_embedder is None:
            semantic_info = {
                "mode": semantic_mode,
                "ran": False,
                "status": "unavailable",
                "detail": warning,
            }
            findings.append(
                Finding(
                    "semantic_unavailable",
                    "warning",
                    "Semantic guard was not run (model not installed). "
                    "Deterministic checks still ran; run `sloppedin setup --semantic` to enable.",
                    (warning or "")[:200],
                )
            )
        else:
            sem_metrics = compute_semantic_metrics(active_embedder, original, candidate)
            semantic_info = {
                "mode": semantic_mode,
                "ran": True,
                "status": "ran",
                **sem_metrics,
            }
            if sem_metrics["doc_similarity"] < cfg.min_semantic_similarity:
                findings.append(
                    Finding(
                        "semantic_similarity",
                        "critical",
                        f"Document semantic similarity {sem_metrics['doc_similarity']:.3f} "
                        f"is below {cfg.min_semantic_similarity:.3f}; meaning may have drifted.",
                        f"doc_similarity={sem_metrics['doc_similarity']:.4f}",
                    )
                )
            for item in sem_metrics["worst_sentences"]:
                if item["coverage"] < cfg.min_sentence_coverage:
                    findings.append(
                        Finding(
                            "semantic_coverage",
                            "critical",
                            f"Sentence not covered by rewrite (coverage {item['coverage']:.3f} "
                            f"< {cfg.min_sentence_coverage:.3f}): {item['sentence'][:120]}",
                            item["sentence"][:160],
                        )
                    )

    metrics = {
        "word_count_original": orig_words,
        "word_count_candidate": cand_words,
        "length_ratio": round(ratio, 4),
        "key_term_retention": round(retention, 4),
        "missing_key_terms": missing_terms,
        "negations_original": orig_neg,
        "negations_candidate": cand_neg,
    }
    passed = not any(f.severity == "critical" for f in findings)
    return GuardReport(
        passed=passed,
        findings=findings,
        metrics=metrics,
        semantic=semantic_info,
    )


def guard_available_hint() -> str:
    return (
        "Semantic guard model installed"
        if semantic_model_installed()
        else "Semantic guard model not installed (optional)"
    )
