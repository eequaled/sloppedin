"""Unit tests for the deterministic fidelity guard."""

from __future__ import annotations

from sloppedin.fidelity import (
    GuardConfig,
    extract_numbers,
    extract_proper_nouns,
    extract_quotes,
    extract_technical,
    guard_text,
    key_term_retention,
)


def critical_codes(report):
    return {f.code for f in report.findings if f.severity == "critical"}


def warning_codes(report):
    return {f.code for f in report.findings if f.severity == "warning"}


def test_faithful_reorder_and_paraphrase_passes():
    original = "We fixed the login bug on Tuesday and added a regression test."
    candidate = "On Tuesday, we fixed the login bug and added a regression test."
    report = guard_text(original, candidate, semantic_mode="off")
    assert report.passed
    assert report.findings == []
    assert report.metrics["length_ratio"] == 1.0


def test_identical_text_passes():
    text = "The release adds 3 retry options for the client on March 5, 2026."
    report = guard_text(text, text, semantic_mode="off")
    assert report.passed
    assert report.findings == []


def test_missing_and_added_numbers_fail():
    original = "We shipped 3 releases in 2025."
    dropped = "We shipped a few releases last year."
    report = guard_text(original, dropped, semantic_mode="off")
    assert not report.passed
    assert "number" in critical_codes(report)
    missing = [f for f in report.findings if f.code == "number"][0]
    assert "3" in missing.evidence and "2025" in missing.evidence

    added = "We shipped 3 releases in 2025 and 2026."
    report = guard_text(original, added, semantic_mode="off")
    assert not report.passed
    assert "number_added" in critical_codes(report)
    assert "2026" in [f for f in report.findings if f.code == "number_added"][0].evidence


def test_units_and_ranges_normalized():
    original = "The export took 14 minutes and cut size to 2 GB for 20-25 users."
    same = "It took 14 min to get 2 gigabytes for 20-25 users."
    assert extract_numbers(original) == extract_numbers(same)
    report = guard_text(original, same, semantic_mode="off")
    assert not [f for f in report.findings if f.code.startswith("number")]


def test_date_words_must_be_preserved():
    original = "The deadline is March 5, 2026."
    candidate = "The deadline is soon."
    report = guard_text(original, candidate, semantic_mode="off")
    assert not report.passed
    assert "date" in critical_codes(report)
    assert any("march" in f.evidence for f in report.findings if f.code == "date")


def test_urls_emails_handles_and_hashtags():
    original = "Read https://example.com/docs and email ops@example.com, thanks @alice for #launch notes."
    dropped = "Read the docs and email the team, thanks for the launch notes."
    report = guard_text(original, dropped, semantic_mode="off")
    codes = critical_codes(report)
    assert {"url", "email", "handle"} <= codes
    assert "hashtag" in warning_codes(report)
    assert not report.passed

    added = (
        "Read https://example.com/docs and email ops@example.com, thanks @bob "
        "for #launch notes at https://other.example/x."
    )
    report = guard_text(original, added, semantic_mode="off")
    codes = critical_codes(report)
    assert {"url_added", "handle_added"} <= codes
    url_added = [f for f in report.findings if f.code == "url_added"][0]
    assert "https://other.example/x" in url_added.evidence


def test_new_email_is_critical():
    original = "Contact the support desk for an invite."
    candidate = "Contact support@example.com for an invite."
    report = guard_text(original, candidate, semantic_mode="off")
    assert "email_added" in critical_codes(report)


def test_direct_quotes_must_match_verbatim():
    original = 'She said "ship it today" and left.'
    candidate = 'She said "ship it soon" and left.'
    assert extract_quotes(original) == ["ship it today"]
    report = guard_text(original, candidate, semantic_mode="off")
    assert not report.passed
    assert "quote" in critical_codes(report)
    quote_finding = [f for f in report.findings if f.code == "quote"][0]
    assert "ship it today" in quote_finding.evidence


def test_curly_vs_straight_quotes_accepted():
    original = "She said \u201cship it today\u201d and left."
    candidate = 'She said "ship it today" and left.'
    report = guard_text(original, candidate, semantic_mode="off")
    assert report.passed


def test_code_spans_flags_and_identifiers():
    original = "Run `sloppedin check --json` on config.yaml before merging; use snake_case."
    dropped = "Run the checker before merging and use snake_case."
    report = guard_text(original, dropped, semantic_mode="off")
    assert not report.passed
    assert "code_identifier" in critical_codes(report)
    evidence = [f for f in report.findings if f.code == "code_identifier"][0].evidence
    assert "sloppedin check --json" in evidence
    assert "config.yaml" in evidence
    assert "--json" in evidence


def test_acronyms_are_protected():
    original = "We store backups at USTHB in Algiers."
    candidate = "We store backups in Algiers."
    assert "USTHB" in extract_technical(original)
    report = guard_text(original, candidate, semantic_mode="off")
    assert not report.passed
    assert any(
        f.code == "code_identifier" and "USTHB" in f.evidence for f in report.findings
    )


def test_proper_nouns_are_protected_and_not_invented():
    original = "Amina studied Computer Science at Stanford University in 2024."
    candidate = "Amina studied Computer Science there in 2024."
    assert {"Stanford", "University"} <= set(extract_proper_nouns(original))
    report = guard_text(original, candidate, semantic_mode="off")
    assert not report.passed
    proper = [f for f in report.findings if f.code == "proper_noun"][0]
    assert "Stanford" in proper.evidence and "University" in proper.evidence

    invented = "Amina studied Computer Science at Stanford University in Berlin in 2024."
    report = guard_text(original, invented, semantic_mode="off")
    added = [f for f in report.findings if f.code == "proper_noun_added"][0]
    assert "Berlin" in added.evidence


def test_elided_article_names_are_protected():
    original = "I studied at Ecole nationale Superieure d'Informatique (ESI)."
    proper = extract_proper_nouns(original)
    assert "Informatique" in proper
    report = guard_text(
        original,
        "I studied at a computing school in Algiers.",
        semantic_mode="off",
    )
    assert "proper_noun" in critical_codes(report)


def test_negation_change_fails():
    original = "The patch does not fix the crash."
    candidate = "The patch fixes the crash."
    report = guard_text(original, candidate, semantic_mode="off")
    assert not report.passed
    assert "negation" in critical_codes(report)


def test_hedge_strength_change_fails():
    original = "The result may change."
    candidate = "The result will change."
    report = guard_text(original, candidate, semantic_mode="off")
    assert not report.passed
    assert "certainty_shift" in critical_codes(report)


def test_quantity_limits_must_remain():
    original = "Up to 5 users can join the beta."
    candidate = "5 users can join the beta."
    report = guard_text(original, candidate, semantic_mode="off")
    assert not report.passed
    assert "quantity_limit" in critical_codes(report)
    assert any("upper bound" in f.message for f in report.findings)


def test_length_ratio_bounds():
    original = (
        "The team shipped a small update today after a long review of the "
        "billing changes and the login flow."
    )
    too_short = "The team shipped a small update today."
    report = guard_text(original, too_short, semantic_mode="off")
    assert "length_ratio" in critical_codes(report)

    too_long = original + " " + " ".join(["This sentence repeats extra padding words."] * 4)
    report = guard_text(original, too_long, semantic_mode="off")
    assert "length_ratio" in critical_codes(report)


def test_length_ratio_configurable():
    original = "The team shipped a small update today after a long review."
    shorter = "The team shipped a small update today."
    cfg = GuardConfig(min_length_ratio=0.5)
    report = guard_text(original, shorter, semantic_mode="off", config=cfg)
    assert "length_ratio" not in critical_codes(report)


def test_empty_candidate_fails():
    report = guard_text("Some original prose here.", "   ", semantic_mode="off")
    assert not report.passed
    assert critical_codes(report) == {"non_empty"}
    assert report.metrics["length_ratio"] == 0.0


def test_key_term_retention_failure():
    original = (
        "The migration copies customer invoices to the archive bucket every night."
    )
    candidate = (
        "The migration moves client receipts to the storage container each evening."
    )
    retention, missing = key_term_retention(original, candidate)
    assert retention < 0.7
    assert missing
    report = guard_text(original, candidate, semantic_mode="off")
    assert not report.passed
    assert "key_terms" in critical_codes(report)


def test_new_hashtag_is_a_warning_not_critical():
    original = "Read the release notes and the #launch notes today for details."
    candidate = "Read the release notes and the #launch and #extra notes today for details."
    report = guard_text(original, candidate, semantic_mode="off")
    assert report.passed
    assert "hashtag_added" in warning_codes(report)


def test_guard_config_thresholds_are_honoured():
    original = "The release adds 3 retry options for the client."
    candidate = "The release adds 3 retry options for the client."  # identical
    cfg = GuardConfig(min_key_term_retention=1.0)
    report = guard_text(original, candidate, semantic_mode="off", config=cfg)
    assert report.passed
    assert report.metrics["key_term_retention"] == 1.0


def test_signed_numbers_keep_their_sign():
    assert dict(extract_numbers("-5")) == {"-5": 1}
    assert dict(extract_numbers("-$5")) == {"-$5": 1}
    report = guard_text(
        "The temperature was -5 degrees.",
        "The temperature was 5 degrees.",
        semantic_mode="off",
    )
    assert "number" in critical_codes(report)


def test_sentence_start_proper_nouns_are_protected():
    assert "Stanford" in extract_proper_nouns("Stanford is great.")
    assert "Stanford" in extract_proper_nouns("We visited\nStanford University.")
    report = guard_text("Stanford is great.", "It is great.", semantic_mode="off")
    assert "proper_noun" in critical_codes(report)


def test_blank_original_rejects_nonempty_candidate():
    report = guard_text("", "Hello", semantic_mode="off")
    assert not report.passed
    assert "non_empty" in critical_codes(report)
