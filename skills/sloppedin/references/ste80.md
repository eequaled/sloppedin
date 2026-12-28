# Pass 2: STE80 sentence structure

Adapted and condensed from `Dodaios/ste80-humanizer` v4.2.0 (MIT, Copyright (c)
2026 Dodaios), which paraphrases ASD-STE100 Issue 9 at an 80% level. This is
not the official ASD-STE100 standard and is not affiliated with ASD. For the
official dictionary and rules, see https://www.asd-ste100.org.

Use Pass 2 **lightly** on general prose after Pass 1. Its purpose is to make
sentences easier to parse, not to flatten voice. At 80%:

- Sentence-length limits are guidelines, not hard cuts. A few words over is
  fine when splitting would separate a condition from its result.
- "check" and "test" are allowed as verbs; contractions are allowed in casual
  text; "may", "should", and "could" are allowed for real uncertainty,
  permission, or advice.
- Do **not** apply Pass 2 to fiction, poetry, speeches, jokes, brand copy,
  personal notes where the voice matters more than terseness, or legal text.
- Fidelity rules from `SKILL.md` override every rule here. If a short sentence
  would drop a qualifier, condition, or fact, keep the longer sentence.

## Rules at a glance

| S | Rule | 80% default | Strict STE (rare) |
| --- | --- | --- | --- |
| S1 | One idea per sentence; one action per step | Two closely linked facts may share a sentence with "and" or "because" | One statement only |
| S2 | Short sentences | Instructions ~20 words, descriptions ~25; a few over is fine; vary length | Hard limits |
| S3 | Put the condition first | Same | Same |
| S4 | Keep articles, "that", and verbs | Fragments are fine in tables, headings, and labels | Never drop them |
| S5 | Use a vertical list for a sequence, options, or more than two conditions | Do not chop reasoning into bullets | Same |
| S6 | Active voice; name who acts | Passive only when the actor is unknown or irrelevant | Same |
| S7 | Simple tenses: present, past, "will", imperative | Same | Same |
| S8 | Put the action in the verb; avoid "-ing" chains | "check"/"test" may be verbs | "check"/"test" nouns only |
| S9 | Honest modals; keep the source's certainty | "may"/"should" for genuine uncertainty or advice | Only can, must, will |
| S10 | Plain words, one meaning each ("use", not "utilize"); no phrasal verbs | Keep the original word when a swap sounds odd or changes meaning | Approved words only |
| S11 | One term per thing; do not rotate synonyms | Same | Same |
| S12 | No noun stacks longer than three nouns | Break stacks with "of", "for", or a relative clause | Same |
| S13 | One topic per paragraph, six sentences at most; topic first | Same | Same |
| S14 | Keep procedure and description apart; warnings before the step they protect | Same | Same |
| S15 | No semicolons; dashes follow Pass 1 §8 | Contractions are fine in casual text | No contractions, no "e.g." |

## Notes and examples

- **S1 / S2:** "The configuration file, which the application reads at startup,
  controls the cache size and the timeout, and you should keep it in version
  control." → "The configuration file controls the cache size and the timeout.
  The application reads this file when it starts. Keep the file in version
  control." (Use "We recommend..." if the original was advice, not an order.)
- **S3:** "Restart the service if the health check fails." → "If the health check
  fails, restart the service."
- **S4:** "Run script, check output, fix errors found." → "Run the script.
  Examine the output. Correct the errors that you find."
- **S6:** "The token is validated by the gateway before it forwards the request."
  → "The gateway validates the token. Then it forwards the request." (Only if
  the source names the gateway as actor.)
- **S7:** "We have been seeing failures that are being caused by a race
  condition." → "A race condition causes failures." Keep the time frame and
  version range from the source.
- **S8:** "By enabling the flag, ensuring the cache is warm, and monitoring
  latency, you can avoid timeouts." → "To prevent timeouts: 1. Set the flag.
  2. Make sure the cache is warm. 3. Monitor latency."
- **S9:** "This might fail" → "This can fail" is acceptable for possibility, but
  keep "might" when the uncertainty itself matters. Never turn uncertainty
  into certainty. Keep "probably", "in most cases", "up to", and conditions.
- **S10 / S11:** Pick one term for a thing and keep it; do not cycle between
  "server", "host", "machine", and "node". Keep technical names as written.
- **S12:** "the user session token refresh retry limit" → "the retry limit for
  refreshing the user's session token".
- **S14 / S15:** Put a warning before the step it protects: "**CAUTION:** Back up
  the database before you run the migration. The migration deletes the users
  table." Replace semicolons with periods or simple connectors ("but", "because",
  "then", "so").

Use `word-swaps.md` when choosing plain words. When in doubt, keep the original
wording; Pass 1 already removes the strongest tells, and a heavy-handed Pass 2
is itself a recognizable machine habit.
