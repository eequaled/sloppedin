# Pass 1: AI tells and patterns

Adapted and condensed from `blader/humanizer` v5.0.2 (MIT, Copyright (c) 2025
Siqi Chen) and `Dodaios/ste80-humanizer` v4.2.0 (MIT, Copyright (c) 2026
Dodaios). See `THIRD_PARTY_NOTICES.md`. Use these numbers when reporting edits.
Patterns marked *weak alone* need corroborating evidence elsewhere before you
edit. A deliberate choice by the writer can match any pattern; context wins.

Read the whole piece first. Look for the same move repeated across paragraphs,
not just isolated phrases. Do not apply edits mechanically, and never let a
pattern edit override the fidelity rules in `SKILL.md`.

## A. Staging instead of stating

| § | Pattern | Watch for | Fix |
| --- | --- | --- | --- |
| 1 | Not X but Y | "not just X, but Y", "less X, more Y", "rather than simply", "no guessing", denial then correction in the next sentence | State the point. Keep both halves only when both carry real, distinct facts (a real correction, comparison, or tradeoff). |
| 2 | One-line closers and dramatic fragments | "That's the real win.", "Let that sink in.", "No setup. No config.", a string of tiny sentences with a verdict at the end | Cut a closer that repeats the paragraph. Merge fragments into one claim. Keep a consequence the reader could not infer and the writer's established rhythm. |
| 3 | Sayings that sound deep | "at its core", "what really matters", "the deeper issue", "the X of Y", "the architecture of" | Replace the metaphor with the specific claim. Keep metaphors that genuinely explain an unfamiliar idea. |
| 4 | Staged run-up | "I'm thrilled to announce", "Let's dive in", "Here's the thing", "Honestly?", "the part worth sharing" | Remove the announcement and start with the point. Keep real comparisons and warnings. |
| 5 | Arguing with no one | "I'm not saying", "don't get me wrong", "some might say", "a tempting approach would be", "to be clear" | Remove the invented objection. Keep a real tradeoff, limitation, or objection the writer actually answers. |

## B. Rhythm by rule

| § | Pattern | Watch for | Fix |
| --- | --- | --- | --- |
| 6 | Forced triads | "fast, reliable, and scalable"; three parallel items that are one idea; each paragraph with an example, benefit, and lesson | Keep three only when the meaning has three distinct parts and preserve their order and weight. Otherwise state the actual items. |
| 7 | Repeated sentence openings *(weak alone)* | "We checked... We checked... We restarted..." / "It reads... It checks..." | Combine sentences or start with the action. Keep deliberate anaphora ("She came. She saw. She conquered."). |
| 8 | Dashes as the universal connector | Em dashes, en dashes, or ` -- ` joining clause after clause | Use a period, comma, colon, or parentheses. Keep dashes in code, URLs, numeric ranges, established notation, and a deliberate pause when it reads naturally. |
| 9 | Stacked qualifiers *(weak alone)* | "could potentially", "might arguably", "in some cases it may" | Keep one qualifier when the source supports uncertainty. Preserve real hedges ("perhaps", "tends to"). Never strengthen certainty. |
| 10 | Hyphenated pairs everywhere *(weak alone)* | "well-documented process" vs "the process is well documented" | Hyphenate before the noun, not after it, unless the writer's style says otherwise. Follow the writer's style guide. |
| 11 | Passive voice and missing subjects *(weak alone)* | "An error was made on our end", "No account needed" | Name the actor when the source identifies one and responsibility matters: "Sorry, we charged you twice." Keep passive when the actor is unknown or irrelevant, and keep compact UI labels. |

## C. Inflation and borrowed authority

| § | Pattern | Watch for | Fix |
| --- | --- | --- | --- |
| 12 | Overused AI words *(weak alone)* | delve, leverage, robust, seamless, crucial, pivotal, showcase, underscore, tapestry, testament, landscape, additionally, utilize, meticulous, intricate, realm, journey | Use the plain word (`word-swaps.md`). A single match proves nothing; precise technical terms and the writer's favorite words can stay. |
| 13 | Inflated significance | "a pivotal moment", "reflects a broader", "lasting legacy", "the future looks bright", stock "challenges" and "looking ahead" sections | Keep the fact and the concrete result. End on the last real fact. Keep genuine plans, awards, and the writer's own judgment. |
| 14 | Vague association | "associated with", "linked to", "tied to", "connected to" | State the known relationship when you know it. An association in a study can be the exact finding; keep it if that is all the source says. |
| 15 | Shallow -ing riders | "highlighting", "ensuring", "fostering", "reflecting", "showcasing", "underscoring" tacked onto a fact | Cut the rider unless the source supports its claim. Keep a real consequence. Preserve the difference between a viewer's interpretation and the artist's intent. |
| 16 | Sales language | "groundbreaking", "stunning", "world-class", "nestled in the heart of", "must-visit", "unmatched" | Say what the thing is and does. Keep a pitch's enthusiasm, offer, and call to action when they serve the writer's purpose. |
| 17 | Borrowed authority | "experts argue", "industry reports", "featured in [outlets]" standing in for an argument | Keep real attributions and audience figures. Name a source and what it said when known; otherwise remove the empty appeal. Never present opinion as fact. |
| 18 | Avoiding is / are / has | "serves as", "stands as", "boasts", "features", "represents" | Use *is*, *are*, or *has* when it means the same thing. Keep verbs that carry a temporary role, service, or action (e.g. "The hotel features a pool" if it matters). |

## D. Formatting by rule

| § | Pattern | Watch for | Fix |
| --- | --- | --- | --- |
| 19 | Bold as decoration | a bold label and colon on every list item; every noun emphasized | Remove the bold. Use prose when labels merely repeat the items. Keep bold for warnings, definitions a newcomer needs, steps, and UI labels. |
| 20 | Decorative headings | Title Case, emoji, arrows, headings written for effect; a heading repeated in the first sentence | Use sentence case unless the publication's style differs. Name what the section holds. Remove ornament that carries no information. |
| 21 | Curly quotes *(weak alone)* | “...” in Markdown or code | Follow the target format in new prose. Preserve existing direct quotes exactly, including their quote characters. |

## E. Leftovers from chat and drafting

| § | Pattern | Watch for | Fix |
| --- | --- | --- | --- |
| 22 | Chatbot residue | "Great question!", "You're absolutely right", "I hope this helps", "Let me know if you'd like...", "Would you like me to..." | Remove the wrapper and keep the content. Keep genuine requests in real correspondence ("Let me know by noon if you can cover the shift"). |
| 23 | Knowledge-limit guesses | "as of my last update", "details are limited", "likely began", commentary about the model's training cutoff | Remove the model disclaimer. Keep an as-of date or a genuine gap in the record when it affects interpretation. Do not infer motives from missing information. |
| 24 | Heading repeated in the first line | "## Security" followed by "Security is important." | Remove the sentence that repeats the heading. Keep summaries that add new information. |
| 25 | Writing about the document | "the table below compares", "was added to replace", "this section covers", "compiled from" narration | Write about the subject. Keep provenance, methods needed to reproduce results, and conventions readers cannot infer. |
| 26 | Re-explaining what the reader knows | a reply that repeats the problem and diagnosis before the decision | Lead with the decision or answer. Keep the evidence the reader asked for, the fact that could change their mind, and next steps. Use conversation context carefully. |

## After editing

1. Read the rewrite aloud: would this writer say it to this reader?
2. Compare against the original for quotes, numbers, names, dates, certainty,
   conditions, limits, and the conclusion. Restore anything that drifted.
3. If a passage already works or only matches *weak alone* patterns with no
   other problem, leave it alone.

Primary source: Wikipedia, "Signs of AI writing"
(https://en.wikipedia.org/wiki/Wikipedia:Signs_of_AI_writing), plus the
MIT-licensed humanizer and ste80-humanizer skills named above.
