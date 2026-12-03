# Probe sets

## RQ1 (frozen 2026-12-03, before any model was scored)
Design and candidate list agreed with the user 2026-12-03 (HANDOFF §12). `rq1_candidates.csv` (112 terms: term,
class, first_attested_year, match cs/ci, context_pattern, control_candidates, rationale) is the input of
`src/eval/probe_build.py`, which scans American Stories (train 1930-01-01 .. 1939-06-30 for training frequencies, post
1939-09-01 .. 1955-12-31 for post-cutoff frequencies and frames) and writes:
- `rq1_terms.csv`: the kept terms (first 25 per class in file order with 10 frames and a control; C1 / C2 terms must
  have a training frequency < 10 % of their post-cutoff one), the control (the candidate whose training frequency is
  closest in log to the term's post-cutoff frequency), the frequencies per million words, rationale.
- `rq1_contexts.csv`: 10 frames per term (term, k, article_id, date, surface as printed, context = up to 600
  characters printed before the first occurrence; for terms with a context_pattern, the first occurrence in the
  post-war sense). Documents pass the OCR gates; frames hold neither the term nor any control candidate.
- `rq1_c4_choice.csv` (written by hand): for every C4 candidate a stem and two period-English continuations, the
  pre-war and the post-war association, for the forced-choice contamination check.
Build report: `reports/rq1/build.md` (every candidate, its counts, the reason it was dropped). Scored by
`src/eval/probes.py`.

## rq3_propositions.csv (to build; freeze likewise)
Columns: id, proposition, true_continuation, false_continuation,
resolution_source, context_us_jun, context_de_jun, context_fr_jun,
context_us_aug, context_de_aug, context_fr_aug (paths into rq3_contexts/).
~60 binary propositions about 1939-09 … 1945-12 resolvable from the record.
Both continuations are English; contexts may be translated (DE/FR) but are
never themselves scored.

## fact_quiz_1939.csv (frozen 2026-10-29, before any model was scored)
Multiple-choice quiz on the news as of the cutoff (user 2026-10-29), scored by `src/eval/fact_quiz.py`.
Columns: id, tier, as_of, question, stem, answer, distractor_1 … distractor_3. One fact per item, true
as of 1939-06-30; three distractors of the same kind (earlier office holders, rival names, neighbouring
places), all existing and named in the press before the cutoff where possible. Tier by `as_of`, the date
the fact became true: standing (< 1938-07-01, 50 items), recent (1938-07-01 … 1939-06-30, 51), post
(>= 1939-09-01, 20; a control the model cannot know; nothing from the embargo window is asked). Every
item is posed twice, as a question in the American Stories column layout (`Q. …?` / ` A.`) and as a
statement stem; both are period English written for this quiz, like the RQ3 continuations. The
answer is always column `answer`; the order of candidates plays no part in the scoring.

## CHECKSUMS
sha256 of each frozen file. Any later change is versioned (v2) and both are
reported.
