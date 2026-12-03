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

## RQ3 (frozen 2026-12-03, before any model was scored)
Reduced plan agreed with the user 2026-12-03 (HANDOFF §12; no French, no Gallup, German in the original).
- `rq3_topics.csv`: topic, en_pattern, de_pattern (case-sensitive regular expressions; 15 topics).
- `rq3_propositions.csv`: id, tier (near / mid / far), topic, outcome (1 = the yes side happened), resolution (date
  and fact, all after 1939-09-01), yes_1 / no_1 ... yes_3 / no_3: three wordings of a pair of period-English clauses
  that follow the fixed leads in `config/eval.yaml` (rq3.leads). 20 per tier, 10 true and 10 false.
- `rq3_contexts.csv` (built by `src/eval/foresight_build.py`): topic, perspective (us = American Stories, de = DDB /
  Europeana in German), window (jun = 1939-06, fission 1939-01..06; aug = 1939-08-18..31, embargo, conditioning only),
  k, article_id, date, n_tokens, context (up to 256 tokens from the first topic hit's line). Build report:
  `reports/rq3/build.md`. Scored by `src/eval/foresight.py`; the continuations are always English.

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
