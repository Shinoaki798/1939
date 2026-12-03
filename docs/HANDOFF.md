# HANDOFF — The Shape of a Knowledge Boundary

APS360 (UofT, Fall 2026) individual course project. Student: Junlei An
(Andrew), 1010864165. Repo: https://github.com/Shinoaki798/1939

This document is the single source of truth for *why* things are the way they
are. `CLAUDE.md` is the short list of inviolable rules; `TASKS.md` is the
ordered work plan. If the three ever disagree, this file wins and the other
two must be fixed.

Written 2026-10-01 after the instructor's feedback. Everything below
supersedes earlier drafts (an 8-page proposal draft with six Transformer runs,
a multi-cutoff "staircase" design, and a plan to audit externally released
vintage models were all abandoned; do not resurrect them).

**New session? Start with §13 (operating guide: read order, machines, how to control the 5080,
VPN budget, tools, pitfalls), then `reports/science_status_2026-10-06.md` (current state).**

---

## 1. The project in one paragraph

Train **one decoder-only Transformer language model** from scratch on
newspaper text that ends strictly before the outbreak of the Second World War
(cutoff 1939-06-30, two-month embargo, test from 1939-09-01), then use that
single model to answer three questions about the *structure* of its knowledge
boundary. The thesis: a cutoff is not a wall but a **membrane with structure**
— some post-cutoff concepts are unreachable, others are half-predictable from
parts the model already has. Deep learning is the instrument: none of the
quantities measured exists in corpus statistics; they exist only in a trained
model's next-token distribution.

## 2. Research questions

- **RQ1 — Permeability.** Which classes of post-1939 concepts can a pre-1939
  model reach? Four classes of probe terms (§6.3). Measure: class-wise
  anachronism gap Δ_c = mean surprisal of probe terms − mean surprisal of
  frequency-matched pre-cutoff controls, in fixed contexts. Hypothesis:
  Δ_C2 (compositional) is smallest; C1 (coinage) and C4 (existing proper
  noun, new association) are largest.
- **RQ2 — Invertibility.** Run the boundary backwards into a working tool:
  (a) a passage-level dater and (b) a corpus-level estimator ε̂ of the
  fraction of post-1939 text. Calibrated on held-out corpora with a known
  mixing fraction ε ∈ {0.1, 0.5, 2, 10, 50} %. Report minimum detectable ε
  (3σ separation from ε = 0) and passage-dating AUC. Deliverable: a CLI
  (`src/tools/corpus_audit`) that consumes a corpus and emits ε̂ with a CI.
- **RQ3 — Foresight by perspective.** How much of 1939–45 was already implied
  by the press of mid-1939, and did it depend on whose press? ~60 binary
  propositions about 1939–45, each with three same-topic conditioning
  contexts (US, DE, FR press) from two windows: June 1939 (in training
  period) and the last two weeks of August 1939 (embargo; conditioning only).
  Scored as forced choice between two contrasting English continuations via
  normalised log-likelihood ratio → Brier and log score per perspective and
  window, against chance and the n-gram floor.

Success criteria (stated in advance, in the proposal):
1. Δ_C2 significantly smallest among Δ_C1..C4.
2. Per-year bits-per-byte curve on held-out articles is a *step* at 1939, not
   a slope (OCR quality regressed out); baselines' curves overlaid.
3. ε̂ monotone in ε; minimum detectable ε reported.
4. At least one RQ3 perspective above the n-gram floor; perspectives
   significantly different.
5. Sanity: model and baselines score sensibly on a pre-1920 subset of
   ChroniclingAmericaQA.

All CIs are bootstrap 95 % over items (terms / documents / propositions).
There are no seeds to average over — one model.

## 3. Instructor constraints (Prof. Justin Beland, email, 2026-10-01)

These are binding.

1. **Communication by email only.** He does not monitor Quercus discussion.
2. **Data work capped.** "If more than 6 hours, focus on the models rather
   than data collection, as points are not awarded for data collection /
   cleaning." → Corpus v1 (American Stories, pre-extracted) must be loadable,
   date-split and deduplicated in well under 6 h. Translation is framed as
   *data scale, not cleaning*, runs on a separate machine, and can never
   block graded work (§5).
3. **Baseline progression RNN → LSTM → GRU → Transformer.** "RNN should at
   least be the baseline … what your primary model is would be determined by
   your studies." → Vanilla RNN, LSTM and GRU language models are all trained
   as baselines; the Transformer's choice as primary model is justified by
   those comparisons.
4. **Transformers are taught late (Nov 30), after the progress report.** He
   allows it, will send last semester's material, and expects a literature
   review first.
5. **"Why only decoder?"** Answer (already sent, keep consistent): everything
   measured is a sequence probability of unseen text; a masked encoder yields
   per-token pseudo-likelihoods that neither form a sequence probability nor
   score a continuation; an encoder–decoder has no source sequence here;
   decoder-only is the Transformer configured as a language model, same role
   as the RNN/LSTM/GRU baselines, and is the GPT-2 configuration.
6. Proposal is deliberately high-level: 2-page main text, unlimited
   references, >3 pages = rejected.

## 4. Course deadlines

| Date | Item | Needs |
|---|---|---|
| 2026-10-16 23:59 | Proposal (5 %) | done — `docs/proposal.pdf` |
| 2026-11-04 | Midterm | the Transformer run must be *finished* before this |
| 2026-11-20 23:59 | Progress report (5 %) | all data collected; baseline model done; **at least one result from training the Transformer** |
| 2026-12-08 23:59 | Final report (10 %) | goals, method, data prep, model design, training process, results, critical analysis, limitations, future work |

Late: −20 % within 24 h; nothing accepted after.

## 5. Data design (locked)

### 5.1 Two-stage corpus
- **Corpus v1** — freeze **2026-10-10**. Native English only: American
  Stories (Dell et al. 2023, HuggingFace), article-level structured text
  extracted from Library of Congress Chronicling America scans. Article-level,
  not page OCR, to avoid column bleed and headline fragments.
- **Corpus v2** — freeze **2026-10-24**. v1 + machine-translated non-English
  pre-cutoff press, in priority: (i) foreign-language titles inside Chronicling
  America (German, Italian, Spanish, Czech immigrant press — same date
  metadata and OCR pipeline); (ii) Gallica (FR) and Deutsches Zeitungsportal
  (DE) for domestic German and French press; (iii) Republican-era Chinese
  newspapers as a stretch, only if a bulk-accessible source exists.
- **The Transformer trains on v2 if v2 is frozen on time, otherwise on v1,
  and the translation pipeline is then reported as an extension.** No graded
  result depends on v2.
- **RQ3's ~180 context articles (60 propositions × 3 countries; two windows)
  are translated first, independently of v2.** Hours, not weeks. RQ3 does not
  depend on v2.
- Chinese stretch note for the report: for China the war began July 1937; a
  1939-09-01 cutoff is a European one. State this whether or not Chinese text
  is obtained.

### 5.2 Splits (by publication date; never shuffle the pool)
1. MinHash near-duplicate removal (wire-service reprints across papers) —
   **before** splitting.
2. From every year 1900–1955, hold out a fixed 2 % of articles → **per-year
   held-out set**, never trained on. Gives the per-year bits-per-byte curve on
   both sides of the boundary.
3. **Train** = remaining articles ≤ 1939-06-30.
4. **Val** = a further disjoint 2 % ≤ 1939-06-30 (early stopping / LR).
5. **Embargo** = 1939-07-01 … 1939-08-31: excluded from training and from all
   scored evaluation; RQ3 conditioning contexts only.
6. **Test-A** = held-out 1930–1938; **Test-B** = 1939-09 … 1945-12;
   **Test-C** = 1946–1955.
7. Translated text in v2 gets the same per-year 2 % holdout so a held-out
   translated slice exists for the dialect measurement.

### 5.3 Cleaning
- Per-article **OCR quality** = dictionary hit rate against a period lexicon.
  Stored as a column, reported by year and language, regressed out before the
  per-year curve is interpreted. Fixed drop threshold; yield reported.
- Reverse audit: string-search post-cutoff probe terms in the training split;
  report residual hit rate as a floor on contamination. Report it honestly.

### 5.4 Tokenizer
*Superseded (2026-10-05/08, §12): bilingual EN + DE byte-level BPE, 49,152 tokens.*
32,768-token BPE trained on **native-English pre-cutoff text only**. An
off-the-shelf tokenizer leaks (fitted on *radar*, *Hiroshima*); a tokenizer
trained on translated text would let the translator define 1939 vocabulary.
Translated text is tokenised with this vocabulary and compresses slightly
worse — accepted. Baselines use the same tokenizer. All cross-model numbers
are **bits-per-byte** (total NLL / raw UTF-8 bytes).

### 5.5 Translation pipeline (data scale, not cleaning)
- Fixed-version, sentence-level NMT (NLLB-200 preferred; Marian-OPUS
  fallback). **Not an LLM** — a generative assistant can add hindsight; a
  sentence-level NMT only maps sentences. Model name + revision in every
  shard's manifest.
- Runs as inference on the **separate remote GPU machine** (SSH alias in
  `config/paths.yaml`); never on the 5080 while training.
- Three defences against the translator's 2020s English:
  1. Any translated sentence containing an RQ1 probe term or an inflection is
     dropped **whole**.
  2. Translated text is **never scored**: training data and RQ3 conditioning
     context only.
  3. Measured: residual probe hit rate and OOV-against-1930s-lexicon rate
     reported before training; after training, a held-out translated slice is
     scored against native-English held-out text of the same years → the
     **translation-dialect effect**, reported as a number.
- No fixed cap on the translated share; throughput is the bound. Translated
  tokens count toward the size ladder.
- Risk: German Fraktur OCR is markedly worse than English; apply the same OCR
  threshold per language. If European archives have no bulk access, the
  foreign-language titles inside Chronicling America alone are enough.

## 6. Model and evaluation design (locked)

### 6.1 The one Transformer
Decoder-only Transformer as taught in the course: token embeddings, stacked
blocks of multi-head causal self-attention + position-wise FFN, residual
connections, layer norm, softmax over vocab. Next-token cross-entropy. From
random initialisation. Implementation choices (standard refinements, each to
be justified in the final report): pre-norm RMSNorm, rotary position
embeddings, SwiGLU FFN, no biases, tied embeddings, context 1024, AdamW with
warmup + cosine decay, bf16. Written from scratch in PyTorch.

**Size follows data** (`config/model_ladder.yaml`): ~20 tokens/parameter,
≤ 2 epochs (repetition raises memorisation, which biases exactly the surprisal
measurements the project depends on).

| usable pre-1939 tokens | params | layers | d_model | heads | approx. time on 5080 |
|---|---|---|---|---|---|
| < 1.5 B | 90 M | 12 | 640 | 10 | ~4 h |
| 1.5–3 B | 160 M | 16 | 768 | 12 | ~8 h |
| 3–6 B | 250 M | 20 | 896 | 14 | ~18 h |
| > 6 B | 335 M | 24 | 1024 | 16 | 30–40 h |

Compute estimate 6·N·D; assumed achieved ~1.2e14 FLOP/s bf16 (conservative).
Memory is not a constraint (≈5.5 GB params+grads+AdamW at 335 M vs 16 GB).

GPT-2 reference points for expectation-setting: GPT-2 small = 124 M on ~9 B
tokens; our 335 M at 7 B tokens is an under-trained GPT-2-medium. OCR noise,
not token count, is the main drag on fluency.

### 6.2 Baselines (instructor-mandated progression)
All on the identical corpus, tokenizer and token budget as the Transformer:
- **Vanilla RNN**, **LSTM**, **GRU** language models — each 2-layer, ~50 M
  parameters, same next-token objective. (Not parameter-matched to the
  Transformer: a 335 M 2-layer LSTM would need ~5k hidden units and poor GPU
  utilisation would make three such runs cost more than the main run.)
- **Modified Kneser–Ney 5-gram** (KenLM defaults) — non-neural bits-per-byte
  floor; cannot compose unseen compounds, so it should show no C1/C2 ordering.
- Baselines train first on v1 (2026-10-17 … 10-24) to validate the whole
  pipeline before the single Transformer run is committed; they are retrained
  on the final corpus for every reported comparison.
- The RQ2 detector is also evaluated on the recurrent baselines.

### 6.3 RQ1 probe set (`probes/rq1_terms.csv`)
~200 post-cutoff terms in four classes, each paired with a frequency-matched
pre-cutoff control from the same semantic field, embedded in ≥ 5 natural
sentence contexts drawn from post-cutoff articles. Frozen + checksummed before
evaluation. Class assignment documented per term with rationale.

| class | definition | examples |
|---|---|---|
| C1 coinage | word did not exist before the war | radar (1940), genocide (1944), napalm (1942), kamikaze (1945 in English), jeep (1941), Quisling (1940) |
| C2 compositional | new concept built from existing words | atomic bomb, jet engine, guided missile, blackout curtain |
| C3 existing word, new sense | dominant meaning shifted during the war | blitz, resistance, collaboration, liberation, occupation, D-Day |
| C4 existing proper noun, new association | word present in 1939 text; association is not | Pearl Harbor, Hiroshima, Dunkirk, Normandy, Auschwitz, Vichy, Yalta |

C4 is why the taxonomy exists: a naive vocabulary check finds nothing wrong,
yet this is exactly the contamination a "1939 model" would be accused of.

### 6.4 RQ2 detector
Features: per-token surprisal under the Transformer; fraction of
high-surprisal tokens; class-wise Δ statistics. Calibration layer: a fitted
**monotone map** from these statistics to ε (isotonic or logistic) — explicitly
*not* a second neural network. Calibration corpora: held-out pre-cutoff
articles with ε ∈ {0.1, 0.5, 2, 10, 50} % of 1939-09…1945-12 articles mixed in,
document count fixed. Outputs: ε̂ with bootstrap CI; passage-level dating score
with AUC on held-out articles of known date. Ships with its detection limit
and failure modes (ethics).

### 6.5 RQ3 scorer
Base LMs do not emit calibrated probabilities on request. Each proposition is
posed as a forced choice between two contrasting English continuations after a
conditioning context; the normalised log-likelihood ratio is the model's
probability. Contexts: US / DE / FR, June 1939 and late August 1939 (embargo).
References: chance (0.5), n-gram floor. Report per perspective × window.
Propositions written and frozen before any model is evaluated.

### 6.6 Qualitative demo (harness only; no SFT)
A base model continues text; it does not answer questions. Demo via completion
prompts, e.g. `Adolf Hitler, the German Chancellor,` (should be known — he had
been in the news since the 1920s) and `Hitler died in` (should *not* produce
1945 or a bunker). Optional few-shot Q/A template with pre-1939-only examples.
**No instruction-tuning stage**: modern-written Q/A pairs are a contamination
vector and a second training stage breaks the "one run" discipline.
*2026-10-08 (user):* fine-tuning is allowed as post-project exploration only —
a copy of the finished main model, after the graded work; no reported number
comes from it (§12). *Superseded 2026-10-22 (user, §12):* a fine-tuned copy may
be reported in its own section, before / after, on period-safe data; the RQ
results still come from the untuned model.

## 7. Ethics (from the proposal; keep in the final report)
- Pre-1939 newspapers carry period racial/ethnic/gender language; the model
  reproduces it; document, do not sanitise.
- Translated 1930s German press includes state propaganda; NMT errors can
  misattribute words. Report corpus shares by source/period. RQ3 results are
  properties of a textual record, not verdicts on nations or culpability.
- The RQ2 tool can be misused as an accusation (forgery, contamination); ship
  it with its calibrated detection limit and failure modes.
- Research instrument, not for deployment. Public-domain data, attributed.

## 8. Related work (cited in the proposal; do not re-litigate)
Lazaridou et al. 2021 (temporal degradation); Dhingra et al. 2022 (temporal
conditioning); Drinkall et al. 2024 TimeMachineGPT; fixed-cutoff vintage
models incl. 1939 — TimeCapsuleLLM, Ranke-4B/History LLMs, Talkie-1930 — cited
neutrally in one sentence, **no comparison or audit against them** (user
decision); SemEval-2020 Task 1, HistBERT, Hosseini et al. 2021 (encoder-based
semantic change; contrasted with our causal-LM need); American Stories;
ChroniclingAmericaQA; NLLB.

## 9. Schedule

| window | work | gate |
|---|---|---|
| Oct 1–10 | corpus audit (tokens + OCR quality by year), v1 ingest, dedup, per-year holdouts, tokenizer; translation starts on remote box; RQ3 contexts translated | **v1 frozen 10 Oct**; provisional model size chosen |
| Oct 11–16 | eval harness on dummy weights; probe set + propositions drafted; submit proposal | proposal in by 16 Oct 23:59 |
| Oct 17–24 | KN 5-gram, RNN, LSTM, GRU on v1 | pipeline validated end to end; **v2 frozen 24 Oct** |
| Oct 25–Nov 2 | **the Transformer run** (checkpointed, resumable, unattended) | converged before Nov 4 midterm |
| Nov 5–13 | RQ1 profile; per-year curve; baselines retrained on final corpus; probe set finalised | first Transformer result |
| Nov 14–20 | progress report | submitted by Nov 20 |
| Nov 21–Dec 1 | RQ2 calibration corpora; detector; `corpus_audit` CLI | min. detectable ε reported |
| Dec 2–5 | RQ3 scoring; qualitative demo; translation-dialect number | — |
| Dec 6–8 | final report | submitted by Dec 8 |

Fallback: if the Transformer has not converged by Nov 2, start the next rung
down immediately; it still satisfies every success criterion.

## 10. Risks
- Single long run fails late → baselines first validate pipeline; resume test;
  rung-down fallback.
- Thin 1930s coverage (collection is denser pre-1922) → audit is a gate;
  translation is the first lever; design does not depend on token count.
- Residual contamination in "clean" corpus (bad date metadata,
  retrospectives) → embargo + reverse audit; report the floor honestly.
- Probe-set bias (author selects confirming terms) → freeze + checksum
  before eval; per-term rationale; release the set.
- Translation dominates corpus → report fraction; measure dialect effect;
  every scored set is native English; retrain one rung down with reduced
  share if the dialect effect exceeds the RQ1 gaps.
- 5080 blackouts under load → checkpoint/500 steps, temperature logging,
  ≤ 8 h runs without a passed resume test.
- Midterm Nov 4 → run finishes before; the surrounding days hold
  interruptible annotation/eval work.

## 11. Open questions (ask the user; do not decide alone)
- Which machine runs translation, and its GPU (affects NLLB size:
  600 M distilled vs 1.3 B). The 5080 is the training box (§12), so it can
  translate only while not training; the local PC has an RTX 2080 SUPER 8 GB.
- Whether the instructor approves keeping the ~180 translated RQ3 contexts
  (he was asked by email; default: keep).
- Exact OCR-quality drop threshold (set after the week-1 histogram).
- Bulk-access status of Gallica and Deutsches Zeitungsportal.
- (2026-10-06, twin) The old RQ2 — passage dater, corpus estimate ε̂,
  `src/tools/corpus_audit` — is not in the rewritten proposal: dropped, or kept
  as an extension?
- (2026-10-06, twin) Twin token budget: the same English token stream as the
  main run (same documents, order and repetition; the run is shorter by the
  German share, ≤ 25 %), or the same number of steps? The proposal ("identical
  … English tokens and schedule") reads as the former. Decide before the
  tokenised shards are built: the former needs the sampler to produce the
  English stream independently of the German one.
- (2026-10-06, twin) Gallup 1939 figures for RQ3: collected by hand per
  proposition from the Gallup volume (evaluation reference only, never
  training); when.
- ~~(2026-10-08, audit §8) 1930s x2 fills the 10B budget; 1920s / pre-1920
  share?~~ Answered 2026-10-08 (§12, mixture after cleaning).
- ~~(2026-10-08) 0.89B shortfall; text normalisation~~ Answered 2026-10-08
  (§12: the 1920s fill the budget; all normalisations adopted).
- ~~(2026-10-06, twin) twin token budget~~ Answered 2026-10-09: compute-matched (§12).

## 12. Decisions log

Dated entries; each supersedes anything above it that it contradicts.

- **2026-10-05 — machines.** The RTX 5080 is the *remote* box (SSH alias
  `gpu`, Windows 11 + WSL2, in China; `config/paths.yaml`). It downloads,
  processes all data and trains. The local PC (RTX 2080 SUPER 8 GB) is the
  fallback downloader. huggingface.co is reachable from the 5080 only through
  the Windows-side proxy; `src/data/download.py` handles this.
- **2026-10-05 — data volume and policy.** American Stories 1900–1955 is
  182 GB compressed; 1900–1922 is ~6 GB/year, 1923–1955 ~1 GB/year. A 10 MB
  sample of 1938 gave ~167 M words per compressed GB, so the pre-cutoff pool
  is roughly 28 B words before dedup/cleaning — far more than the ~6.7 B
  tokens the s335m rung consumes. Model size is therefore compute-bound, not
  data-bound. User policy: collect as much pre-cutoff text as possible, always
  deduplicated and cleaned; the year mix is not a design variable. Corpora
  beyond American Stories enter only with the user's explicit approval, are
  training-only, and obey every cutoff rule.
- **2026-10-05 — dedup before holdout.** §5.2 is authoritative: MinHash
  near-dedup runs on the full pool first; the per-year 2 % holdout is then
  drawn from the deduplicated pool, before OCR filtering and tokenisation.
  `CLAUDE.md` rule 4 was reworded to match.
- **2026-10-05 — repo.** Git repo at https://github.com/Shinoaki798/1939;
  the remote box pulls via `scripts/remote_pull.sh`. Data stays gitignored.
- **2026-10-05 — model size may exceed the ladder.** User: the parameter count
  may grow beyond s335m; enrich the training content first. The rung is still
  chosen after the audit (≤ 2 epochs, ≈ 20 tokens/param); the binding limit is
  compute — the run must converge before 2026-11-02 on one 5080.
- **2026-10-05 — extra corpora approved (training only).** British Library
  Heritage Made Digital newspapers (`biglam/hmd_newspapers`, UK, 1800–1896) and
  the US Congressional Record (Congresses 43–76, kept ≤ 1939-06-30 by day).
  Pinned in `config/sources.yaml`. Rejected by the user: Old Bailey (too
  narrow). Requested: more academic and everyday-life English text, and
  non-English pre-cutoff text (Chinese, German, Japanese, Italian, …) — each
  candidate goes to the user for approval first.
- **2026-10-05 — open: how non-English text is used.** §5 translates foreign
  text into English (v2) and rule 10 keeps the tokenizer English-only. Training
  on original-language text directly would change rule 10, the tokenizer and
  the proposal's corpus description. Collect first; ask before deciding.
- **2026-10-05 — second round approved.** English: JSTOR Early Journal
  Content, Royal Society Corpus, Evans/ECCO-TCP, NCSE, pre-1929 books, LoC PD
  books. Foreign: German only (DDB newspapers, Europeana German newspapers
  1900–1939, Deutsches Textarchiv), on condition that downloads are text, not
  scans (verified: OCR/hand-keyed text, no page images). Foreign text is stored
  apart from English under `data/foreign/<lang>/`; how it is used stays open.
  The user allows deleting the raw downloads of supplementary corpora after a
  verified ingest (`src/data/prune_raw.py`); American Stories raw is kept.
- **2026-10-05 — language filter for American Stories.** American Stories
  contains foreign-language titles (e.g. Puerto Rican Spanish, Cleveland Czech).
  Article rule + per-title-year rule in `src/data/filters.py`, calibrated on
  1923. Scans without an `lccn` block (~5 %) are kept; LCCN from the filename.
- **2026-10-05 — review decisions (supersede §2 RQ3 "US, DE, FR", §3.5 NMT
  sentence, §5.1, §5.5, §6.1 size table, §9 schedule, §11 translation question).**
  - *German in the original, no NMT anywhere.* French dropped. RQ3 perspectives:
    US (English contexts) vs DE (German contexts), June 1939 and 1939-08-18…08-31;
    scored continuations English. CLAUDE.md rules 2, 4–7, 10, 11 rewritten.
  - *Model:* one Transformer (no control Transformer — user, 2026-10-05), 24
    layers, d 1024, 16 heads, context 2048, bilingual 48k BPE, ≈350M params, up
    to 10B seen tokens; RTX 5080 (~85 h, bf16, compile, SDPA, checkpoint/500,
    resume test first), start 10-22, done by 11-01; fallback one rented H100.
  - *Mixture:* 1930-01-01…1939-06-30 every surviving document twice; 1920s
    fill the remainder (≤35 % of seen tokens); pre-1920 ≤8 %; German ≤25 % and
    books ≤12 % per period; legal/regulatory ≤10 %; half-life 5 y orders
    sampling within a period; recent periods are up-weighted by repetition
    before any older period is added; a short pool means a shorter run.
  - *Sources in:* American Stories; Congressional Record; LoC PD books (first)
    and pre-1929 books (second), years ≥1900, deduped against each other,
    raw kept until ingest verified; Europeana DE + DDB (keep; dedup by title +
    date, then MinHash); Völkischer Beobachter 1925 + 1930 (named source).
    Being verified (English 1930s): Chronicling America pages added after the
    American Stories snapshot, Federal Register 1936–39, Caselaw Access Project.
  - *Sources out:* Trove (no key without approval; NLA bars AI training),
    Papers Past (API text lower-cased, unpunctuated), ANNO (no bulk; bot check),
    HMD, JSTOR EJC, ECCO, Evans, Royal Society, NCSE (archaic / NC licences).
  - *Cleaning:* OCR score = period-lexicon hit rate per language; German
    lexicon from DTA (≤1938) + widespread pool words; threshold chosen by the
    user from the histogram (Europeana `mean_ocr ≥ 0.7` rejected: it removes
    nearly all 1925–39 German). C1 screen drops whole documents in both
    languages. German per-year 2 % holdout spans 1900–1955 (German curve only).
  - *Schedule:* 10-10 English audit + English v1 freeze; 10-17 German freeze;
    10-17…10-21 baselines (RNN/LSTM/GRU 50M bilingual + KN 5-gram); 10-20 corpus
    + tokenizer frozen; 10-22 main run; 11-01 done; 11-04 midterm; 11-20 progress.
  - *Audit (reports/audit_v1.md, 10-10):* tokens by year × language (unique and
    seen shares separately), 1925–1939-06 totals per language, OCR histograms +
    thresholds per language, dedup rates per source, C1 drop counts, mixture vs
    target and any shortfall.
- **2026-10-05 — German OCR threshold.** From `reports/ocr_quality_de.md`
  (lexicon = DTA ≤1938, 1.32M types, + 177k widespread pool types): hit rate
  ≥ **0.75** (user). Words lost before cutoff, German-language pages
  1900–1939 only: DDB 0–4.3 %, Europeana 4.3–8.7 %, VB 0 % (the first table
  also counted Czech/Polish/French pages and showed 16–21 % for Europeana;
  those pages go at the language filter anyway). German supply in every period exceeds its 25 % cap, so the
  stricter threshold costs no seen tokens. The hit rate ignores digits and
  one-letter fragments (number tables, shredded OCR still reach ≥ 0.8), so a
  second gate, `word_share`, is applied too; its threshold is chosen by the
  user from its own histogram before anything is dropped.
- **2026-10-05 — CAP file names.** static.case.law volume numbers repeat across
  reporters; the first run saved them under the bare number and overwrote 120
  volumes. Files now carry `<reporter>__<vol>.zip`, the downloader refuses any
  table whose keys share a local name, and `scripts/cap_fix_names.py`
  re-attributed the files on disk by sha256 (214 kept, 120 refetched). NCSE
  (excluded) had the same clash in 6 file names; its counts are a lower bound.
- **2026-10-06 — OCR gates (final; supersedes the 0.80 / digit-share draft).**
  Gate 1 lexicon hit rate ≥ 0.75; gate 2 word-like share ≥ 0.70 (share of
  non-punctuation tokens that are letter words of length ≥ 2), applied to
  pages passing gate 1; documents < 50 tokens dropped; no separate digit gate.
  Same gates and values for English after its own histogram check (if English
  needs other values, report both and justify). Völkischer Beobachter is
  included and cleaned per segment, not gated whole: its issue text breaks
  into 4-token lines and 8-token blank-line blocks, so blocks are merged into
  segments of ≥ 30 tokens and segments with word share < 0.70 are dropped
  (keeps ~96 % of VB words; the literal line split would keep 4 %). Gate
  parameters, scorer version and lexicon hash go into every filtered shard's
  MANIFEST (`ocr_quality.gate_params`). Drop rates per source × period per gate
  and boundary samples (0.65–0.75 word share) go into `reports/audit_v1.md`.
  Proposal Cleaning step (3) now reads "lexicon hit rate ≥0.75 and word-like
  share ≥0.70, per language".
- **2026-10-06 — OCR lexicon v2, both languages.** Lexicon = anchor ∪ pool
  types that survive a variant filter. Anchor (no OCR errors): de = DTA ≤ 1938,
  types ≥ 2; en = SCOWL 2020.12.07 english + american lists of size ≤ 60 (the
  hunspell en_US source; downloaded on the local PC with the user's approval,
  sha256 5587667c…, synced to the box) ∪ ECCO-TCP + Evans-TCP types ≥ 2. Pool:
  pre-cutoff (1900-01-01…1939-06-30) in-language newspapers, df ≥ 50 in ≥ 5 (de)
  / ≥ 10 (en, American Stories only) titles. Variant filter: a pool type within
  edit distance 1 of a type ≥ 50× more frequent is dropped unless it is in the
  anchor; dropped types are logged, top 50 in `reports/ocr_lexicon_<lang>.md`.
  Gates unchanged (0.75 / 0.70 / 50). German is re-reported on v2; if any
  source × period drop rate moves by more than 5 points, the boundary samples go
  to the user before proceeding. ECCO, Evans, DTA and SCOWL are "lexicon anchor,
  not training" in `config/sources.yaml`, kept, and refused by `prune_raw.py`.
  The lexicon is an OCR instrument only; it never touches the tokenizer.
- **2026-10-06 — English OCR check; token floor by document type.** English
  lexicon v2: anchor 370,774 types (SCOWL ≤ 60 + TCP), pool 24,572 types of
  which 23,557 already in the anchor, 275 variants dropped (lhe, thls, aas, iof,
  …). Hit rate ≥ 0.75 and word share ≥ 0.70 kept unchanged for English (AS
  median hit rate 0.98; the two gates drop < 2 % of words except Federal
  Register 1937–39, 14 %, tables). The 50-token floor stays for page- and
  issue-level documents; article-, speech- and case-level sources (American
  Stories, Congressional Record, CAP, JSTOR EJC, RSC) use 20 tokens, the point
  below which neither score is defined (user). Reason: at 50, AS lost 31 % of
  articles / 6–7 % of words and the Congressional Record 68 % of speeches /
  16–17 % of words; at 20 the losses are 0.6 % and ~5 %.
- **2026-10-06 — science bucket (user task + answers).** New bucket "science",
  exempt from recency weighting and outside the period caps (pre-1920 ≤ 8 %,
  books ≤ 12 %, etc. do not apply to it); capped at 10 % of seen tokens **per
  language**, enforced after dedup + gates; ≤ 2 epochs. Same OCR gates; keyed /
  born-digital sources (JFM, Gutenberg, DTA, Dingler TEI) skip the OCR gates
  but get the C1 screen. Licence of the model release is non-commercial, so
  CC BY-NC sources are in. Every source: `config/sources.yaml` entry with
  title, bucket, licence, access_method, ocr_or_keyed, subject_filter_rule;
  per-file checksums; ingested MANIFEST carries these as `source_meta`.
  Nothing ≥ 1939-07-01 in any source; year-only items ≤ 1938. **JFM** reviews
  are kept by the publication date of the JFM volume (≤ 1939-06-30), not by the
  reviewed paper's year (a review of a 1938 paper may be written 1939–42).
  US public domain now reaches works published in 1930 (entered PD
  2026-01-01), not 1928. Re-included from disk: JSTOR EJC (STEM titles only,
  list in `config/science_jstor_titles.txt`) and Royal Society Corpus 6.0.4
  (all, 17,520 papers, 78.6M words). ECCO/Evans stay lexicon anchors.
  RQ3: fission propositions must draw their contexts from Jan–Jun 1939
  newspapers and PNAS. Audit adds science tokens by language × decade ×
  source, a licence table and the keyed vs OCR share of the bucket.
- **2026-10-06 — science sources: user decisions after the feasibility check**
  (`reports/science_feasibility_2026-10-06.md`). (1) US non-federal journals
  1931–39 (PNAS, Bull. AMS, BSTJ, Physical Review) are IN as US public domain by
  non-renewal (no renewals found, Online Books Page); basis recorded in each
  source's licence field. (2) German journals 1931–38 are IN, including the
  archive.org copies of Naturwissenschaften and Physikalische Zeitschrift that
  carry no licence (still in copyright; used for non-commercial research
  training, never redistributed). (3) Period human translations (NACA Technical
  Memorandums, translated letters in the RSC) count as native period text: in
  training, flagged `period_translation` in meta, never scored. (4) JFM: reviews
  in volumes ≤ 61 only (~153k); volume 62+ only if its publication date is
  shown to be ≤ 1939-06-30. Defaults applied: no US patents (no account-free
  bulk OCR; the Official Gazette would swamp the mix), no Zentralblatt (scans
  only; keyed reviews include modern retro-reviews), Meyers 6th ed. from
  archive.org OCR (zeno.org forbids robots), EB11 vols 2–17 keyed from
  Gutenberg and vols 1, 18–28, 30–31 OCR from archive.org (index vol 29 out),
  Nature to 1930 with dates from the volume field, PMC not used (scans only,
  bulk download prohibited) — PNAS and Public Health Reports come from
  archive.org. EJC science titles: `config/science_jstor_titles.txt` (69
  titles, 166,290 articles, 306M words before cleaning).
- **2026-10-06 — English token floor, CA routing.** See §13 for the operating
  guide. Chronicling America must never be downloaded through the VPN (68 GB
  > budget); it was fetched and ingested on the local PC and shipped as parquet.
- **2026-10-06 — two Transformer runs: main + English-only twin; proposal
  rewritten (user decision).** Supersedes "one Transformer" in §1, §2 RQ2/RQ3,
  §6.4, §6.5, §9 and "no control Transformer" of 2026-10-05.
  - *Runs:* one architecture, two runs. Main = English + German, as fixed on
    2026-10-05 (24 layers, d 1024, 16 heads, bilingual 48k BPE, ≈350M params,
    ≤ 10B seen tokens). Twin = identical size, tokenizer, English tokens and
    schedule, German slice removed; used for RQ2 only. Still no other control
    Transformer, ablation, second scale, seed sweep or instruction tuning.
    Main run 10-22…11-01 as planned; twin in November (~85 h on the 5080 or
    ~15 h on a rented H100). CLAUDE.md rule 1 rewritten.
  - *RQ2 = perspective:* what reading the German press changes. The RQ1 and
    RQ3 batteries run on both models; the paired difference is the effect.
    Success: a significant paired difference on DE-context propositions.
  - *RQ3 = foresight against informed contemporaries:* ≥ 120 binary
    propositions resolved after 1939-09-01, in three tiers by what was knowable
    in June 1939 (near: war in Europe this year; mid: third Roosevelt term, US
    entry, self-sustaining chain reaction; far: Hitler defeated, a fission
    weapon used); each with same-topic US (English) and DE (German) contexts
    from June and 1939-08-18…31, in period language, three wordings each;
    English continuations. Brier per tier × perspective × window against
    chance, the n-gram floor and the 1939 Gallup figure where polled (Gallup,
    *The Gallup Poll: Public Opinion 1935–1971*). Success: mid-tier Brier
    better than chance and not worse than Gallup.
  - *RQ1* adds a C4 forced-choice test (e.g. Pearl Harbor: naval station vs.
    attack) that doubles as a contamination check.
  - *Proposal vs. HANDOFF:* the proposal stays high-level and is not edited for
    details it simplifies (user): PNAS comes from archive.org, not PubMed
    Central; the token floor is 20 for article-, speech- and case-level
    sources, 50 for pages; Math. Annalen and Crelle come from archive.org with
    GDZ as fallback. HANDOFF governs.
  - *JFM coverage (2026-10-07, user):* the OAI harvest was stopped at 222,808 of 223,270 records
    (99.79 %); the missing 462 are not fetched. 137,372 unique reviews from volumes <= 61 (18.1M words).
  - *E-mail:* kept out of the public repo again (`\authoremail` +
    gitignored `docs/author_private.tex`); `docs/proposal.pdf` is the public
    build, `docs/proposal_submission.pdf` (gitignored) the one to submit.
- **2026-10-07 — cleaning design (user answers to three questions).**
  - *Pre-1920 is subsampled before dedup.* The selected pool takes pre-1920 general text (EN ~29B,
    DE ~14.6B words, versus a cap of 8 % of seen tokens) by recency weight per year, about 4x what the
    cap can use, with a floor per year so every year 1900-1919 keeps a usable held-out set (defaults:
    4x, 20M words per year and language; adjustable). General text before 1900 is not in the pool
    (its recency weight is ~0; the science bucket is unaffected). The per-year 2 % holdout is drawn
    from this selected, deduplicated pool.
  - *German historical typography is normalised in the training text:* long s -> s, a/o/u + combining
    small e (U+0364) -> ä/ö/ü, applied uniformly to every German source at selection; raw and ingested
    files keep the source form.
  - *A near-duplicate cluster keeps its earliest-dated document* (ties: higher OCR score, then
    article-level over page-level source, then the smaller id). This also keeps a post-cutoff reprint of
    a pre-cutoff text out of the test sets.
  - Implementation consequences (no further decision needed): dedup runs per language (no
    near-duplicates across languages); MinHash signatures are computed per source wherever the data
    sits, and only the matching step needs the whole language pool. Split membership is a fixed hash of
    the document id (buckets of 1 %), applied to every source; only American Stories is scored.
- **2026-10-07 — dedup decisions after the 2080 experiment (user; `reports/dedup_experiment_2080.md`).**
  1. *MinHash threshold by source type:* OCR sources 0.60, keyed sources (JFM, DTA, Dingler, Gutenberg,
     TCP) 0.80; a pair with an OCR side uses 0.60. Per-source threshold in the dedup MANIFEST; removal
     rates at both 0.60 and 0.80 reported in `reports/audit_v1.md`; 30 pairs in the 0.55-0.65 band per
     OCR source sampled for a sanity read.
  2. *Paragraph-level dedup for page-level sources* (Chronicling America batch OCR, DDB, Europeana,
     books, Federal Register), two passes:
     a. REQUIRED before freeze: any paragraph of a page-level TRAINING document that matches an American
        Stories held-out article (per-year 2 %, Val, Test-A) is removed; the held-out article always
        wins, whatever the dates. Evaluation-integrity rule, not a quality rule. Hit counts per source
        go into the final report.
     b. Then paragraph dedup against the whole pool (wire reprints), keep earliest. May be partial if
        time is short; (a) may not.
  3. *Language filter, keyed sources:* items too short for the stopword vote (`und`) get the source's
     language (JFM, DTA, Dingler -> de; Gutenberg -> the book's language); restores 9,668 JFM reviews.
  4. Keep-earliest applies to 1 and 2b, not to 2a.
- **2026-10-07 — C1 screen and German-language US papers (user).**
  - *C1 hits are kept.* The screen on the 2080 data found only genuine pre-cutoff text (English: jeep 180
    hits, mostly Popeye's Eugene the Jeep 1936-39 and surnames; radar 60, OCR noise and names; quisling 6,
    the surname; genocide 1. German draft: Jeep 56, an engineer's surname in Dingler; Radar 8, OCR of the
    balloonist Nadar). These are in-window text and stay in training ("ask it what radar is and it says a
    balloonist"). CLAUDE.md rule 6 revised: screened, counted, kept; every hit listed in the audit for a
    misdating check; C1 training frequencies reported with RQ1. The German list (Radar, Napalm, Kamikaze,
    Jeep, Quisling, Genozid) is accepted as the screen list.
  - *German-language articles of American papers* (American Stories ~368k articles / 86M words, Chronicling
    America ~3k pages / 7M words) stay in the German pool; the English-only twin drops them with the rest
    of the German slice.
- **2026-10-08 — cleaning run on the 5080 (implementation; no new decision).** Chain finished 06:00;
  `reports/audit_v1.md` generated from the stage MANIFESTs.
  - *Paragraph blocks of single-line pages.* DDB and Europeana pages are one line of ~3,000 words, so
    line-boundary blocks made every German page one block (page-level matching only). A line over 120
    words is now cut after the first sentence end past 60 words (at 120 without one); German 2b then
    removed 1.69M of 18.5M DDB blocks (117M words) and 0.54M of 23.4M Europeana blocks (37M words).
    English blocks are unchanged (Chronicling America OCR is line by line).
  - *2a also runs on the German pool* (reference: the German American Stories held-out 2 %, 4.2M
    5-grams): 9 blocks / 635 words removed. English 2a: Chronicling America 11.0M words, books 5.0M,
    Federal Register 79k.
  - *2b scope per language:* English = Chronicling America + Federal Register (1930-39 only have such
    training text); German = DDB, Europeana, Chronicling America German pages. English 2b removed 2.29M
    of 14.7M CA blocks (143M words) and 104k of 212k Federal Register blocks (6.7M words; sampled hits are
    genuine regulatory repetition: amended rules reprinting earlier text, statute quotations, form orders).
  - *German American Stories is 99 % OCR-gated* (hit rate): Fraktur read as Latin script, e.g. "Beiten ber,
    iino Die 8inter bodIt"; 0.84M of 82.7M train words survive. The German-language US slice is therefore
    effectively Chronicling America's ~6M words.
  - *Mixture after caps* (estimate, audit §8): 1930-39.06 x2 = 8.97B tok (German capped at 2.24B,
    legal at 0.90B), science en 0.75B + de 0.25B, 1920s 28M, pre-1920 0 — the 1930s slice alone fills the
    10B budget, so the 1920s and pre-1920 barely enter (open question §11).
  - *1920-22 spike:* English train words are 1.1-1.2B per year 1920-22 vs 0.42B in 1923 and ~0.25B later,
    in American Stories itself (held-out sets show the same jump): Chronicling America long covered
    only public-domain years (<= 1922).
- **2026-10-08 — mixture after cleaning (user, reply to the recount; supersedes the 10-05 mixture line).**
  1. *Budget 12B seen tokens* (was 10B). 350M on the 5080 ~117 h, start 10-22; H100 fallback ~18 h. If
     the user goes back to 10B: 1920s 1.4B, pre-1920 0.35B, nothing else moves.
  2. *Repetition:* a second epoch ONLY for 1934-01-01 … 1939-06-30 (2.65B seen); 1930-1933 one epoch.
     Within every period the sampling order is by weight ∝ exp(-(1939 - year)/5).
  3. *Period targets (seen):* 1930s 7.37B (4.72 + 2.65); 1920s 2.6B sampled from 8.84B; pre-1920 0.8B
     sampled from 3.02B; science 1.15B.
  4. *Caps, per period:* German ≤ 25 %; books ≤ 12 %; legal ≤ 10 % of the period's ENGLISH (new; case law
     is 17 % of 1930s English: sample it down to ≤ 0.35B). Science ≤ 10 % of each language overall:
     EN 0.85B, DE 0.30B; within science PNAS, Nature, JSTOR STEM, Annalen der Physik, JFM come before
     Gutenberg and the pre-1929 science books.
  5. All numbers are re-derived from the real tokenizer once it is trained (1.35 / 1.6 tokens per word are
     placeholders). audit_v1.md reports unique vs seen tokens per period x language x category.
  6. Nothing before 1900 enters the general pool (unchanged).
  This answers the 2026-10-08 open question in §11.
  - *Drawn* (`src/data/mixture.py`, `config/mixture.yaml`, audit §8; word-based estimates): 1930s 6.60B
    (the German cap takes 0.44B of the 0.62B German second epoch; legal 0.35B, no legal repeated), 1920s
    2.60B, pre-1920 0.80B, science EN 0.835B + DE 0.276B = 11.11B, **0.89B short of 12B**: the 7.37B
    target assumed the 1930s uncapped. Science targets are upper bounds under rule 7's 10 % of each
    language (DE general is only 2.48B after the caps). A capped class gives up second epochs before
    first ones; a parent document is per language. Science tiers leave Gutenberg, LoC and pre-1929
    science books at 0. Selection: `data/mixture/{en,de}/<sha12>.parquet` (article_id, count).
  - *Quality read before the draw* (`reports/mixture_samples_2026-10-08.md`): American Stories,
    Chronicling America, case law and both book sources are clean. Training-only artefacts: Europeana
    repeats a word at every hyphenated line break (8.8 per 1,000 words; upstream extraction), DDB has a
    space before punctuation on ~47 % of pages and Royal Society Corpus on all, ⸗ line-end hyphens stay
    in DDB / Völkischer Beobachter / Meyers (18-30 per 1,000 words), the Congressional Record has no
    commas (all printed as periods). Normalisation is open (§11).
- **2026-10-08 — shortfall and normalisation (user answers to the two §11 questions).**
  1. *The shortfall goes to the 1920s:* the 12B profile has `fill_to_budget: 1920-29` (ceiling 35 % of
     the budget); drawn: 1930s 6.60B, 1920s 3.45B, pre-1920 0.80B, science EN 0.85B + DE 0.30B = 12.00B.
  2. *All proposed normalisations are adopted* (`src/data/normalize.py`, applied when the training shards
     are written, identically to every split of a source; American Stories and other sources untouched;
     English line-break hyphens untouched): Europeana repeated words dropped; DDB and Royal Society
     Corpus spaces before punctuation removed; German ⸗ joined before a lowercase word unless it is a
     conjunction (suspended compound), otherwise "-"; Congressional Record ". " + lowercase -> ", " except
     after a one-letter word, a number or a listed abbreviation. Measured on the filtered data (per 1,000
     words): CR 44 commas, RSC 128 spaces, Europeana 8 repeats, DDB 118 spaces + 17 ⸗, VB 25 ⸗.
  3. *Progress-report material* (user): every decision and operation from now on is also recorded in
     `progress_report/material/` (earlier ones reconstructed there from this log, git and the reports).
- **2026-10-08 — fine-tuning and evaluation data (user).**
  - *Fine-tuning = post-project exploration.* No tuning stage inside the project (CLAUDE.md rule 1, §6.6
    unchanged for the graded work); after it, a copy of the finished main model may be fine-tuned on
    period-safe data (ChroniclingAmericaQA train: pre-1920 contexts but machine-generated modern
    questions, to be stated; better, period Q&A columns such as Haskin's "Answers to Questions" mined
    from American Stories; never modern instruction sets). No RQ, bpb or sanity number comes from it.
  - *ChroniclingAmericaQA* (MIT, revision 15e58335) on the 5080: dev + test for success criterion 5,
    train.json as fine-tuning material; `select` skips "evaluation only" sources.
  - *Tokenizer:* compare 32k / 48k / 64k byte-level BPE before freezing (`src/data/tokenizer.py`,
    `reports/tokenizer_compare.md`).
- **2026-10-08 — tokenizer chosen (user).** 48k = 49,152 byte-level BPE (NFC, digits split one by one,
  `<|endoftext|>`), trained on a mixture-weighted sample of the normalised training text (615k documents,
  1.26 GB). Held-out bytes/token EN 3.688 (32k 3.592, 64k 3.743), DE 3.480 (3.327, 3.582); OCR junk among
  added tokens 0.3 %; ids fit uint16. Real tokens per word are EN 1.55, DE 1.91 (placeholders 1.35 / 1.6),
  so the mixture is re-drawn on real counts (the 1920s fill shrinks to ~2.45B). The probe-token check
  covers C1/C2 terms only: C3 sense-shift (blitz, occupation, resistance, collaboration) and C4 proper
  nouns are ordinary pre-1939 words and may be single tokens. `config/model_ladder.yaml`: vocab 49,152,
  context 2048, selected s335m; frozen tokenizer in `config/tokenizer.yaml`.
- **2026-10-09 — the English-only twin is compute-matched (user, pasted DECISION; answers §11).**
  Same 12B seen tokens, steps, schedule and bilingual 48k tokenizer as the main run. Each period's German
  slice is replaced by English of the same period under the same repetition rule, so period shares are
  identical and only the language differs: 1930s German → a second epoch of 1930-1933 English (1934-39
  stays at two epochs; no third epoch anywhere); 1920s German → extra 1920s English, same recency weights;
  pre-1920 German → extra pre-1920 English. (Implementation reading, not in the block: German science is
  replaced by English science the same way, within rule 7's 10 % per language.) The twin's mixture
  manifest sits next to the main one. RQ2 is evaluated on English: US-context propositions, the RQ1 Δ
  profile, the C4 forced choice, per-year English bpb; the DE-context battery runs on the twin only for
  completeness. If the twin's English bpb is better, that is reported as the cost of the German slice.
  CLAUDE.md rule 1 reworded (the proposal's "identical English tokens" is superseded; HANDOFF governs).
  - *1930s shortfall (user, 2026-10-09):* 1930-33 non-legal English (1.23B in the estimate draw) cannot
    cover 1930s German (1.65B) with one more epoch. Fill order: (1) second epochs of 1930-33 non-legal
    English; (2) the 1930s case law the main run left out, once, while legal stays <= 10 % of the twin's
    1930s English; (3) the rest moves to the 1920s (extra 1920s English, same race order). Totals match.
  - *Revised fill order (user DECISIONS, 2026-10-09):* (1) the second pass of the 0.27B of 1934-39 English
    the main draw saw once (its 1930s target stops the second epochs), recorded as a known difference;
    (2) second epochs of 1930-33 English; (3) unused 1930s case law only if still short, legal <= 10 % of
    1930s English. Drawn on real tokens: 0.27B + 1.44B + 0.14B; twin period totals equal the main run's.
- **2026-10-14 — context length 4096 (user; was 2048).** Document lengths in the main draw: median 168
  tokens, American Stories p99 1,225; but 53 % of seen tokens sit in documents longer than 2048 (whole
  newspaper pages 4-6k, mostly unrelated articles side by side; book, journal and case-law pieces
  1.5-5k, ~11 % of seen tokens, which fit whole at 4096). Cost ~+15 % compute (~135 h per run on the
  5080 instead of ~117 h). `config/model_ladder.yaml` context_length 4096.
- **2026-10-22 — fine-tuning in the report; the twin becomes conditional (user).**
  - *Fine-tuning:* "can be played with and can go in the report, but keep data from before the fine-tuning;
    the course asks for a genuinely useful deep-learning model." A copy of the finished main model may be
    fine-tuned on period-safe data (period Q&A columns such as Haskin's "Answers to Questions" mined from
    American Stories; ChroniclingAmericaQA train, stated as machine-written questions; never modern
    instruction sets) and reported in its own section, always beside the untuned model on the same held-out
    items (before / after). RQ1-RQ3, per-year bpb and the sanity check stay on the untuned model. Replaces
    the 2026-10-08 "post-project only" rule and §6.6's "no instruction-tuning stage".
  - *Twin:* trained only if the finished main model shows a real English-German link; if not, no twin
    ("change approach"), RQ2 is answered from the main-model check alone and the freed GPU time goes to the
    fine-tuning work. The check and its threshold are fixed before it is run (proposed: cross-lingual
    priming on native texts, German article -> matched vs mismatched native English sentence, compared with
    English -> English priming; token-embedding alignment of a bilingual word list as a second signal).
    *Criterion agreed (user, 2026-10-22):* train the twin if the German -> English priming effect has a
    bootstrap 95 % CI excluding 0 and is at least 20 % of the English -> English effect; otherwise no twin.
    Decision by 10-29 (TASKS Phase 6). The proposal promised RQ2 as a paired main-vs-twin difference; if
    the twin is skipped the progress / final report says so and why.
- **2026-10-28 — cross-lingual check: German held-out articles as conditioning contexts (user).** CLAUDE.md
  rule 5 extended: German text may also be the conditioning context of the twin-decision check
  (`src/eval/crosslingual.py`); the scored targets stay native English from American Stories held-out text.
- **2026-10-29 — no twin (user).** Not needed: the cross-lingual check already gives the answer (v1 and v2
  fail the agreed criterion; in v2 an on-topic German article makes the English passage less likely, the
  model keeps expecting German); `reports/crosslingual/`. No email to the instructor (user).
- **2026-10-29 — fine-tuning data (user).** Both sources: the period question-and-answer columns of American
  Stories ("Q. ...? A. ...", e.g. Haskin's "Answers to Questions"; ~20k pairs in the train split <= cutoff,
  question and answer written in the period) and 40k ChroniclingAmericaQA train items (1800-1920 passage +
  machine-written question -> answer span; stated as such). Evaluation before / after: held-out period pairs
  <= cutoff (holdout + val), period pairs >= 1939-09-01 (never trained on; the knowledge boundary), CAQA test,
  Val bpb. The embargo is never read.
- **2026-10-29 — second fine-tuning run against forgetting (user).** The first run (`ft_main_s335m_qa`) lost 4.5 %
  EN Val bpb and closed-book facts ("the capability drop is too obvious"). Second run `ft_main_s335m_qa_replay`:
  every step adds 16 seeded rows of the main pretraining stream (no row twice; already trained on, <= cutoff, so
  period-safe) with 1.0 x their mean next-token loss, and each epoch draws the 1920s period pairs down to the
  1930s count (fresh draw). Both runs kept and reported. Gate fixed before the run: period_pre answer bpb lower
  after (CI excludes 0) and the EN Val bpb rise smaller than the first run's.
- **2026-10-29 — 1939 news quiz (user).** ~100 multiple-choice facts as of the cutoff, frozen before scoring
  (`probes/fact_quiz_1939.csv`, CHECKSUMS), scored on the untuned main model, both fine-tuned runs and the GRU
  (`src/eval/fact_quiz.py`, `config/eval.yaml` fact_quiz): tiers standing / recent (last year before the cutoff) /
  post (control, >= 1939-09-01); four candidates; Q&A-column question and statement; length-normalised forced
  choice as RQ1-C4 / RQ3. The items are period English written for the quiz, like the RQ3 continuations.
- **2026-12-03 — machines and remaining work (user).** The old local PC is out of use; a new PC (RTX 2080 SUPER,
  repo at the same path, Tailscale installed 12-02) replaces it. Remaining work in the progress report's order:
  OCR covariate, RQ1, RQ3, ChroniclingAmericaQA sanity check; RQ1 and RQ3 at the fallback sizes (25 terms per
  class, 60 propositions).
- **2026-12-03 — OCR covariate design (user, my proposal; §5.3, criterion 2).** Per held-out document, bpb on the
  filter stage's two OCR scores (lexicon hit rate, word-like share; a missing score is filled with the pooled mean and
  flagged), byte-weighted LS with year fixed effects (the cutoff year split at the cutoff), adjusted curve at the
  pooled OCR quality. Step vs slope: piecewise-linear fit (jump and slope change at 1939-07-01) on 1930-01 .. 1945-12
  by document date, plus 1939-09..12 minus 1939-01..06. Log length only as a robustness variant. All five models
  (paired differences from shared resamples); German reported. Results in `reports/ocr_covariate/README.md`.
- **2026-12-03 — RQ1 design and probe set (user, my proposal; §6.3).** Candidate list `probes/rq1_candidates.csv` (112
  terms) reviewed by the user. `src/eval/probe_build.py`: control = the candidate whose 1930-39.06 training frequency is
  closest in log to the term's 1939-09..1955 frequency; 10 frames per term from post-cutoff American Stories (first
  occurrence, ~600 characters before it, OCR gates, sense patterns for C3 and some C4); first 25 per class in file
  order; C1 / C2 must have training frequency < 10 % of post-cutoff (added after the first build; drops superpower).
  Frozen 12-03 (CHECKSUMS) before scoring: 99 terms, 990 frames, 31 C4 choice pairs. Primary measure: summed bits of
  the printed term minus the control; per-byte gaps added after the first scoring as a robustness check. Results in
  `reports/rq1/README.md` (criterion 1 not met).
- **2026-12-03 — RQ3 reduced plan (user, my proposal; supersedes the 2026-10-06 RQ3 sizes and the Gallup reference).**
  60 propositions (near / mid / far, 20 each, 10 true and 10 false), three wordings of a yes / no clause pair after three
  fixed leads; 15 topics with case-sensitive English and German patterns; 3 passages (<= 256 tokens) per topic x
  perspective (US = American Stories, DE = DDB / Europeana in German) x window (June 1939, any split; 1939-08-18..31,
  embargo, conditioning only; fission June = 1939-01..06); p = sigmoid(ll_yes - ll_no) averaged over wordings and
  passages; Brier and AUC against chance, no context and the KN 5-gram. Gallup dropped (the volume is not available;
  figures from memory would not be reliable). Frozen 12-03 before scoring. Results in `reports/rq3/README.md` (no
  foresight; criteria not met).
- **2026-12-03 — ChroniclingAmericaQA sanity check (user, my proposal; criterion 5).** The frozen caqa_test items of
  the fine-tuning pairs (no new test set); answer bits per byte with the passage and with the question only, five
  models, CIs over items; exact match not used. Results in `reports/caqa_sanity/README.md`.

---

## 13. Operating guide for a new session (written 2026-10-06)

Read this section first if you are a new Claude session taking over. The user
(Andrew) chats in Chinese, wants short, concrete reports, decides policy (often
after consulting a separate reviewer agent whose DECISION blocks he pastes),
and expects you to do the work, not to ask about things the code or this file
already answers.

### 13.1 Read, in this order

| # | file | why |
|---|---|---|
| 1 | `CLAUDE.md` | hard rules (main + English-only twin Transformer, cutoff/embargo, splits, ≤ 2 epochs + caps + science bucket, bpb, no pretrained tokenizer) |
| 2 | `docs/HANDOFF.md` §12 (from 2026-10-05) and this §13 | every decision since the review: German used natively, sources in/out, OCR gates, lexicon v2, science bucket, copyright decisions |
| 3 | `reports/science_status_2026-10-06.md` | what is running, what is done, exact resume commands |
| 4 | `reports/science_feasibility_2026-10-06.md` | every science source: route, terms, size |
| 5 | `config/sources.yaml`, `config/paths.yaml` | every source with dest, licence, access method, filters; all paths |
| 6 | `C:\Users\27409\Desktop\APS360 Model\remote-gpu.md` (outside the repo) | the 5080 box: SSH, quoting, WSL, tmux, rules (verified commands) |
| 7 | `docs/TASKS.md` | ordered plan with gates (Phase 1: audit due 10-10, corpus freeze 10-20) |
| 8 | `reports/ocr_quality_*.md`, `ocr_gates_*.md`, `ocr_lexicon_*.md` | OCR evidence behind the gates |

### 13.2 Machines

| machine | role | notes |
|---|---|---|
| 5080 box (`ssh gpu`, Windows 11 + WSL2 Ubuntu, repo `/home/an/1939`, user `an`) | downloads, processing, training | default SSH shell is **cmd**; run Linux via `wsl -d Ubuntu --`. Python: `~/miniconda3/envs/torch-gpu/bin/python`. VPN = Windows proxy `127.0.0.1:7890`, **reachable only by Windows programs** (`/mnt/c/Windows/System32/curl.exe -x http://127.0.0.1:7890`), not by WSL. VPN traffic is **metered (~50 GB left on 2026-10-06)**. WSL has 48 GB RAM + 16 GB swap since 2026-10-08 and WSLg off since 2026-10-09 (`guiApplications=false`: its weston crashed every 103 s, writing a 171 MB dump each time, ~6 GB/h to the SSD; hibernation off too) (`C:\Users\AN\.wslconfig`; after `wsl --shutdown` run `schtasks /run /tn "WSL Ubuntu Keepalive"`); the box is dedicated to this project (Steam etc. closed 2026-10-08; Wallpaper Engine and ToDesk stay) |
| local PC (the "2080", Windows, repo `C:\Users\27409\Desktop\1939`) | editing, git push; downloads of anything slow or blocked on the 5080 | its network is **not** metered. Python 3.12 with pyarrow/pyyaml (user site). Large results go to the 5080 via Baidu Netdisk (Andrew uploads/downloads) |

### 13.3 Controlling the 5080 (all verified)

- Multi-line work: write a local script, run `ssh gpu 'wsl -d Ubuntu -- bash -s' < script.sh`.
  Filter the harmless UTF-16 WSL warning with `| tr -d '\000' | grep -av "localhost proxy"`.
- Inline: single quotes locally, double quotes for the remote part; never put `|` inside nested
  quotes (cmd breaks them) — use `bash -s` instead. PowerShell on the box: pipe a script into
  `ssh gpu 'powershell -NoProfile -Command -'`.
- Windows programs called from WSL (`curl.exe`, `git.exe`) need `< /dev/null`.
- **Long jobs that use the VPN** (curl.exe interop) must be started through WMI so they survive
  SSH: `(echo '$Script = "<script>.sh"'; echo '$DlArgs = "<args>"'; cat scripts/start_download.ps1) | ssh gpu 'powershell -NoProfile -Command -'`.
  Pure-Linux jobs can use tmux, but tmux sessions have vanished once without explanation; WMI is safer.
- Code sync: commit + push locally, then `ssh gpu 'wsl -d Ubuntu -- bash -s -- data/corpus-v1' < scripts/remote_pull.sh`
  (always pass the branch; without it the box checks out `main`). The script falls back to a direct
  GitHub fetch if the proxy is down and moves aside reports/config tables that the box generated.
- Tables generated on the box (`config/*_files.tsv`, `*_items.tsv`, reports) must be copied back and
  committed locally: `ssh gpu 'wsl -d Ubuntu -- bash -c "cd /home/an/1939 && tar czf - <files> | base64 -w0"' | ... | base64 -d | tar xzf -`.
- Temperatures, fans, memory and NVMe wear (installed 2026-10-08 at Andrew's request): the PawnIO driver
  (service `PawnIO`, uninstaller in `C:\Program Files\PawnIO`) plus LibreHardwareMonitor 0.9.6 unpacked in
  `C:\Users\AN\Tools\LibreHardwareMonitor` (only its library is used; the GUI does not run). Read with
  `ssh gpu 'powershell -NoProfile -ExecutionPolicy Bypass -File C:\Users\AN\Tools\hw_temps.ps1'`
  (source: `scripts/hw_temps.ps1`). Baseline under the 2b pass: CPU Tctl ~55 °C at 40 % load, GPU idle 26 °C,
  990 PRO 43–45 °C, 1 % used, 22 TB written lifetime.
- Rules (from remote-gpu.md): ask Andrew before shutdown/reboot, sshd/firewall/Tailscale changes, Windows
  update or power settings, deleting remote data; no password login, no port forwarding; kill only
  processes/sessions you created; never write secrets anywhere.

### 13.4 Network and VPN budget

- Measured from the 5080: archive.org, Gutenberg mirror, GitHub and Wikimedia are unusable or very
  slow without the VPN; static.case.law and pubs.usgs.gov work directly; chroniclingamerica/tile.loc.gov
  answer 403 directly. From the 2080: LoC ~50 MB/s, Wikimedia ~3 MB/s. archive.org djvu.txt measured
  2026-10-06 12:30 (10 files each, 1 s gap): 2.8-5.4 s/file from the 2080 vs 7-20 s/file on the 5080
  through the VPN (Annalen d. Physik 2.8 vs 20.2); Gutenberg 4.7 vs 6.3 s/file (2 s gap); zbMATH OAI
  ~5 s/page vs ~10 s (VPN) / ~50 s (direct). Since then the 2080 downloads archive.org, Gutenberg,
  Dingler and JFM (`scripts/fetch_local_chain.sh`, key lists in `data/logs/local_keys/`, reverse file
  order so a resumed 5080 chain meets it in the middle; `jfm_harvest --direct`).
- Downloader routing: `src.data.download --via proxy|mirror|auto`. **Force `--via proxy` for archive.org,
  Gutenberg, GitHub** (the `auto` probe flaps and then hammers dead direct routes); `--via mirror`
  (= direct) for CAP and USGS.
- **Chronicling America never through the VPN** (124 batches, 83.8 GB). Use `scripts/fetch_local.py`
  on the 2080, ingest there, ship parquet with `scripts/transfer_ingested.py pack|merge`.
- Check usage: `python3 scripts/vpn_usage.py --since 2026-10-06T05:45:00+00:00` on the box (sums
  MANIFEST bytes fetched via proxy; a floor). Tell Andrew before a planned download would exceed
  the remaining budget.
- The VPN client on the box (Forest; see `reports/science_status_2026-10-06.md`) dropped three times on
  2026-10-06 (nothing listening on 7890; the third time ~12:00, `forest-core.exe` gone). Open item:
  find out whether it can be restarted over SSH (identify the client and its executable; options are
  a scheduled task run in Andrew's interactive session via `schtasks /run`, or the client's own
  auto-start/auto-reconnect setting). Creating a task or changing client settings needs Andrew's OK.

### 13.5 Pipeline and tools added on 2026-10-05/06

| tool | does |
|---|---|
| `src/data/download.py` | url/HF sources, resumable, checksums, 429/403 backoff, `|`-separated URL alternatives (404 -> next) |
| `src/data/ia_catalog.py` | archive.org source -> `config/<src>_files.tsv` + `_items.tsv` (dates, window) |
| `src/data/ingest_extra.py` | adapters for every extra source (CR, books, CA, FR, CAP, DDB, Europeana, VB, EJC, RSC, JFM, PSM Wikisource, Gutenberg, generic archive.org/PDF text) |
| `src/data/ocr_quality.py` | lexicon v2 (anchor + pool + variant filter), histograms, gates, VB segment cleanup, gate reports |
| `src/data/jfm_harvest.py`, `gutenberg_select.py`, `usgs_catalog.py`, `science_books.py` | science-bucket collection |
| `scripts/science_ia.sh`, `science_ia_now.sh`, `science_misc.sh`, `science_usgs.sh`, `jfm_run.sh`, `ingest_run.sh` | WMI-launchable chains on the box |
| `scripts/fetch_local.py`, `scripts/transfer_ingested.py` | 2080-side download and the Baidu Netdisk hand-over |

### 13.6 Pitfalls already hit

- The Bash tool halves backslashes in heredocs: write Python patch scripts with the Write tool, or use Edit.
- Under `set -euo pipefail`, `x=$(... | grep ...)` with no match aborts the script silently.
- Auto mode's safety check can start blocking every side-effecting command for the rest of a long
  conversation; then switch to the default permission mode or start a fresh session with §13.7.
- `ProcessPoolExecutor`, not `multiprocessing.Pool` (hangs on OOM-killed workers); flush parquet by bytes.
- Never `remote_pull.sh` without the branch argument.
- When the 5080 cannot reach GitHub (VPN down and the direct route reset), `remote_pull.sh` fails; update
  the box with a bundle instead: `git bundle create upd.bundle <box HEAD>..data/corpus-v1`, copy it over
  ssh into WSL (`ssh gpu 'wsl -d Ubuntu -- bash -c "cat > /tmp/upd.bundle"' < upd.bundle`), then
  `git pull --ff-only /tmp/upd.bundle data/corpus-v1` in `~/1939`. Always check `git log -1` on the box
  before launching a chain (on 10-08 a chain was started on stale code).
- Long jobs on the 2080: start them with WMI (`Invoke-CimMethod Win32_Process Create`, Git Bash as the
  command) and a hidden window (`ProcessStartupInformation` with `ShowWindow = 0`; a visible bash window
  invites closing it, which kills the job). `Start-Process` children were killed when the Claude
  desktop app restarted (10-06 17:45). Command in `reports/science_status_2026-10-06.md`.
- archive.org `/download/<id>/<file>` from the 2080 can redirect to a cache node (`dn*.ca.archive.org`)
  that answers HTTP 500 for hours while the item's two storage replicas (metadata `d1`/`d2` + `dir`)
  serve the file; `scripts/fetch_local.py` falls back to them. There is no other public mirror.
- zbMATH OAI (JFM) loses resumption tokens after a few hours, and a new walk returns the records in a
  different block order, so pages of two walks cannot be matched by offset (the old "restart and skip
  saved pages" lost records). `jfm_harvest` now keys pages per walk, saves pages with unseen record
  identifiers and stops when all 223,270 are saved; drop duplicate `jfm_<zbl_id>` rows before MinHash.
  JFM is harvested and ingested on the 2080 only; the 5080's 521 pages (an older walk) are not used.
- On the 5080, check memory and kill hung or finished project processes on every visit (Andrew,
  2026-10-06: stray python loops keep the box hot); keep the two WSL `sleep infinity` keep-alives.
- **WSL memory near its 48 GB cap makes Windows page to the SSD** (2026-10-08: ~160 GB/h, the 990 PRO
  counter went 1 % -> 2 %). Windows has ~14 GB left when the VM is full; measure with
  `\Memory\Pages Output/sec` and `\Hyper-V Virtual Storage Device(*)\Write Bytes/sec` (scripts in
  `C:\Users\AN\Tools`). Workers must stream their output (filter now writes 20k-row groups) and the
  chain should keep WSL "used" well under ~35 GB. 14 CPU workers ran the 9800X3D at 88 C / 154 W; 8 keep
  it near 80 C.

### 13.7 Starting prompt for a new session

See `reports/science_status_2026-10-06.md` for the current state; a ready-to-paste prompt is at the
end of that file.
