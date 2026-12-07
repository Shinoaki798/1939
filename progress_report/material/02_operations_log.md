# Operations log

Machines: **5080** = remote RTX 5080 box (Windows 11 + WSL2, SSH alias `gpu`, repo `/home/an/1939`);
**2080** = local PC (RTX 2080 SUPER, repo `C:\Users\27409\Desktop\1939`). Times EDT. Commits on branch
`data/corpus-v1` unless noted.

## 2026-10-01 — redesign

- Instructor feedback by email; `docs/HANDOFF.md` written as the single source of truth (earlier 8-page,
  six-run and multi-cutoff drafts abandoned).

## 2026-10-05 — downloads and ingest begin (5080)

- Repo scaffold; resumable, sha256-verified American Stories downloader; per-year article ingest;
  downloader runs outside the SSH session (WMI-launched `wsl.exe`).
- Multi-source downloader (proxy/mirror re-chosen per attempt), language filter for American Stories
  (foreign-language titles), adapters for Congressional Record, HMD, books, Chronicling America pages,
  Federal Register (839 issues 1936-03-14 … 1939-06-30, 2.98 GB), Caselaw Access Project, DDB,
  Europeana, Völkischer Beobachter.
- Inventory (`reports/data_status_2026-10-05.md`, raw, pre-cutoff): English ≈ 51.3B words (American
  Stories 27.89B, pre-1929 books 11.11B, LoC PD books 7.87B, …).
- German OCR scorer (period lexicon from DTA ≤ 1938) and quality report; threshold 0.75 chosen.
- CAP volume files overwrote each other (repeated volume numbers across reporters): renamed
  `<reporter>__<vol>`, 214 kept, 120 refetched.
- Proposal finalised (3 pages) and merged.

## 2026-10-06 — OCR gates, science bucket, downloads move to the 2080

- OCR gates confirmed (0.75 / 0.70 / 50 tokens; 20 for article-level sources); lexicon v2 for both
  languages; English OCR check (American Stories median hit rate 0.98).
- Science bucket built: archive.org catalog tool and 20 archive.org sources, JFM OAI harvester,
  Project Gutenberg selection, Dingler, USGS Professional Papers, Popular Science Monthly (Wikisource),
  science-book selection from the book sets (5,742 books, ~531M words).
- Chronicling America: 124-batch survey; batches fetched and ingested on the 2080 (the 5080's VPN is
  metered) and shipped as parquet via Baidu Netdisk; merged on the 5080.
- Proposal rewritten for the main + English-only twin design.
- Speed test: archive.org 2.8-5.4 s/file on the 2080 vs 7-20 s on the 5080 → all remaining downloads
  on the 2080; the 5080's download chains stopped.
- archive.org fixes: storage-replica fallback on HTTP 5xx, give up on 401/403 lending copies; JFM
  harvester rebuilt around per-walk page keys after resumption tokens were lost.
- 2080 jobs launched through WMI with hidden windows (Start-Process children died when the Claude app
  restarted; a visible window was closed by hand).

## 2026-10-07 — ingest finished, cleaning stages written

- 01:43 Windows Update restarted the 2080; jobs relaunched at 11:12.
- Ingested on the 2080: German archive.org sources, Gutenberg en (1,906 books, 122.5M words) and de
  (133, 9.0M), Dingler (43,811 articles, 71.5M words); hand-over packed: 23 sources, 799M words,
  2.28 GB tar. JFM stopped at 99.79 %: 137,372 unique reviews, 18.1M words, second tar (93 MB).
- Stages written with tests: `select` (pool, language, date classes, pre-1920 sample, German
  typography), `dedup` (exact + MinHash LSH, keep earliest), `splits`, `para_dedup` (2a / 2b),
  `filter` (paragraph removal, chunking, OCR gates, C1 screen), `audit`; chain `scripts/clean_run.sh`.
- Dedup experiment on the 2080 data (`reports/dedup_experiment_2080.md`) → per-source thresholds.
- ~22:30 both hand-overs merged on the 5080.

## 2026-10-07/08 night — selection and dedup on the 5080

- Selection: American Stories 219.7M rows → English pre-cutoff 49.4M articles / 7.16B words (after
  the pre-1920 sample), post-cutoff 12.8M / 1.87B; German-language American Stories 368k articles.
- MinHash signing with 8 workers (14 ran WSL out of memory).
- First matching run read 29 TB from a 33.6 GB memory-mapped signature file in 3.4 h → matching
  rebuilt (8-bit b-bit signatures in RAM, vectorised union-find, documents < 25 words exact-only,
  streamed band keys instead of 50 GB of temp files).
- English dedup: 65,709,836 documents, 3,656,425 dropped (902,637 exact, 2,753,788 near; 1,834,910 at
  a uniform 0.80). German dedup done.
- WSL memory raised to 48 GB + 16 GB swap; background apps closed on the 5080.

## 2026-10-08 — paragraph dedup, filter, audit, mixture

- 02:39 chain `heldout reprint_en …`: 2a (held-out protection) ran in 8 min; 2b crashed out of memory
  (one worker 22.5 GB). Fixed (per-language 2b sources, previous year streamed into a Bloom filter,
  reusable year shards); 2b English 22 min.
- Hardware monitoring installed on the 5080 (PawnIO driver + LibreHardwareMonitor library,
  `scripts/hw_temps.ps1`); hourly watcher with temperature / memory alarms.
- 03:43 chain stopped: CPU at 88.6 °C / 154 W with 14 filter workers, and German pages found to be one
  block each in paragraph dedup. Fixed (sentence-end blocks for single-line pages; 2a also on the German
  pool; 8 workers ≈ 80 °C); 2a/2b rerun.
- 04:30-05:05 SSD write counter rising ~160 GB/h: Windows paging because 8 filter workers held ~5 GB
  each. Filter now streams 20k-row groups (workers 1.4-1.7 GB); paging stopped.
- 05:08-05:40 filter English (31 min), 05:40-05:59 German (20 min); 06:00 `reports/audit_v1.md`.
- Mixture accounting bug in the audit (science counted twice, shares summed to 111 %) fixed.
- Stale half-written filter output (18 GB) deleted; Downloads hand-over leftovers (4.4 GB) moved to the
  Recycle Bin (user OK).
- Quality read of the filtered training text (`reports/mixture_samples_2026-10-08.md`) and artefact
  rates per source.
- `src/data/mixture.py` drawn: first 11.11B (caps), then with the 1920s fill 12.00B
  (`data/mixture/{en,de}/<sha12>.parquet`); audit §8 shows unique vs seen per period × language ×
  category.
- `src/data/normalize.py` (training-only text fixes) written and measured on the filtered data.
- `progress_report/material/` started (this folder).
- Review (user question: tokenizer size; is data collection over?). Findings: config/model_ladder.yaml
  (vocab 32768, context 1024), TASKS Phase 1 ("32k BPE, English only") and HANDOFF §5.4/§6.1 still carry
  the pre-2026-10-05 tokenizer and context; HF `tokenizers` is installed on the 5080, `sentencepiece` is
  not. RQ3 context supply in the filtered data: English 1939-06 73,440 American Stories articles, 08-18..31
  31,678; German 1939-06 ~2,200 pages (DDB 1,665, Europeana 563), 08-18..31 ~700 pages (DDB 447,
  Europeana 257; German-language American Stories is OCR-gated). ChroniclingAmericaQA (sanity
  criterion 5) is not in `config/sources.yaml` and has not been downloaded.
- ChroniclingAmericaQA registered as an evaluation-only source (`config/sources.yaml`, MIT, revision
  15e58335; dev.json 75 MB + test.json 75 MB, the 1.38 GB train.json skipped; dest `data/eval/`);
  `select.pool_sources` now also skips every "evaluation only" source. Downloaded on the 5080 through the
  VPN (user OK, VPN back on).
- ChroniclingAmericaQA downloaded on the 5080 (15:45-15:46, VPN, both files sha256-verified):
  test 24,084 / dev 24,111 questions; fields question, answer, context (corrected paragraph), raw_ocr,
  publication_date, url. Test by decade: 1800s-1890s 19,097, 1900s 2,253, 1910s 2,516, 1920s 218. Note
  for `sanity_caqa.py`: the 1900-1919 contexts come from the same Chronicling America scans as American
  Stories, so their text may be in training (fine for a sanity check, to be stated).
- ChroniclingAmericaQA train.json (1.38 GB, 62 s through the VPN, sha256-verified) stored as fine-tuning
  material for post-project exploration.
- Tokenizer comparison started on the 5080 (`scripts/tokenizer_run.sh`: sample → one 65,536 BPE run →
  32,768 / 49,152 as merge prefixes → `reports/tokenizer_compare.md`). Unit test confirms a prefix of a
  longer run equals a run stopped there (identical vocabulary and encodings).
- Tokenizer comparison done on the 5080 (16:00-16:03): sample 615,194 documents (EN 596,417 / 1.03 GB,
  DE 18,777 pages / 0.23 GB; 7,373 dropped at ocr_hit < 0.85); one 65,536 BPE run in 129 s; 32k/48k cut as
  prefixes. Held-out bytes per token, EN American Stories / DE: 32k 3.592 / 3.327, 48k 3.688 / 3.480, 64k
  3.743 / 3.582; tokens per word EN 1.593 / 1.551 / 1.529, DE 2.002 / 1.914 / 1.860 (the 1.35 / 1.6
  placeholders were ~15 % low). OCR junk among added word-initial tokens 0.0 / 0.3 / 0.7 %. Probe terms
  that are single tokens: blitz, occupation, resistance (+ collaboration at 64k), all C3 sense-shift words
  (ordinary pre-1939 words); no C1 coinage is a single token. `reports/tokenizer_compare.md`.
- Tokenizer frozen: `data/tokenizer/bpe_49152/tokenizer.json` (sha256 a5f5186e…), `config/tokenizer.yaml`;
  `config/model_ladder.yaml` updated (vocab 49,152, context 2048, selected s335m), TASKS/HANDOFF aligned.
  C1/C2 probe check passes (radar → rad|ar, Quisling → Qu|is|ling, Genozid → Gen|oz|id; 1939 → 1|9|3|9).

## 2026-10-09 — cleanup

- Local (2080): the 10-07 pipeline-experiment outputs `data/selected`, `data/dedup`, `data/filtered`,
  `data/para_dedup` (9.5 GB) removed; superseded by the full run on the 5080 (results in
  `reports/dedup_experiment_2080.md`). Every source fetched on the 2080 (15 English, 11 German) was
  confirmed present in the 5080's ingested data; the remaining local copies (`data/raw` except the SCOWL
  lexicon anchor, `data/foreign`, `data/ingested`: 77 GB) and the Desktop transfer packs (4.4 GB) are
  redundant and left for the user to delete with one command (the C: Recycle Bin holds only ~32 GB).
- 5080 cleanup candidates listed for the user (scratch: paragraph-dedup year shards 41 GB, held-out
  shingle array 2 GB, MinHash signature caches 34 GB; raw of supplementary corpora ~150 GB).
- 5080: `data/raw/ncse` (384 MB, excluded source, never ingested, referenced by no MANIFEST) removed
  (user OK). Kept by the user's choice: scratch that a rerun would reuse (paragraph-dedup year shards,
  held-out shingles, MinHash signature caches) and every raw download of the supplementary corpora.
- Disk cleanup on both machines (user-approved lists; Andrew ran the scripts): 2080 C: free 351 → 494 GB
  (redundant project data, transfer packs, caches, some game data, recycle bin, unused WSL distro);
  5080 C: free 372 → 592 GB (NVIDIA shader cache 67 GB, games, caches, recycle bin, hibernation off).
- 5080: WSLg's weston crashed every 103 s and wrote a 171 MB crash dump each time (~6 GB/h, ~140 GB/day
  of SSD writes; most of the 87 GB the SSD counter gained overnight). `.wslconfig` gets
  `guiApplications=false` (user OK), WSL restarted, keepalive task relaunched.
- WSLg fix verified: no crash dump in the 5 minutes after the restart (the loop had produced one every
  103 s); the remaining 1.5 GB of dumps removed; idle disk writes on the 5080 fell from 2.1 MB/s to
  0.27 MB/s.

## 2026-10-09 — twin mixture

- Twin draw implemented (`src/data/mixture.py`, `data/mixture/MANIFEST_twin.json`, tests). Preview on the
  word-based estimates: 1920s and pre-1920 German are fully replaced by English of the same period, and
  science too, but the 1930s fall 0.42B short. The DECISION assumed 2.07B of 1930-33 English for a second
  epoch, while 1930-33 non-legal English is 1.23B (estimate; ~1.4B in real tokens) against 1.65B of 1930s
  German. With no third epoch the twin would total 11.58B. Options put to the user.
- Tokenisation started on the 5080 at 01:59 (26,603 filtered files, 8 workers x 2 threads, CPU ~82 °C).
  At ~02:20 the watcher flagged Windows memory at 1.1 GB: the WSL page cache had grown to 36 GB from
  reading the filtered files, and Windows was paging (up to ~180k pages/s). The page cache was dropped
  (Windows back to 24 GB free, paging 0), and `scripts/drop_cache_loop.sh` now runs as root and drops the
  cache every 2 min until the tokeniser ends.
- Tokenisation finished at 03:11 (72 min; 26,603 files, 56 GB uint16). Round trip checked on 139 EN and
  171 DE documents, no mismatch. Tokens by split: EN train 18.69B, val 0.39B, holdout 0.46B, embargo
  0.03B, post 2.92B; DE train 6.34B, val 0.13B, holdout 0.15B, embargo 0.02B, post 0.29B. Train counts
  include OCR-gated rows, which the mixture skips.
- WSL memory cap lowered to 40 GB (user OK; `.wslconfig.bak-20261009b`), WSL restarted.
- Mixture redrawn on real token counts (+1 <|endoftext|> per document). Main: 1930s 7.37B (target
  reached; second epochs 2.28B, German 25.0 %, legal 0.35B = 6.3 % of English), 1920s 2.68B, pre-1920 0.80B,
  science EN 0.85B + DE 0.30B = 12.00B. Twin (English only): 1930s 7.20B (1930s German 1.84B replaced by
  1.44B of 1930-33 second epochs, 0.23B unused case law, 0.17B moved to the 1920s), 1920s 2.85B, pre-1920
  0.80B, science 1.15B = 12.00B. In the main draw 0.27B of 1934-39 non-legal English is seen only once
  (the 1930s target stops the second epochs); the user is asked whether the twin should complete those
  first.
- Twin redrawn with the user's fill order: 1930s German 1.84B replaced by the 1934-39 second pass 0.27B
  (recorded known difference), 1930-33 second epochs 1.44B and unused 1930s case law 0.14B (twin legal 6.6 %
  of 1930s English); moved to the 1920s ~0. Twin period totals equal the main run's (1930s 7.37B, 1920s
  2.68B, pre-1920 0.80B, science 1.15B). Audit section 8 shows main and twin side by side.
- Document-order question researched (industry practice: Megatron, OLMo, Pythia, Llama 3 document masking,
  best-fit packing, data-constrained repetition, memorisation-by-order, curriculum studies); answer to user.

## 2026-10-14 — proposal revision
- Context length 4096 recorded (config, HANDOFF). Proposal checked against the current design: seven
  statements out of date (C1 handling, twin definition, RQ2 success criterion, token budget, compute,
  sequence length, which 1930s years repeat); six edits made in `docs/proposal.tex`.
- Quercus requirements read (APS360 course page, "Project Proposal" rubric and "project guidelines"):
  LaTeX on the course template; **main text at most 2 pages**, references unlimited; a submission reaching
  3 pages loses 20 %, over 3 pages is not accepted. Rubric: introduction 4, illustration 4 (overall model or
  idea, "core idea and architecture"), background (>= 5 works) 4, data processing 4, architecture 2,
  baseline 2, ethics 2, GitHub link 1, references 1, writing 1. GitHub repo confirmed public.
- LaTeX build on the 2080: TinyTeX lacked environ, lineno, units (nicefrac), trimspaces. `tlmgr` could not
  update itself on Windows; the four packages were taken from the TeX Live archive on CTAN and placed in
  TinyTeX's `texmf-local` (mktexlsr). Builds work.
- With the six edits the main text ran 2 lines onto page 3. Architecture figure redrawn as one row
  (`scripts/make_architecture_figure.py`: embedding, 24 x [RMSNorm, causal attention, +, RMSNorm, SwiGLU, +],
  output; shapes and parameter counts). Preview in the scratchpad (not in `docs/`): figure stacked under the
  overview figure in Figure 1, text trimmed; main text exactly 2 pages, references page 3, also with the
  private author line. Waiting for the user's approval before writing it into `docs/`.
- User approved the preview. `docs/proposal.tex` updated, `docs/figures/architecture.{pdf,png}` written by
  `scripts/make_architecture_figure.py`; `docs/proposal.pdf` (public) and `docs/proposal_submission.pdf`
  (with the private author line, gitignored) rebuilt: 3 pages each, main text ends on page 2. Submission zip
  (PDF + LaTeX source) sent to the user, who uploads it to Quercus by 2026-10-16 23:59.
- Rubric re-check on the user's request: all ten items covered. One factual fix made: the science sources
  in Data Processing now name what is actually used (JSTOR Early Journal Content; Internet Archive scans of
  Annalen der Physik, Scientific American, Nature, PNAS, the 1911 Britannica; JFM via zbMATH Open) instead
  of PNAS via PubMed Central, Britannica via Wikisource and Goettingen GDZ, none of which the corpus uses.
  Rebuilt: 3 pages, main text ends on page 2; submission PDF sent to the user.

## 2026-10-19 — throughput and n-gram measurements for the baseline plan (5080, scratch scripts)
- Scratch scripts in `~/scratch` on the 5080 (not project code): random token ids, fwd + bwd + AdamW, bf16
  autocast, chunked cross-entropy with checkpointing (logits never stored whole), context 4096.
- Transformer 349.2M (RMSNorm, RoPE, SwiGLU, SDPA causal, tied embeddings, torch.compile): 27.5k tok/s at
  1 x 4096 (peak 8.9 GB) -> ~121 h for 12B; 30.3k tok/s at 2 x 4096 (peak 13.0 GB, too close to the card's
  ~14.3 GB usable under Windows).
- Recurrent baselines, 2 layers, tied embeddings, cuDNN: RNN h960 (50.9M), LSTM h800 (49.6M), GRU h832
  (49.2M). With an eager chunked loss at 16 x 4096: ~83k tok/s. At 64 x 4096 the eager version needed
  13.2 GB and fell to 9k tok/s (Windows sysmem fallback). With the chunk loss compiled: 64 x 4096 =
  2^18 tokens per step, 7-11 GB, ~190k tok/s for all three -> 17.6 h each for 12B, 3.7 h for 2.5B. The
  49k-way output layer, not the recurrence, dominates.
- Distinct n-grams on a 300M-token sample of the main mixture's unique documents (EN + DE): at 300M,
  2-gram 23.9M, 3-gram 112M, 4-gram 198M, 5-gram 249M; growth exponents 0.62 / 0.81 / 0.91 / 0.95.
  Extrapolated: 1B tokens -> ~1.7B n-grams (orders 2-5); all 9.7B unique tokens -> ~13.6B. A KenLM
  5-gram with default estimation on the full stream does not fit the 40 GB WSL limit; ~1B tokens does
  (trie ~18 GB, temporary ARPA ~80 GB).
- Host disk: Windows C: 552 GB free; WSL ext4 200 GB free. KenLM, cmake and g++ are not installed on the box.

## 2026-10-19 — baselines branch: code, shards, KenLM, resume tests
- Branch `model/baselines`: `src/data/stream.py` (order, packing, shards, Val slices), `src/model/{loss,recurrent,
  transformer,build,ngram}.py`, `src/train/train.py`, `src/eval/bpb_by_year.py`, configs `stream.yaml`,
  `eval.yaml`, scripts `baselines_run.sh`, `ngram_run.sh`, `resume_test.sh`; tests for stream, models, training
  (resume exactness on CPU) and per-year bpb (21 pass on the 5080).
- Stream dry runs on the box: the first version kept 25M article ids as Python strings and reached 33 GB in WSL
  (5 GB available) -> stopped, rewritten with 64-bit id hashes and numeric columns (peak ~18 GB). One duplicate id
  among tokenized train documents (`dingler_mi311is12`, two different Dingler articles) -> rows matched on id and
  token count.
- Shards written (46 GB): main 23,715,840 document copies, 11,999,913,510 tokens, 2,929,666 rows of 4,096, halves
  6.0007B / 5.9992B, two copies of a parent at least 3.1M tokens apart (1 % 851M, median 6.0B); twin 31,131,396
  copies, 2,929,664 rows (exactly 45,776 steps x 64 rows); Val slices: English (American Stories) 34,817 documents
  8.0M tokens, German 686 pages 4.0M tokens.
- Per-year bpb sets built: English (American Stories, holdout) 222,843 documents 51.9M tokens 1900-1955; German
  7,328 pages 41.0M tokens 1900-1945.
- KenLM built from source in WSL (apt: build-essential, cmake, boost, compression libs). Boost 1.90 has no
  `boost_system` CMake component -> removed from KenLM's CMakeLists; Python module installed from the same source.
- Resume test LSTM (real model and stream, checkpoint every 100, SIGKILL at step 150, resume to 350): losses of the
  resumed steps 110-150 identical to the killed run's; Val after 350 steps (92M tokens): English 2.890 bpb.
  The first attempt found two bugs: evaluation outside autocast multiplied fp16 hidden states by fp32 weights, and
  autocast runs cuDNN RNNs in float16 even when bfloat16 is asked for (no loss scaling here). Fixed: the recurrence
  runs in bf16 on bf16 copies of the fp32 weights; evaluation casts to the weight dtype. Speed unchanged (~189k tok/s).
- Resume test Transformer s335m (checkpoint every 30, SIGKILL at step 50, resume to 110): steps 40 and 50 agree to
  a relative 1.1e-5; steady 29.3k tok/s in the real loop (-> ~114 h for 12B); Val after 110 steps: English 2.796 bpb.
  Box git: `core.fileMode false` (chmod +x on scripts had marked the tree dirty in `git_sha.txt`).
- Teaching prompt for the lecture artifact (lectures 3-6: stream and shards, baselines, training loop, evaluation;
  updates to lectures 0-2) given to the user before training; branch pushed to GitHub at 7ede386.
- Training started (WMI launch): `scripts/baselines_run.sh` (LR probes, then LSTM, GRU, RNN on 12B tokens, each
  followed by per-year bpb) and `scripts/ngram_run.sh` (KenLM on the first 1B tokens, CPU). Hourly watcher
  (`~/scratch/watch_train.sh 3600`) wakes me on the hour or on trouble.
- Resume-test checkpoints on the 5080 deleted (9.1 GB; user OK). The KenLM job was restarted with the ARPA
  output gzipped on the fly (`src/model/ngram.py`): uncompressed ARPA for ~1.7B n-grams is ~70 GB and the box has
  ~150 GB free beside the shards. Smoke test on 2M tokens: binary loads and scores. Relaunched; watcher restarted.
- KenLM 5-gram finished in 30 min (1B tokens, 1,989,211 documents): 2- to 5-grams 47.8M / 285M / 571M / 765M
  (1.67B, matching the extrapolated 1.72B); trie binary 16.8 GB; gzipped ARPA 18.0 GB (deleted). Per-year English
  bpb: 1.99 (1900), 1.75 (1935, lowest), 1.79 (1939), 1.88 (1940), 2.03 (1945), 2.08 (1955) -> `reports/ngram_kn5/`.
- LSTM probes: lr 5e-4 Val English 2.648 bpb; lr 1e-3 stuck near loss 7.65 from step 100 (2.893); lr 2e-3 the same
  by step 160. Queue stopped at that unfinished probe, grid extension deployed, queue relaunched (finished probes
  skipped, the interrupted one restarted).
- 5080 cleanup (user: delete what is confirmed unneeded): uv and pip caches (8.4 GB), `conda clean --all`, old
  scratch files in /tmp from earlier sessions, checkpoints of the two finished LSTM probes (2.4 GB; the choice reads
  only the logs), the ingested data of the excluded HMD source (6.1 GB). WSL free 136 -> 146 GB.
  Disk picture: Windows C: (the 2 TB drive, 1.86 TB usable) 1,473 GB used / 389 GB free; the WSL disk file
  `ext4.vhdx` is 888 GB and does not shrink when files are deleted inside WSL (compaction needs `wsl --shutdown`).
  Kept, pending the user: pipeline intermediates only needed to rerun cleaning (selected 49 GB, dedup 34 GB,
  para_dedup 43 GB, English ingested 115 GB, German ingested 50 GB); raw downloads stay (user rule).
- Probes (Val English bpb after 200M tokens): LSTM 5e-4 2.648 / 1e-3 2.893 (stuck at the unigram plateau all
  through) / 2e-3 2.557 (stuck until ~step 500, then fell); GRU 5e-4 2.401 / 1e-3 2.291 / 2e-3 2.171; RNN 5e-4
  2.454 / 1e-3 2.859 / 2e-3 running. GRU's best is the top of the grid; not extended upwards: a 762-step probe
  favours large rates, and 2e-3 is already high for 45,776 steps. LSTM -> 2e-3, GRU -> 2e-3.
- RNN probes: 2e-3 2.878; the grid extended downwards as planned: 2.5e-4 2.449 (best), 1.25e-4 2.619 (stop).
  Choices: LSTM 2e-3, GRU 2e-3, RNN 2.5e-4. Full LSTM run started 12:29 (box time), ~188k tok/s, ~17.7 h.
- 2026-10-19 23:35: the user's 5-hour usage runs out until 02:30. Monitoring handed to a scheduled task in the Claude
  app (`monitor-5080-baselines`, hourly; runs before 02:30 exit at once; relaunches the queue if it dies; never
  deletes data, changes settings or starts the main run). This session's own watcher stopped. LSTM at step ~24,500
  (Val English 1.571 / German 2.053 at step 24,000).
- 2026-10-19 23:45: user prefers a cloud agent (own credit) for monitoring: the scheduled task was deleted (prompt file
  removed too) and a monitoring-only prompt was written for the cloud agent (watch, report, kill hung project
  processes; no relaunch, no deletion, no settings changes).
- 2026-10-20 07:38: LSTM baseline finished (45,776 steps, 12.0B tokens, lr 2e-3, 19 h 9 min incl. evals): final Val
  English 1.5446 bpb, German 2.0206. Per-year bpb written 07:46 (`reports/lstm_50m/`): English 1900 1.646, 1920 1.589,
  1935 1.459 (lowest), 1939 1.489, 1940 1.542, 1945 1.678, 1955 1.706 -- ~0.3 bpb below the 5-gram everywhere, same
  shape (lowest mid-1930s, rising after 1939). German 1935 1.735, 1939 1.829, 1940 1.606 (the German 1940s sample is
  small and from few titles; to check). GRU started 07:47 (lr 2e-3, ~196k tok/s). Monitoring every 2 h (user).
- 2026-10-20 18:10: corpus v1 frozen (`reports/corpus_freeze_2026-10-20.json`: sha256 of the filtered, tokenized,
  mixture, shard, eval-set and tokenizer manifests). Then, on the user's instruction, the WSL cleanup: manifests of the
  deleted stages packed into `reports/manifests_deleted_stages_2026-10-20.tar.xz` (142 files); deleted data/selected
  (49 GB), dedup (34), para_dedup (43), ingested (115), foreign/de/ingested (50), raw (251), foreign/de/raw (69), and
  the older LSTM checkpoint. WSL disk: 813 GB used -> 206 GB (751 GB free). The VHD on Windows stays at 888 GB until
  it is compacted (needs `wsl --shutdown`; after the baselines). Not touched, pending the user: ~/models
  (DeepSeek-Prover-V2-7B, 20 GB) and ~/venvs (cc, quant, vllm; 9 GB), both from 2026-10-15, not this project.
- Windows side, read-only survey for the user: C: 1,450 GB used. Hidden C:\3b41550f... (2 GB of .m3u8/.ts segments,
  written at night) is Tencent Video's P2P cache (`%APPDATA%\Tencent\QQLive\p2plive.ini: video_dir=...`;
  QQLiveService runs as LocalSystem, auto-start). NetEase CloudMusic wrote 92 GB in 2.5 days. Reported to the user.
- 2026-10-20 18:30 (user's Windows housekeeping on the 5080): Tencent Video and MuMu had already been uninstalled by
  the user when I came to stop the QQLive service; I removed the leftovers (Tencent Video program folder 1.6 MB, MuMu's
  stale autostart entry). The 2 GB P2P cache folder was gone. C: free 412 -> 452 GB. ~/models (DeepSeek-Prover) kept:
  it belongs to the user's "5080 连接方式" session (Desktop\Rate, a theorem-prover project, 2026-10-15).
- 2026-10-20 21:33: paused for the user's own GPU use: queue and GRU trainer stopped right after the step-33,000
  checkpoint (Val English 1.538 bpb), watcher stopped; GPU back to 2.6 GB / 0 %. To resume: relaunch
  scripts/baselines_run.sh through start_download.ps1 (LSTM skipped, GRU resumes from step_033000.pt).
- 2026-10-21 00:00: user: from 03:00 check every 30 min and resume training if nobody uses the GPU. Waiter on the
  box (`~/scratch/wait_gpu_idle.sh 03:00 4500`: 2-min sample, free = mean utilisation < 10 % and memory < 4.5 GB;
  each check logged to ~/scratch/wait_gpu.log); it wakes me when the GPU is free, then I relaunch the queue.
- 2026-10-21 00:59: user: the 5080 is free; waiter stopped, queue relaunched (WMI); GRU resumed from step_033000.pt
  at step 33,000 (pause 21:33 -> 00:59, 3 h 26 min). Two-hour watcher restarted.
- 2026-10-21 02:46: the 5080 went offline (Tailscale: offline, last seen 02:47; SSH timeouts); watcher and the
  GRU-sampling waiter failed with SSH 255. GRU was near step 37,500. Local reachability check started (every
  minute, up to 6 h); on return: check boot time, WSL and the queue, resume from the last checkpoint.
- 2026-10-21 04:32: 5080 back. Cause: unexpected power-off at 02:42:18 (EventLog 6008; Kernel-Power 41 with
  BugcheckCode 0, no power-button press); no bugcheck, dump, WHEA or nvlddmkm event; nothing logged 02:20-02:42 ->
  hard hang or power loss under GPU load (~290 W). Booted again 04:01. Same pattern 2026-10-17 07:59 and 22:48 and
  in August (6008 history). The GRU log ended in NUL bytes (unflushed tail): truncated to the last full line (step
  37,360; copy kept in ~/scratch/gru_log_before_fix.jsonl); step_037000.pt and step_036500.pt verified (load, finite,
  optimiser state). Queue relaunched 04:34, GRU resumed at step 37,000; watcher and GRU-sampling waiter restarted.
- 2026-10-21 ~08:00: the 5080 is unreachable again (SSH and `tailscale ping` time out; last healthy check 06:35,
  GRU at step 41,490). Second outage in ~5.5 h. 45-min reconnect task started; on return: same diagnosis, log
  repair, resume.
- 2026-10-21 08:07: the second "outage" was a network drop only (Tailscale relay "sfo"; tailscale ping timed out
  ~07:55-08:06): no reboot since 04:01, no new 6008/41, GRU kept training (step 44,910 at 08:07). Watcher and
  GRU-sampling waiter restarted.
- 2026-10-21 08:39: GRU baseline finished (lr 2e-3; final Val English 1.5257, German 2.0041; LSTM 1.5446 / 2.0206).
  Per-year English: 1900 1.630, 1920 1.572, 1935 1.438 (lowest), 1939 1.469, 1940 1.524, 1945 1.661, 1955 1.691.
  RNN started 08:39 (lr 2.5e-4). Samples for the user's four "Hitler" prompts (greedy + 3 at T=0.8, top-k 40, CPU)
  for LSTM and GRU saved in reports/samples/ (scripts/sample_lm.py); translated and analysed for the user.
- 2026-10-22 02:55: Windows records for the power-offs (user asked): Reliability Monitor lists "not properly shut
  down" at 10-17 07:59, 10-17 22:48, 10-21 02:42 (plus August); every Kernel-Power 41 has BugcheckCode 0, no dump,
  WHEABootErrorCount 0, no power-button press; no Modern Standby transitions (firmware offers S3 only), so
  ConnectedStandbyInProgress=true on 10-18/10-21 only marks a console/display-off state. 6008 time (02:42:18) is
  Windows' last heartbeat; the GRU log ran to 02:47 (WSL clock), GPU 56-61 C and 242-287 W in the last readings.
  10-17 03:58 was a requested restart (ToDesk). Board MSI X870 GAMING PLUS WIFI, Ryzen 7 9800X3D, DDR5-6000.
  Conclusion: abrupt loss of power or a hard freeze with no warning -- power delivery (PSU protection, wall power,
  connectors) or platform stability (memory EXPO), not software. The 5080 has been up since 10-21 04:01.
- 2026-10-22 03:05: the user asked whether a tripped household breaker could explain the power-offs (yes: an
  instant loss of power matches the records exactly), then confirmed the cause on their side and said to use the
  5080 normally. Decision: no GPU power cap, checkpoints stay at every 500 steps for the main run. RNN at step
  43,870/45,776 (188k tok/s, GPU 51 C, 253 W); its per-year evaluation follows automatically.
- 2026-10-22 03:50: RNN baseline finished (lr 2.5e-4; final Val English 1.7107, German 2.2129); per-year bpb done
  04:00, queue `scripts/baselines_run.sh` ended. All four baselines evaluated: English per-year minimum in 1932
  for every model; mean 1940-55 minus mean 1930-38 = +0.19 GRU, +0.19 LSTM, +0.18 RNN, +0.25 KN 5-gram; ranking
  GRU < LSTM < RNN < 5-gram in all 56 English years. `reports/baselines_v1.md` and
  `reports/figures/baselines_v1_bpb_by_year.{png,pdf}` (`scripts/make_baselines_figure.py`) written; RNN samples
  for the four prompts saved. Phase 3 gate passed (both resume tests passed earlier). KN 5-gram Val bpb not
  computed (user said not now).
- 2026-10-22 04:05-04:30: box repo synced to 036f3ce, then 45a589d (`scripts/main_run.sh`, run `main_s335m`).
  Uploads to the 5080 run at ~9 KB/s (Tailscale direct, 250 ms), so an 8 MB bundle stalled; the box first wrote
  its own identical copies of the large files into git (`git hash-object -w`) and received only a 0.46 MB pack of
  the missing objects. VHD compaction (fstrim, `wsl --shutdown`, diskpart compact, sparse, restart) not done yet:
  a PowerShell script started through WMI is denied on the 5080 ("Access is denied"; cmd and wsl.exe started the
  same way run). Nothing was changed (WSL still running); the user decides how to run it. Main run not started.
- 2026-10-22 06:30-06:43: VHD compaction run by the user in an admin PowerShell on the 5080 (commands from me):
  `fstrim -v /` trimmed 800.1 GiB; `wsl --shutdown`; diskpart `attach vdisk readonly` / `compact vdisk` /
  `detach vdisk`. ext4.vhdx 887.8 GiB -> 209.1 GiB (a first, interrupted attempt had taken it to 871.3 GiB);
  C: free 560 GB -> 1,184 GB. `--set-sparse true` did not take effect (file not sparse), so later deletions
  inside WSL need another fstrim + compact. WSL restarted 06:43 through the keepalive task (root fs 207 GB used
  of 1007 GB). Corpus verification against the freeze record and the content-addressed names started.
- 2026-10-22 06:44-06:46: corpus verified after the compaction: the 17 checksums of
  `reports/corpus_freeze_2026-10-20.json` match, and all 53,296 content-addressed files (shards *.bin, tokenized
  and filtered *.parquet) hash to their names. Main run `main_s335m` started 06:46 (`scripts/main_run.sh` via
  WMI, code 45a589d): s335m, lr 3e-4, 1 x 4,096 micro-batches, 45,776 steps. First steps: loss 10.09 (step 10)
  -> 9.07 (step 30), 29.5k tokens/s (~113 h of steps, end ~2026-10-27 with evaluations), GPU 59 C, 286 W,
  13.5 GB. 2-hour heartbeat watcher running.
- 2026-10-24 22:30: main run at step 25,000 of 45,776 (55 %), no crash or resume since 10-22 06:46; Val English
  1.228, German 1.625 (GRU final 1.526 / 2.004). Power-law refit of Val English on steps >= 1,000/3,000/6,000
  predicts 1.197/1.187/1.184 at the last step, before the cosine tail. CPU samples from step_025000 for the four
  "Hitler" prompts plus "Adolf Hitler, the German Chancellor," and "Hitler died in" (greedy + 2 at T 0.8, top-k
  40) in `reports/samples/main_s335m_step025000_prompts.txt`: whole grammatical sentences and topic kept over 60
  tokens (Nazi regime, Ribbentrop, "Chancellor Hitler in Munich", League of Nations); the Q/A column format is
  reproduced; facts are invented; lowercase "hitler" (" hit" + "ler") still goes to sports pages; "Hitler died
  in" yields no 1945 or bunker. Greedy decoding loops on a phrase.
- 2026-10-25 ~13:20-13:29: the 5080 unreachable (SSH and `tailscale ping` time out while Tailscale lists it
  online via relay "sfo"): a network drop, as on 10-21. Back at 13:29; no reboot (WSL up since 10-22 06:42), the
  main run never stopped (step 30,900, Val English 1.2095 / German 1.6013 at step 30,500). Watcher restarted.
- 2026-10-25 ~22:00: the local 2080 PC (this Claude session's host) crashed: bugcheck 0x133 DPC_WATCHDOG_VIOLATION
  (arg1 = 1, cumulative DPC time-out), preceded by a burst of ~140 NVIDIA driver errors (nvlddmkm 14/153) at
  22:07:49; minidump C:\Windows\Minidump\102526-40859-01.dmp; rebooted 22:10. The session and its 2-hour watcher
  ended with it, so the main run went unwatched from 10-25 21:32 to the end. The 2080 also carries an unsigned
  sample indirect-display driver ("IddSampleDriver Device", oem69.inf, a virtual monitor), a common partner in
  such GPU driver time-outs. Reported to the user.
- 2026-10-27 03:25: main run `main_s335m` finished, 45,776 steps, no crash or resume in 4.9 days (one network drop
  10-25). Final Val English 1.1811, German 1.5646 (GRU 1.5257 / 2.0041). Per-year bpb done 03:53. English: mean
  1930-38 1.093, 1940-55 1.305 (+0.212, ratio 1.194; baselines 1.11-1.14), lowest 1932 (1.075), 1939 1.125,
  1947 1.378. German: 1930-38 1.356, 1940-42 1.210.
- 2026-10-28 02:28: the 5080 restarted cleanly, requested from the Start menu by user AN (event 1074, "other,
  unplanned"), after the run had finished; WSL back at 02:29.
- 2026-10-28 19:55: run record and per-year report copied into the repo; `scripts/make_baselines_figure.py
  --with-main` draws the Transformer over the four baselines; final training curves redrawn.
- 2026-10-28 20:00-21:10: cross-lingual check built and run (`src/eval/crosslingual.py`, branch eval/crosslingual;
  CLAUDE.md rule 5 extended by the user for its German contexts). 75 topics with English and German patterns;
  items from the 1930-01 .. 1939-06 held-out split: first build (235 items) inspected and rejected before any
  scoring -- German contexts started at the top of whole newspaper pages and some were OCR debris -- so passages
  now start ~200 characters before the topic hit on long lines, need >= 80 % letters and spaces, and mismatched
  contexts are a one-to-one matching. Frozen at 289 items over 73 topics (probes/CHECKSUMS) before scoring.
  Result v1 (context and target as two documents, <|endoftext|> between): main model German -> English 0.00073
  bpb [-0.00024, 0.00177], English -> English 0.00097 [0.00024, 0.00172]; GRU 0.00088 [-0.00004, 0.00192] and
  0.00120. By the agreed rule: no twin. But the English reference is itself ~0.1 % of the bpb: the models
  barely use the previous document at all (training packs unrelated documents after <|endoftext|>), so v1 has
  almost no power to tell "German not linked" from "previous document ignored". Reported to the user.
- 2026-10-28 21:30: v2 of the cross-lingual check approved by the user. `--version v2` (config
  `crosslingual.joins`): <|endoftext|> context "\n\n" target; v1 outputs keep their names, v2 writes
  `reports/crosslingual/<run>_v2.{json,md}`. Commit ebb6778 sent to the box as an object pack (48 KB), 93 tests
  pass there; checksums of the frozen topics and items verified before scoring; main_s335m and gru_50m scored.
- 2026-10-28 22:30: cross-lingual v2 results (same frozen items, checksums OK; context "\n\n" target).
  main_s335m: German -> English -0.02144 bpb [-0.03028, -0.01275], English -> English 0.02064 [0.00898, 0.03269]
  (all tokens: -0.02126 / 0.02976). gru_50m: German 0.01485 [0.00731, 0.02217], English 0.04331, ratio 0.34.
  The English reference is now ~20x larger than in v1, so v2 has power. By the agreed rule (main model): no twin.
  The main model's German effect is significantly NEGATIVE (53 of 73 topics below 0): an on-topic German
  article makes the English passage less likely than an off-topic one.
- 2026-10-28 22:45: diagnostic `scripts/crosslingual_diag.py` (not a decision input) ->
  `reports/crosslingual/diag_v2_position.json`. Main model, by target position: tokens 0-3 German +0.029
  [-0.010, 0.067] (English +0.159); 4-15 German -0.071 [-0.098, -0.043]; 16-63 -0.014 [-0.021, -0.008].
  Probability mass on German-marked tokens at positions 4-15: 6.8 % after an on-topic German article vs 5.1 %
  after an off-topic one (16-63: 0.99 % vs 0.76 %). Reading: the model recognises that the German article is on
  the same topic, takes the English passage for its continuation and keeps expecting German; the cross-lingual
  link shows up as interference, not as English knowledge gained. The GRU's German mass is the same in both
  conditions (8.6 % vs 8.7 %) and its effect is positive. Decision on the twin put to the user.
- 2026-10-29: the user decided: no twin (the check already gives the answer), no email. CLAUDE.md rule 1,
  HANDOFF §12 and TASKS Phases 5, 6, 8 updated.
- 2026-10-29: fine-tuning data survey on the 5080 (`/home/an/scratch/qa_scan.py`, 1:31, 16 GB peak RSS):
  American Stories articles with >= 2 "Q. ...? A. ..." pairs -- train 5,141 articles / 20,189 pairs (1920s
  12,348, 1930s 7,087), holdout + val <= cutoff ~790 pairs, holdout + post >= 1939-09 ~2,800 pairs (1940s
  2,026), embargo 171 (not used). ChroniclingAmericaQA: train 1.38 GB, dev / test 75 MB each, extractive.
  Branch model/finetune.
- 2026-10-29 03:00: fine-tuning pairs built (`src.data.qa_pairs`, 1:49, 4.4 GB peak RSS). First two builds
  inspected and rejected before any scoring: court-testimony transcripts ("Q. ... A. Yes, sir.") among the
  period pairs, questions glued to answers where OCR read "Q." as "O." or "q.". Fixes: articles with >= 40 %
  cross-examination questions dropped (court pairs: train 1,869, pre 52, post 383), "O." read as "Q.", a
  run-in next question cut from the answer. Final `data/finetune/3cb236de8f29.parquet`: period_train 14,106,
  period_dev 307, period_pre 533, period_post 2,220 (1939-09 .. 1955), caqa_train 39,162, caqa_dev 838,
  caqa_test 2,000; 171 evaluation pairs dropped as near-duplicates of train questions. Frozen in
  probes/CHECKSUMS before scoring. Known noise: OCR errors in the text, ~12 % of answers still hold a "?".
- 2026-10-29 03:03-03:21: fine-tuning `ft_main_s335m_qa` on the 5080 (`src.train.finetune`, code 6c2af63): copy of
  main_s335m step_045776 (sha256 09545743...), 53,262 train examples (6 dropped: answer cut from the passage),
  2 epochs = 7,380 rows of 4,096, 230 steps of 32 rows, 4.46 s/step, 13.4 GB GPU memory, 57-59 C. Answer-token
  dev loss 3.338 -> 2.510 (step 50) -> 2.458 (100) -> 2.449 (230, final); train loss ~2.1 at the end.
  Checkpoints step_000200 / 000230 (4.2 GB each). Then `src.eval.finetune_eval` started.
- 2026-10-29 03:21-03:33: `src.eval.finetune_eval --run ft_main_s335m_qa` (11:37, 3 GB RSS) ->
  `reports/finetune/ft_main_s335m_qa.{json,md}`, `_samples.md`. Answer bpb before -> after (diff, 95 % CI):
  period_pre 1.0969 -> 1.0698 (0.0271 [0.0225, 0.0316]; gate passed); period_post 1.1221 -> 1.1304
  (-0.0083 [-0.0098, -0.0067]: worse after 1939); caqa_test 1.2765 -> 0.4167 (0.860 [0.831, 0.890]).
  CAQA exact match 1.3 % -> 38.3 % (gain 37.0 points [34.9, 39.3]), F1 7.3 % -> 45.7 %. Val bpb EN 1.1811 ->
  1.2344, DE 1.5646 -> 1.5876 (the cost of fine-tuning). Greedy samples: answers in the column style and they
  stop, facts often wrong, some repetition loops; post-1939 questions unknown (jeep -> "a small fish",
  Pearl Harbor -> "the navy department has no record"); "Chancellor of Germany" Hitler before, von Papen after.
- 2026-10-29: `src.train.finetune` gains `balance_decades`, `replay` and `val_rows` (b679373; 103 tests pass on the 5080, incl. the first run's epoch order unchanged and an exact resume with replay). Launched `ft_main_s335m_qa_replay` on the 5080 (tmux `ft2`, log `logs/ft_main_s335m_qa_replay.log`), then `src.eval.finetune_eval` on it: 96,338 examples over 2 epochs (48,169 per epoch), 7,216 rows, 225 steps of 32 rows + 16 replay rows; step-0 dev loss 3.338 (as the first run), Val loss (first 32 rows) EN 3.004, DE 3.551.
- 2026-10-29 13:09-13:35: `ft_main_s335m_qa_replay` trained (26:38 wall, 6.68 s/step, 13.4 GB GPU, 57-59 C): 225 steps, 3,600 replay rows of the main stream (seed 2039, none repeated). Answer dev loss 3.338 -> 2.525 (step 50) -> 2.474 (100) -> 2.452 (225; first run 2.449); Val loss on the first 32 rows EN 3.004 -> 3.021, DE 3.551 -> 3.554. Checkpoints step_000200 / 000225.
- 2026-10-29 13:35-13:46: `src.eval.finetune_eval --run ft_main_s335m_qa_replay` (code 622c021; Val bpb now with paired CIs over documents, per-item scores in `_items.npz`). Before -> after (diff [95 % CI]): period_pre 1.0969 -> 1.0706 (0.0263 [0.0227, 0.0301]; gate passed); period_post 1.1221 -> 1.1209 (0.0011 [-0.0001, 0.0025]: no longer worse after 1939); caqa_test 1.2765 -> 0.4152; CAQA exact match 1.3 % -> 38.8 %, F1 7.3 % -> 46.3 %; Val bpb EN 1.1811 -> 1.1875 (-0.0064 [-0.0065, -0.0063]), DE 1.5646 -> 1.5665 (-0.0018).
- 2026-10-29 14:07-14:19: first run re-evaluated with the same code (all numbers and samples identical to the committed report; Val bpb now with CIs: EN -0.0534 [-0.0538, -0.0530], DE -0.0230), then `--compare`: second run minus first run better on Val EN by 0.0469 [0.0466, 0.0473], Val DE 0.0211, period_post 0.0094 [0.0088, 0.0100]; tied on period_pre (-0.0008 [-0.0028, 0.0012]) and CAQA (EM +0.45 points [-0.65, 1.55]). Greedy fixed questions still often wrong in both runs (Mussolini -> "the son of the late Benito Mussolini" in both; President -> Hoover); better in the second: Stalin -> "the Soviet leader", World War end -> 1918, no New Deal loop. (~20 min lost to a tmux prefix match, problem 27.)
- 2026-10-29: deleted on the 5080 (user OK): `runs/ft_main_s335m_qa/checkpoints/step_000200.pt`, `runs/ft_main_s335m_qa_replay/checkpoints/step_000200.pt`, `data/finetune/67ae9b34a279.parquet`, `data/finetune/db6416f41b1b.parquet`, `~/scratch/qa_scan.py`, `~/scratch/xl_diag.py` (~8.5 GB; the VHD does not shrink by itself).
- 2026-10-29: `probes/fact_quiz_1939.csv` written and frozen (sha256 0a29927c..., 121 items) with `src.eval.fact_quiz` (26f7294; 107 tests pass), then scored on the 5080 (18 s, 2.7 GB RSS) -> `reports/fact_quiz/fact_quiz_1939.{json,md}`, `_items.csv`. Accuracy on the 101 pre-cutoff items (chance 25 %; 95 % CI): untuned main Q&A 0.39 [0.30, 0.48], statement 0.46 [0.36, 0.55]; standing 0.46 / 0.56, recent 0.31 / 0.35. Fine-tuned v1 and v2 within a few points of the base in every cell (all paired CIs include 0; v2 statement +0.03 [-0.03, +0.09]). GRU 50M baseline the same as the Transformer (Q&A 0.40, statement 0.41). Post-cutoff control 0.15-0.20. Typical error: the previous office holder (King of England -> Edward VIII, Soviet Foreign Commissar -> Litvinov, Poland -> Pilsudski, Australia -> Lyons, Turkey -> Ataturk, Pope -> Benedict XV / Leo XIII).
- 2026-11-19: progress report drafted (`progress_report/progress_report.tex`, course template, ICLR format): 3 pages of main text + references, sections as the rubric (Brief Project Description; Notable Contribution: Data Processing, Baseline Model, Primary Model). New figures `progress_report/figures/overview` (input -> model -> output, date split) and `results` (learning curves of the four networks; per-year English bpb of all five models with CIs), drawn from `runs/*/log.jsonl` and `reports/*/bpb_by_year.json`; the architecture figure is the proposal's. Public build `progress_report.pdf` without the e-mail; `progress_report_submission.pdf` (with it) gitignored. The 5080 was offline (Tailscale: last seen 8 days ago), so qualitative examples come from existing reports: GRU greedy sample (`reports/samples/gru_50m_hitler_prompts.txt`), the untuned model's answers (`reports/finetune/*_samples.md`), a cleaned training document (`reports/mixture_samples_2026-10-08.md`).
- 2026-11-19: progress-report figures redrawn at the printed size after the proposal feedback (Illustration -0.5: "very small and crowded" figure text). Measured in the draft: overview and results drawn at 8.6 / 7.6 in and scaled to the 5.5 in text width (5.4-6.2 pt on the page), the proposal's architecture figure 11 in wide (5 pt). Now all three are 5.5 in wide, so the font sizes in the scripts are the sizes on the page, none below 7.5 pt (checked with PyMuPDF on the built PDF): `figures/make_overview.py` (simpler output box, label-overflow checks), `figures/make_results.py` (one legend for both panels, shorter titles), new `figures/make_architecture.py` (two rows: embedding and output layer on top, the decoder block below; the proposal's `scripts/make_architecture_figure.py` unchanged). Main text shortened by about 10 lines (captions, the GRU sample, a few clauses) to stay at 3 pages + references.

- 2026-11-21: new session (the previous one was lost with a system reinstall). Quercus read in the user's Chrome: the progress report is due **Sun 2026-11-22 23:59** (extended from 11-20 by class vote, announcement 11-18), not yet submitted. Rubric ("project progress report rubric.pdf", 20 points, entered as 5): Brief Project Description 5 (motivation, goal, why interesting, why deep learning; someone unfamiliar can establish the goals; images/diagrams; input and output shown); Notable Contribution 15 = Data Processing (sources, cleaning steps reproducible by a classmate, statistics, one cleaned example, plan for testing on never-seen data, preferably new data collected yourself, challenges), Baseline Model (diagram, reasonable and easy baseline, a quantitative and a qualitative result, challenges; a random-level baseline is not acceptable), Primary Model (diagram more detailed than the proposal, complexity, details to reproduce, quantitative and qualitative results, challenges, feasibility). LaTeX course template, ICLR format, main text <= 3 pages (> 3: -20 %, > 4: zero), references unlimited, "text should be kept to a minimum". Proposal feedback (TA Ali Tohidifar, 23/25): Illustration -0.5 (small crowded figure), Background -0.5, Data Processing -0.5 (no raw and post-filter token counts per source and language), Architecture -0.5 (scope); advice before the progress report: report cleaned corpus statistics by year, language and source with a cleaned sample; consider a publication-year embedding; freeze probes and propositions first. Review of `progress_report_submission.pdf` (identical to the 11-19 build) against both; findings given to the user, no edits made yet.

- 2026-11-22: progress report revised against the rubric review of 11-21 (user: fix the high and medium items). TinyTeX reinstalled on the 2080 after the system reinstall (`%APPDATA%\TinyTeX`, plus environ, lineno, units, trimspaces via tlmgr) and matplotlib + PyMuPDF (pip --user). Changes in `progress_report/progress_report.tex`: RQ1-RQ3 and bits per byte defined in the project description; the 9-step data paragraph replaced by Table 1 (pipeline, one row per step, with counts: 236.3M ingested, 67.6M selected, dedup EN -3.66M / DE -18k, held out Val 0.93M / test 0.43M articles, paragraphs EN 166M / DE 155M words, OCR gates keep EN 97 % / DE 81 % of words, 12.00B seen, 2.93M rows) and Table 2 (per source x language: training-split words, share kept by the gates, tokens seen per period; from `reports/audit_v1.md` sections 5 and 8), as the TA asked in the proposal feedback; token floor corrected to 20 (articles, speeches, cases) / 50 (pages); Table 3 caption no longer says "same data" (the 5-gram saw the first 1B tokens, per-year sets only); new baseline diagram (`figures/make_baseline.py`, 5.5 in, fonts >= 7.5 pt); feasibility as a dated plan (Table 5: RQ1 probes 29 Nov, RQ3 propositions 2 Dec, scoring 4 Dec, OCR covariate 25 Nov; fallbacks 25 terms per class, 60 propositions, rented GPU; dates and fallbacks proposed by Claude, to be confirmed by the user). Text trimmed to stay at 3 pages of main text; margins and fonts of the course template untouched (user suggested wider margins; not done, the rubric requires the template). `figures/make_results.py`: height 2.05 -> 1.72 in, end labels spaced. Checked with PyMuPDF: references start on page 4, no figure text below 7.5 pt, no overfull boxes.
- 2026-11-22: name and student number moved out of the committed source too (user: commit a version without e-mail and without name; the user uploads the named build). `progress_report.tex` now prints `\authorid`, empty unless the gitignored `progress_report/author_private.tex` defines it (name, student number, e-mail). Public `progress_report.pdf`: no name, student number or e-mail (text and PDF metadata checked); `progress_report_submission.pdf` (gitignored): all three. Both 3 pages of main text + references.

- 2026-12-02/03: new session on a new local PC (the previous one is out of use; RTX 2080 SUPER 8 GB, repo copied to
  `C:\Users\27409\Desktop\1939`, clean at 32c7ca4). Tailscale 1.104.7 installed with winget (user OK), signed in by
  the user. The 5080 had been offline on Tailscale since ~11-11; after the user fixed it over ToDesk it is back
  (direct route, 280 ms), up since 2026-12-03 ~08:50 EST, WSL and its keepalive task running, nothing else running.
  Verified on the box: all final checkpoints (main_s335m step_045776, both fine-tuned runs, RNN/LSTM/GRU, KN 5-gram
  model.binary), `data/{shards,tokenized,filtered,eval,finetune}` present, 734 GB free. The box's VPN (Forest,
  127.0.0.1:7890) is not running after the reboot; `remote_pull.sh` fell back to a direct GitHub fetch (slow but it
  worked); small updates go as git bundles (2.1 MB in 74 s).
- 2026-12-03 09:25: branch `eval/ocr-covariate`. `src.eval.bpb_by_year` now also writes per-document NLL
  (`data/eval/bpb_by_year/scores/<run>/<lang>.parquet`, sha256 in `bpb_by_year.json`); 3 tests pass on the box.
  `scripts/rescore_docs.sh` (tmux `rescore`, log `logs/rescore_docs.log`) re-scores the same frozen sets (EN
  222,843 documents, sha256 522290378170; DE 7,328, b26dc60ba722) for main_s335m, GRU, LSTM, RNN (step_045776) and
  the KN 5-gram; the yearly numbers must come out unchanged.
- 2026-12-03 10:15: rescoring done (50 min; main 12 min, each recurrent model ~7 min, KN 5-gram 10 min). All five
  `reports/<run>/bpb_by_year.csv` are byte-identical to the committed ones; the JSONs differ only in `created_at`
  and the new `scores_sha256`.
- 2026-12-03 13:17-13:22: `src.eval.ocr_covariate` (code 940db42; 1,000 resamples within years, paired across models)
  on the 5080 -> `reports/ocr_covariate/{<run>.json,summary.md}`, figure `reports/figures/ocr_adjusted_bpb_by_year`
  (`scripts/make_ocr_figure.py`); 10 tests pass (bpb_by_year 3, ocr_covariate 7). English: OCR scores
  explain 56-65 % of within-year document variance; OCR falls after 1939 (hit rate 0.970 in 1938 -> 0.954 in 1947);
  Transformer gap 1940-55 minus 1930-38 0.212 raw -> 0.140 [0.135, 0.144] adjusted; adjusted pre-cutoff slope
  +0.0004 [-0.0008, +0.0016] per year (flat), post-cutoff +0.0235 [+0.0213, +0.0257] until ~1943, then flat;
  1939-09..12 minus 1939-01..06 +0.0005 [-0.022, +0.023] (no immediate step; the piecewise `jump` +0.035 is the
  line through a concave ramp). Transformer gap and post slope larger than every recurrent baseline (paired CIs
  exclude 0). Reading in `reports/ocr_covariate/README.md`. A first run without paired differences was stopped
  after three models (same numbers) and rerun with them.
- 2026-12-03 15:30-18:00: branch `eval/rq1`. `probes/rq1_candidates.csv` (112 terms) drafted and reviewed by the user;
  `src/eval/probe_build.py` (scan of American Stories in 10 processes: 1,359,880,023 training words 1930-01..1939-06,
  1,777,890,132 post-cutoff words 1939-09..1955) and `src/eval/probes.py` (scorer), `probes/rq1_c4_choice.csv` (31
  hand-written pairs); 10 tests pass on the box. First build: C1 25, C2 25, C3 24, C4 25; review found superpower
  (C2) more frequent before the war than after it, and loose sense patterns (underground matched "from the
  underground", Midway an Alaskan "from Midway"). Rule added (C1/C2 training frequency < 10 % of post-cutoff), two
  patterns tightened, rebuilt (scan cached in `data/eval/rq1/`): C1 25, C2 25, C3 24 (Overlord: no frames), C4 25,
  990 frames; dropped otherwise ENIAC (7 frames) and the surplus C2 / C4 candidates. Frozen in `probes/CHECKSUMS`
  (terms 252b73da13f8, contexts c16ed6135f90, C4 choice 6de9ae0b4ad7; commit fd4a971), checksums verified on the
  box; scoring of the five models started 18:19 (tmux `rq1score`).
- 2026-12-03 18:19-18:30: `src.eval.probes` on the frozen RQ1 set, five models (code fd4a971; ~5 min) ->
  `reports/rq1/{rq1.json,rq1.md,rq1_items.csv}`, figure `reports/figures/rq1_class_gaps`. Transformer Δ (bits) C1
  +17.1 [+13.5, +20.9], C2 +11.3 [+9.0, +13.9], C3 +3.2 [+0.9, +5.8], C4 +8.5 [+5.8, +11.7]; criterion 1 not met for any
  model (C2 - C3 +8.1 [+4.4, +11.6]). Transformer vs recurrent (paired): larger C1 gap (GRU -2.6 [-3.9, -1.2]),
  smaller C4 gap (GRU +3.2 [+0.7, +5.9]). C4 forced choice: Transformer post-war preferred 52 % [35, 68]; RNN 77 %.
  Then per-byte gaps added to the scorer (3223b5b, labelled as a robustness check added after the first scoring)
  and the five models rescored: primary numbers identical; per byte Transformer C1 2.69, C2 0.66, C3 0.75, C4 0.63.
  Reading in `reports/rq1/README.md`.
- 2026-12-03 18:30-18:45: branch `eval/rq3`. `probes/rq3_topics.csv` (15), `probes/rq3_propositions.csv` (60),
  `src/eval/foresight_build.py`, `src/eval/foresight.py`, tests (5 + crosslingual 6 pass on the box). Context build
  three times before freezing: (1) case-insensitive matching took land surveys ("poles") for Poland; (2) German
  fission pattern matched Uranus / Uraniborg and air_war matched Luftwaffe sports clubs; (3) final: 168 passages, 4
  empty cells (fission late August US / DE, League of Nations German June / August). Frozen (topics d2154397704f,
  propositions 00d6540854bd, contexts 55249f033cc6; commit 32b8676), verified on the box; scored the five models
  (2,268 prompt x wording x context jobs, a few minutes). Transformer Brier none 0.328, US June 0.328, US Aug 0.320,
  DE June 0.333, DE Aug 0.333 (chance 0.25); AUC 0.53-0.57, all CIs include 0.5; mean p 0.72 for true and 0.67 for
  false propositions (yes bias); no context or perspective effect; mid tier better than the KN 5-gram (-0.07 [-0.14,
  -0.02]); criteria not met. Reading in `reports/rq3/README.md`.
- 2026-12-03 18:43-18:50: branch `eval/caqa`. `src/eval/sanity_caqa.py` (+ test; 8 tests pass with test_finetune)
  on the 5080 -> `reports/caqa_sanity/{caqa.json,caqa.md}`. 2,000 items (1,990 pre-1920). With the passage /
  question only (bpb): Transformer 1.277 / 1.771 (gain +0.494 [+0.467, +0.522]), GRU 1.990 / 2.098, LSTM 1.954 /
  2.037, RNN 2.136 / 2.150, KN 5-gram 2.264 / 2.264 (gain 0: the 5-gram never sees the passage). The Transformer's
  1.2766 matches the fine-tuning evaluation's "before" 1.2765. Reading in `reports/caqa_sanity/README.md`.
- 2026-12-03: Quercus read in the user's Chrome (user OK). Progress report graded 19.5/20 (4.88/5; TA Ali Tohidifar,
  11-30): Project Description 4.5/5 (Figure 1 describes input and output in words but shows no real snippet of period
  text or actual prediction; add an example sentence and the model's top next-token guesses or its bpb), Data
  Processing 5/5, Baseline 5/5, Primary Model 5/5; "for the final report: Figure 3b shows a ramp rather than a clean step
  at the cutoff, so regress out the OCR covariate before scoring RQ1 and RQ3, and report how much of the rise survives"
  (done 12-03: 0.212 -> 0.140, about two thirds survive). Final report (due Tue 2026-12-08 23:59, 10 % of the course;
  "final report rubric.pdf", 60 points): LaTeX course template (aps360.sty, template.tex in the project module), main
  text <= 4 pages (5 pages -20 %, longer 0), references unlimited, concise preferred. Rubric: Introduction 2,
  Illustration / Figure 2, Background & Related Work 2 (>= 5 related works), Data Processing 4 (sources, reproducible
  steps, statistics and examples), Architecture 4 (reproducible), Baseline Model 4, Quantitative Results 4, Qualitative
  Results 4 (sample outputs, why chosen, where the model fails), Evaluate Model on New Data 10 (samples never used for
  tuning), Discussion 8, Ethical Considerations 2, Project Difficulty / Quality 6, Structure, Grammar & Mechanics 8.
- 2026-12-03: final report first draft (branch `report/final`): `final_report/final_report.tex` in the course template
  (APS360.sty as for the proposal and progress report), sections named after the 13 rubric items; Figure 1 redrawn with
  a real held-out sentence (1944-01-26, "... a Pearl Harbor in reverse") and the model's top-3 next-token guesses (the
  TA's progress-report remark); Figure 3 = OCR-adjusted per-year curve + RQ1 class gaps; Table 3 = every result of the
  Transformer with its CI; Table 4 = qualitative examples chosen with the user (12-03). Figures rendered on the 5080
  (no matplotlib locally; STIXGeneral as the Times-metric fallback, box widths re-fitted), every figure label >= 7.5 pt
  (only table math superscripts are smaller). Trimmed from 4.5 to 4 pages of main text (references from page 5).
  Public build `final_report.pdf` without name, student number or e-mail (checked by text extraction);
  `final_report_submission.pdf` (gitignored) with them. 11 references added to `docs/references.bib` (Transformer,
  GPT-2, RoPE, SwiGLU, LSTM, GRU, KenLM, MinHash, AdamW, BPE, Brier).
- 2026-12-07: final report checked again against the rubric and both earlier feedbacks (user: "don't repeat the
  errors of the first two reports"). The proposal feedback was re-read on Quercus in full (only a summary had been
  logged): Background -0.5 "several works share a single compressed clause ... give each key work its own sentence and
  one clause tying it to your design"; Data -0.5 "report approximate raw and post-filter token counts per source and
  language"; Illustration -0.5 small, crowded figure text with one label running into another. The 12-03 draft had
  repeated the first two. Changes in `final_report/final_report.tex`: Background rewritten (one sentence per key work
  and what this project takes or does differently); per-source table restored (words after dedup, share kept by the
  OCR gates, tokens seen per period; the progress report's Table 2) and 22.4B tokens left after all filters (sum of
  `reports/audit_v1.md` section 8) stated against the 12.00B seen; Figure 3b labels "compound" / "new sense" no longer
  touch (panel widened; `make_results.py` now fails on tick labels closer than 4 pt, a legend within 3 pt of a panel
  title, or text outside the figure); the 5-gram's missing Val bpb explained; RQ1 and RQ3 say why OCR cancels (same
  sentence / same context: the progress-report TA's request); baselines and initialisation made reproducible (zero
  state per row, full backprop, forget-gate bias 1, KenLM unpruned, N(0, 0.02^2) with output projections / sqrt(48),
  no dropout); qualitative selection rules stated; "the pre-registered criterion (C2 smallest)" named in place of
  "criterion 1"; "20 sources" corrected to 41 (`reports/audit_v1.md` section 1); private people in the papers added
  to Ethics. Cut for space: the fine-tuned copy's sentence, the RQ1 per-byte rows of Table 4 (now in the Discussion
  with CIs), a few clauses. Main text 4 pages, references from page 5; public PDF without name, student number,
  e-mail (checked), submission PDF with them.
- 2026-12-07: the user uploaded the course's final-report `template.tex` and `aps360.sty`. The style file is
  byte-identical to the `APS360.sty` used by the proposal, progress and final reports (sha256 964c020de86b...). The
  template has its own `Illustration` section (as the proposal had); the final report had Figure 1 inside the
  Introduction, so `\section*{Illustration}` was added and "Background and Related Work" renamed to the template's
  "Background \& Related Work"; `\vspace{-0.5in}` after the title as in the template. To stay at 4 pages: tables 3-5
  may float to the top or bottom of a page, section headings 0.15em tighter, and a few clauses shorter (the RQ1
  example list, one Background clause, the German-cap clause now only in Table 2, the example's OCR note). Main text 4
  pages, references from page 5; public PDF without name, student number, e-mail (checked), submission PDF with them.
