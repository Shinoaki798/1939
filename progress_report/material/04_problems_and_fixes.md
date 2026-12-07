# Problems and fixes

Each entry: problem → cause → fix → effect. Material for the "challenges" part of the reports.

## Data access

1. **Remote box behind a metered VPN.** The 5080 (in China) reaches Hugging Face and GitHub only
   through a Windows-side proxy with ~50 GB left; WSL cannot use it. → Bulk sources that would exceed
   the budget (Chronicling America, 68 GB) and slow archive.org items were fetched on the local PC and
   shipped as ingested parquet through Baidu Netdisk; code reaches the box as a `git bundle` over SSH
   when GitHub is down. → No VPN-limited stage on the critical path.
2. **archive.org failures.** A storage node returned HTTP 500 for whole items; lending copies answered
   401/403. → Fall back to the item's replica nodes (d1/d2); give up on restricted items instead of
   pausing 30 min per attempt.
3. **JFM (zbMATH) OAI harvest lost its resumption token, and a new walk returns records in a different
   order.** → Pages are keyed per walk and saved only when they hold unseen record identifiers; the
   harvest stops when every identifier is saved (99.79 %).
4. **Caselaw volumes overwrote each other** (volume numbers repeat across reporters). → File names
   `<reporter>__<vol>`; the downloader refuses tables whose keys share a file name; 120 volumes refetched.
5. **Jobs on the local PC died** when the Claude app restarted, when a visible console window was
   closed, and after a Windows Update restart. → Long jobs start through WMI with a hidden window; all
   chains resume from verified files.

## Scale on one machine

6. **MinHash matching read 29 TB in 3.4 h** from a 33.6 GB memory-mapped signature file (random
   access). → Verification on 8-bit b-bit signatures held in RAM (bias-corrected), vectorised union-find
   band by band, documents under 25 words exact-only, band keys streamed instead of 50 GB of temporary
   files. → English dedup of 65.7M documents finished in one run.
7. **Out of memory in selection and signing** (one American Stories year exceeds a worker's RAM; 14
   signing workers). → Batched writes (50k rows), 8 workers, preallocated arrays.
8. **Out of memory in the reprint pass (2b)** — one worker reached 22.5 GB: 358 English-detected
   German pages made every year 1900-39 eligible, and each year was loaded whole as Python lists,
   including years with complete books. → 2b sources per language (English: Chronicling America and
   Federal Register, only 1930-39), the previous year streamed into a Bloom filter, year shards reused.
   → 22 min, 5 GB per worker.
9. **Windows paged ~160 GB/h to the SSD** (its wear counter moved from 1 % to 2 %): the filter held
   each input's whole output in memory (~5 GB per worker), the WSL VM filled its 48 GB and Windows was
   left with 3 GB. Found with Hyper-V virtual-disk counters (the VM wrote 3 GB in 3 min, the disk 11.7
   GB, 8.2 GB of it page-outs). → Output written in 20k-row groups (1.4-1.7 GB per worker); paging 0.
10. **CPU at 88.6 °C / 154 W** with 14 workers. → 8 workers (~80 °C); temperatures, memory and SSD
    writes checked every 10 minutes with alarms (CPU 90 °C, GPU 85 °C, SSD 75 °C, Windows memory
    < 1.5 GB).

## Correctness found during the run

11. **German paragraph dedup did nothing**: DDB and Europeana pages are one line of ~3,000 words, and
    blocks were cut only at line breaks, so a page was a single block. → Long lines are cut at the first
    sentence end past 60 words. → 2.2M German reprint blocks removed (155M words) instead of whole-page
    matches only.
12. **German-language American Stories is unusable**: Fraktur was OCR'd as Latin script ("Beiten ber,
    iino Die 8inter bodIt"); the OCR gate removes 99 %. → Documented; the German-language US slice is
    effectively Chronicling America's ~6M words.
13. **Audit mixture counted science twice** (shares summed to 111 %). → Science reserved inside the
    budget.
14. **Mixture**: PyYAML read `7.37e9` as a string (needs `7.37e+9`); chunks of one journal volume sat in
    both language pools under one id; the 10 % science rule was exceeded once the German cap bound;
    the caps left 0.89B of the 12B budget unused. → Signed exponents, per-language parent ids, science
    capped at 10 % of each language, the 1920s fill the remainder (user).
15. **Extraction artefacts in training-only sources** (Europeana repeated words at line breaks, spaced
    punctuation in DDB/RSC, ⸗ line-end hyphens, Congressional Record without commas). → Normalised at
    shard time; American Stories untouched so the scored text is the original.
16. **The 1920-22 spike** (English 1.1-1.2B words a year vs ~0.25B in 1925-29) is real: Chronicling
    America digitised public-domain years (≤ 1922) first. The recency weighting damps it in the mixture.

## Tooling

17. **Remote shell quoting**: the box's SSH shell is Windows cmd, which breaks nested quotes containing
    `|`; multi-line PowerShell piped to stdin fails silently. → Remote work goes through
    `wsl -d Ubuntu -- bash -s` with a heredoc; PowerShell one-liners or `-File` scripts.

18. **A silent SSD writer: WSLg's weston crash loop** on the 5080 (no GUI apps are used): a 171 MB dump
    every 103 s, ~6 GB/h. Found while cleaning the disk (`Temp\wsl-crashes` refilled after deletion).
    → WSLg disabled (`guiApplications=false`).

19. **The WSL page cache starves Windows again** during tokenisation (36 GB of cache, Windows 1.1 GB
    free, paging up to ~700 MB/s). → Page cache dropped every 2 min while the job runs
    (`scripts/drop_cache_loop.sh`, root, via WMI). Lasting fix proposed: a lower WSL memory cap so the
    guest trims its own cache.

20. **The proposal page limit is 2 pages of main text, not 3** (Quercus rubric). The committed proposal
    fitted; the 2026-10-14 edits and the architecture figure did not. → Figure stacked into Figure 1,
    sentences trimmed; page fill measured with a ragged-bottom probe build (`\pagetotal` before each
    section) instead of by eye.

21. **TinyTeX `tlmgr update --self` fails on Windows** ("failed to rename temp\updater-w32"; the old
    repository mirror also had no verified key). → Missing packages unpacked from the TeX Live archive on
    CTAN into `texmf-local`.

22. **Autocast silently runs cuDNN RNNs in float16** even under `torch.autocast(dtype=torch.bfloat16)`; without a
    gradient scaler, fp16 gradients can underflow and training degrades without an error. Found when evaluation
    (outside autocast) failed on Half x Float. -> The recurrent baselines run the recurrence on bf16 copies of the
    fp32 weights (`torch.func.functional_call` with autocast off); same speed.

23. **Stream build memory**: 25M article ids as Python strings in pandas took the WSL guest to 33 GB. -> Ids hashed
    to 64 bits per file as they are read; only numeric columns kept; Arrow strings only for `order.parquet`.

24. **KenLM vs Boost 1.90**: CMake no longer finds a `boost_system` component (header-only since 1.69). -> Dropped it
    from KenLM's `find_package` list on the box.

25. **The 5080 powers off under sustained load** (2026-10-21 02:42 during the GRU run; also 10-17 twice and in
    August): Kernel-Power 41 with BugcheckCode 0, no dump, no WHEA, no GPU driver reset -- a hard power loss or hang,
    not a software crash. The training log's tail became NUL bytes (data not yet flushed). -> Checkpoints are written
    atomically and survived; the log is truncated to its last complete line before resuming. Closed 2026-10-22: the
    user checked the cause on their side (a tripped household breaker was the question) and decided on no change --
    no GPU power cap, no hardware work, the 5080 is used as before; checkpoints every 500 steps stay the protection.
26. **PowerShell started through WMI is denied on the 5080** (2026-10-22): `Win32_Process.Create` of
    `powershell.exe` (directly or via cmd) prints "Access is denied" and exits; cmd.exe and wsl.exe start fine,
    and PowerShell run directly in the SSH session works. -> Detached jobs keep going through wsl.exe
    (`scripts/start_download.ps1`); Windows-side admin steps (VHD compaction) are run in the SSH session or by
    the user, not routed around the block.
    (Upload to the 5080 is ~9 KB/s: repo updates go as a pack of only the objects the box lacks.)

27. **tmux target names match by prefix** (2026-10-29): a waiting job in session `ft2b` polled
    `tmux has-session -t ft2` to wait for the fine-tuning session `ft2`; after `ft2` ended the name still
    matched `ft2b` itself, so the wait never ended (~20 min of idle GPU). -> Exact-match targets `-t =name`,
    or session names that are no prefix of another; the job was started by hand.
28. **Figure text too small in the progress-report draft** (2026-11-19): the proposal lost 0.5 on Illustration
    for small, crowded figure text, and the draft repeated it (figures drawn 7.6-11 in wide, scaled to the 5.5 in
    text width, printed at 5-6 pt). -> Every figure drawn at 5.5 in with 7.5-8.5 pt fonts, nothing scaled; the
    scripts assert that labels stay inside their boxes; smallest figure text in the built PDF 7.5 pt. The larger
    figures cost about 10 lines, recovered by shorter captions and a few trimmed sentences.
29. **The per-year curve could not be OCR-adjusted from the saved results** (2026-12-03): `bpb_by_year.py` kept
    only yearly totals. -> It now also writes per-document NLL; all five models were rescored on the same frozen
    sets (50 min) and the yearly numbers came out byte-identical, which doubles as a reproducibility check.
30. **6.7 % of English held-out documents have no OCR score** (2026-12-03): fewer than 20 scorable tokens give NaN
    (held-out documents are not gated, so they stay in the sets). Dropping them would change the reported curve. ->
    Pooled mean plus an indicator (missing-indicator method); they are 0.8 % of bytes, indicator coefficient +0.30 bpb.
31. **1939 mixes documents from both sides of the cutoff** (2026-12-03): one fixed effect for 1939 would let the
    January-June vs September-December contrast leak into the OCR coefficient. -> The fixed-effect groups split 1939
    at the cutoff; the yearly adjusted value is the byte-weighted mean of the per-document adjusted bpb (same formula).
32. **A "new" compound that was old** (2026-12-03): the first RQ1 build kept superpower as a C2 coinage, but it has
    937 training hits (0.69 per million words; the 1920s-30s electric "super-power" grids) against 0.08 per million
    after the war. -> Rule for C1 / C2 (training frequency < 10 % of post-cutoff), applied before any scoring; it drops
    only superpower. Other spot checks: "Iwo Jima" is rare in post-cutoff American Stories (3 hits in 1945, "Iwo"
    alone 40; OCR), sonar's frames are mostly a Key West paper's sports columns ("Fleet Sonar School" teams) -- kept
    by the rule, noted as a limitation.
33. **Hyphens inside a word do not match** (2026-12-03): the matcher treats spaces and hyphens between words as
    the same ("Lend-Lease" = "lend lease") but not a hyphen inside a word, so "black-out curtain" is not found as
    "blackout curtain". Accepted: blackout curtain still has 10 frames; the frequency of such terms is a lower bound.
34. **Case-insensitive topic matching picked land surveys for Poland** (2026-12-03): the first RQ3 context build
    reused `crosslingual.hits` / `passage`, which ignore case, so "poles to a stake" (a surveyor's unit) counted as
    "Poles". -> Both functions take `ignore_case` (default unchanged, so the cross-lingual check is untouched); the RQ3
    builder matches case-sensitively; rebuilt before freezing.
35. **The final-report draft repeated two proposal deductions** (found 2026-12-07): the proposal feedback had been
    logged only as a summary ("Background -0.5", "Data -0.5: per-source counts"), so the 12-03 draft again packed
    three related works into one clause each and dropped the per-source table the progress report had. -> Full
    feedback text read on Quercus and checked item by item; both fixed. Lesson: log graders' feedback verbatim.
