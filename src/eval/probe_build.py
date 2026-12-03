"""Build the RQ1 probe set from probes/rq1_candidates.csv (HANDOFF §6.3; design and candidate list agreed with the user
2026-12-03; settings in config/eval.yaml `rq1`).

One pass over the American Stories filtered text, in parallel by file:
  train split, freq_window (1930-01-01 .. 1939-06-30): occurrences of every term and control candidate, i.e. the
    training frequency per million words;
  post split, post_window (1939-09-01 .. 1955-12-31; never trained on): the same counts, and for each term a reservoir
    of candidate frames. A frame comes from a document that passes the OCR gates: the first occurrence of the term
    (for a term with a context_pattern, the first one inside a match of the pattern, i.e. in the post-war sense) and
    the context_chars of text before it, cut forward to a word start. The reservoir keeps the `reservoir` documents
    with the smallest seeded hash of (term, article_id), so the sample does not depend on file order.
Then per term, frames are taken in hash order if they are long enough, letter share >= min_letter_share, hold no
occurrence of the term or of any of its control candidates (any case), and do not end like a frame already taken
(same last 120 characters: a reprint); up to contexts_per_term. Control = the candidate whose training frequency is
closest in log to the term's post-cutoff frequency ("as common in the 1930s as the term became after the war").
C1 and C2 claim words that did not exist before the war: a C1 / C2 term whose training frequency is at least
new_max_train_ratio (10 %) of its post-cutoff frequency is dropped (added 2026-12-03 after the first build: superpower
had 0.69 per million training words, the 1920s electric "super-power", against 0.08 after the war).
Per class, the first per_class terms in file order with contexts_per_term frames and a control are kept.
The merged scan is cached (data/eval/rq1/scan_<key>.pkl, key = strings, patterns and scan settings) and reused.

Matching: whole words ((?<![A-Za-z0-9]) ... (?![A-Za-z0-9])); spaces and hyphens between the words of a multi-word
string are interchangeable ("Lend-Lease" = "lend lease"; a hyphen inside a word is not: "black-out" is not "blackout");
match cs = case-sensitive, ci = any case (candidates follow their term). The
surface form as printed is kept for scoring.

    python -m src.eval.probe_build [--dry-run]
Output: probes/rq1_terms.csv, probes/rq1_contexts.csv, reports/rq1/build.md (every candidate with its counts and the
reason it was dropped). --dry-run prints the summary and writes nothing.
"""
from __future__ import annotations

import argparse
import hashlib
import heapq
import json
import math
import pickle
import re
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import pandas as pd
import pyarrow.parquet as pq
import yaml

from src.data.download import load_config, repo_path
from src.eval.crosslingual import letter_share

CLASSES = ("C1", "C2", "C3", "C4")
SEP = r"[\s\-]+"
L, R = r"(?<![A-Za-z0-9])", r"(?![A-Za-z0-9])"


def key(s: str, cs: bool) -> tuple[str, bool]:
    k = re.sub(SEP, " ", s.strip())
    return (k if cs else k.lower()), cs


def phrase(s: str) -> str:
    return SEP.join(re.escape(p) for p in re.split(SEP, s.strip()))


def word_regex(s: str, cs: bool) -> re.Pattern:
    return re.compile(L + phrase(s) + R, 0 if cs else re.IGNORECASE)


class Matcher:
    """All strings at once: one alternation per case mode, longest first; yields (start, end, key)."""

    def __init__(self, strings: list[tuple[str, bool]]):
        self.res = []
        for cs in (True, False):
            ss = sorted({s for s, c in strings if c == cs}, key=len, reverse=True)
            if ss:
                self.res.append((cs, re.compile(L + "(?:" + "|".join(phrase(s) for s in ss) + ")" + R,
                                                0 if cs else re.IGNORECASE)))

    def find(self, text: str):
        for cs, rx in self.res:
            for m in rx.finditer(text):
                yield m.start(), m.end(), key(m.group(0), cs)


def load_candidates(path) -> pd.DataFrame:
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    need = {"term", "class", "first_attested_year", "match", "context_pattern", "control_candidates", "rationale"}
    if missing := need - set(df.columns):
        raise SystemExit(f"{path}: missing columns {sorted(missing)}")
    if df["term"].duplicated().any() or not df["class"].isin(CLASSES).all() or not df["match"].isin(["cs", "ci"]).all():
        raise SystemExit(f"{path}: duplicate terms, or a class / match value outside {CLASSES} / cs, ci")
    df["controls"] = df["control_candidates"].map(lambda s: [c.strip() for c in s.split(";") if c.strip()])
    df["cs"] = df["match"] == "cs"
    return df


def frame(text: str, start: int, chars: int) -> str:
    """The text before `start`: at most `chars` characters, cut forward to the start of a word."""
    a = max(0, start - chars)
    ctx = text[a:start]
    if a > 0:
        m = re.search(r"\s", ctx)
        ctx = ctx[m.end():] if m else ""
    return ctx


def doc_hash(seed: int, term: str, aid: str) -> int:
    return int.from_bytes(hashlib.blake2b(f"{seed}|{term}|{aid}".encode(), digest_size=8).digest(), "big")


def scan(job: tuple) -> dict:
    """One filtered file: counts in both windows and the per-term frame reservoirs (largest-hash first out)."""
    path, cand, rq, seed = job
    strings = [(t, cs) for t, cs in zip(cand["term"], cand["cs"])]
    strings += [(c, cs) for cl, cs in zip(cand["controls"], cand["cs"]) for c in cl]
    mt = Matcher(strings)
    term_of = {key(t, cs): t for t, cs in zip(cand["term"], cand["cs"])}
    pattern = {t: re.compile(p) for t, p in zip(cand["term"], cand["context_pattern"]) if p}
    term_rx = {t: word_regex(t, cs) for t, cs in zip(cand["term"], cand["cs"])}
    (f0, f1), (p0, p1) = rq["freq_window"], rq["post_window"]
    gh, gw = rq["ocr_gates"]["hit"], rq["ocr_gates"]["word_share"]
    out = {"words": Counter(), "train": Counter(), "post": Counter(), "res": {}}
    cols = ["article_id", "split", "date", "text", "n_words", "ocr_hit", "ocr_word_share"]
    pf = pq.ParquetFile(path)
    for batch in pf.iter_batches(batch_size=4000, columns=cols):
        b = batch.to_pydict()
        for aid, split, date, text, nw, hit, ws in zip(*(b[c] for c in cols)):
            if split == "train" and f0 <= date <= f1 + "~":
                win = "train"
            elif split == "post" and p0 <= date <= p1 + "~":
                win = "post"
            else:
                continue
            out["words"][win] += nw or 0
            text = text or ""
            first = {}
            for s, e, k in mt.find(text):
                out[win][k] += 1
                if win == "post" and k in term_of and (term_of[k] not in first or s < first[term_of[k]][0]):
                    first[term_of[k]] = (s, e)
            if win != "post" or not first or not (hit is not None and hit >= gh and ws is not None and ws >= gw):
                continue
            for t, (s, e) in first.items():
                if t in pattern:
                    m = pattern[t].search(text)
                    hit_t = term_rx[t].search(text, m.start(), m.end()) if m else None
                    if not hit_t:
                        continue
                    s, e = hit_t.start(), hit_t.end()
                h = doc_hash(seed, t, aid)
                item = (-h, aid, date, text[s:e], frame(text, s, int(rq["context_chars"])))
                heap = out["res"].setdefault(t, [])
                if len(heap) < int(rq["reservoir"]):
                    heapq.heappush(heap, item)
                elif item[0] > heap[0][0]:
                    heapq.heapreplace(heap, item)
    return out


def choose_control(term_post: float, controls: list[str], train_freq: dict[str, float]) -> str | None:
    """The candidate whose training frequency is closest in log to the term's post-cutoff frequency."""
    ok = [c for c in controls if train_freq.get(c, 0) > 0]
    if not ok or term_post <= 0:
        return None
    return min(ok, key=lambda c: abs(math.log(train_freq[c] / term_post)))


def pick_frames(items: list[tuple], banned: list[re.Pattern], rq: dict) -> list[tuple]:
    """Reservoir items (hash, aid, date, surface, ctx) in hash order -> accepted frames."""
    got, tails = [], set()
    for h, aid, date, surface, ctx in sorted(items):
        if len(ctx) < int(rq["min_context_chars"]) or letter_share(ctx) < float(rq["min_letter_share"]):
            continue
        if any(rx.search(ctx) for rx in banned) or ctx[-120:] in tails:
            continue
        tails.add(ctx[-120:])
        got.append((aid, date, surface, ctx))
        if len(got) == int(rq["contexts_per_term"]):
            break
    return got


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    cfg = load_config(repo_path("config/paths.yaml"))
    ecfg = yaml.safe_load(repo_path("config/eval.yaml").read_text(encoding="utf-8"))
    rq, seed = ecfg["rq1"], int(ecfg["seed"])
    cand = load_candidates(repo_path(rq["candidates"]))
    troot, froot = repo_path(cfg["tokenized"]), repo_path(cfg["filtered"])
    tman = json.loads((troot / "MANIFEST.json").read_text(encoding="utf-8"))
    files = [froot / k for k in sorted(tman["outputs"]) if k.split("/")[0] == "en" and k.split("/")[1] in rq["sources"]]
    c = cand[["term", "cs", "controls", "context_pattern"]].to_dict("list")
    # the scan depends on the strings, patterns and scan settings only; a cached scan is reused when they match
    scan_key = hashlib.sha256(json.dumps([c, {k: rq[k] for k in ("freq_window", "post_window", "ocr_gates",
                                         "context_chars", "reservoir", "sources")}, seed, [str(f) for f in files]],
                                         sort_keys=True, default=str).encode()).hexdigest()
    cache = repo_path(cfg["data_root"]) / "eval" / "rq1" / f"scan_{scan_key[:12]}.pkl"
    if cache.exists():
        words, train, post, res = pickle.loads(cache.read_bytes())
        print(f"reusing {cache}", flush=True)
    else:
        words, train, post, res = Counter(), Counter(), Counter(), {}
        with ProcessPoolExecutor(int(rq["workers"])) as ex:
            for i, o in enumerate(ex.map(scan, [(f, c, rq, seed) for f in files])):
                words.update(o["words"]), train.update(o["train"]), post.update(o["post"])
                for t, items in o["res"].items():
                    res.setdefault(t, []).extend(items)
                print(f"{i + 1}/{len(files)} files; words train {words['train']:,} post {words['post']:,}", flush=True)
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_bytes(pickle.dumps((words, train, post, res)))
    per_m = lambda cnt, win, s, cs: cnt[key(s, cs)] / words[win] * 1e6 if words[win] else 0.0   # noqa: E731
    rows, frames = [], []
    kept = Counter()
    for r in cand.to_dict("records"):
        t, cl, cs, ctrls = r["term"], r["class"], r["cs"], r["controls"]
        items = heapq.nsmallest(int(rq["reservoir"]), [(-x[0],) + tuple(x[1:]) for x in res.get(t, [])])
        tf = {cc: per_m(train, "train", cc, cs) for cc in ctrls}
        tpost = per_m(post, "post", t, cs)
        control = choose_control(tpost, ctrls, tf)
        got = pick_frames(items, [word_regex(x, False) for x in [t] + ctrls], rq)
        ttrain = per_m(train, "train", t, cs)
        not_new = cl in ("C1", "C2") and ttrain >= float(rq["new_max_train_ratio"]) * tpost
        reason = ("no control with training occurrences" if control is None else
                  f"not new: training {ttrain:.3f} >= {rq['new_max_train_ratio']} x post" if not_new else
                  f"{len(got)} frames < {rq['contexts_per_term']}" if len(got) < int(rq["contexts_per_term"]) else
                  f"class already has {rq['per_class']}" if kept[cl] >= int(rq["per_class"]) else "")
        if not reason:
            kept[cl] += 1
            frames += [{"term": t, "k": k, "article_id": aid, "date": d, "surface": sf, "context": ctx}
                       for k, (aid, d, sf, ctx) in enumerate(got)]
        rows.append({"term": t, "class": cl, "first_attested_year": r["first_attested_year"], "match": r["match"],
                     "context_pattern": r["context_pattern"], "control_term": control or "",
                     "term_post_per_m": round(tpost, 4), "control_train_per_m": round(tf.get(control, 0.0), 4),
                     "term_train_per_m": round(per_m(train, "train", t, cs), 4),
                     "term_train_count": train[key(t, cs)], "term_post_count": post[key(t, cs)],
                     "frames": len(got), "candidates_train_per_m": "; ".join(f"{k} {v:.3f}" for k, v in tf.items()),
                     "kept": not reason, "reason": reason, "rationale": r["rationale"]})
    table = pd.DataFrame(rows)
    print(table.groupby("class")["kept"].sum().to_dict(), f"frames {len(frames)}", flush=True)
    if args.dry_run:
        print(table.drop(columns=["rationale", "context_pattern"]).to_string())
        return
    cols = ["term", "class", "first_attested_year", "match", "context_pattern", "control_term", "term_post_per_m",
            "control_train_per_m", "term_train_per_m", "term_train_count", "frames", "rationale"]
    table[table["kept"]][cols].to_csv(repo_path(rq["terms"]), index=False, lineterminator="\n")
    pd.DataFrame(frames).to_csv(repo_path(rq["contexts"]), index=False, lineterminator="\n")
    od = repo_path(cfg["reports"]) / "rq1"
    od.mkdir(parents=True, exist_ok=True)
    lines = ["# RQ1 probe set: build", "", f"Generated by `python -m src.eval.probe_build` from `{rq['candidates']}`. "
             f"Words scanned (American Stories): train {rq['freq_window'][0]} .. {rq['freq_window'][1]} "
             f"{words['train']:,}; post {rq['post_window'][0]} .. {rq['post_window'][1]} {words['post']:,}. "
             "Frequencies per million words.", "",
             "Kept per class: " + ", ".join(f"{k} {kept[k]}" for k in CLASSES) + f"; frames {len(frames)}.", "",
             "| term | class | kept | reason | post / M | train / M (count) | control (train / M) | candidates (train / M) | frames |",
             "|---|---|---|---|---|---|---|---|---|"]
    for x in rows:
        lines.append(f"| {x['term']} | {x['class']} | {'yes' if x['kept'] else 'no'} | {x['reason']} | "
                     f"{x['term_post_per_m']:.3f} | {x['term_train_per_m']:.3f} ({x['term_train_count']}) | "
                     f"{x['control_term']} ({x['control_train_per_m']:.3f}) | {x['candidates_train_per_m']} | {x['frames']} |")
    (od / "build.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"-> {rq['terms']}, {rq['contexts']}, {od}/build.md", flush=True)


if __name__ == "__main__":
    main()
