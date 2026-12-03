"""Build the RQ3 conditioning contexts (HANDOFF §2, §12; reduced plan agreed with the user 2026-12-03; settings in
config/eval.yaml `rq3`).

For every topic of probes/rq3_topics.csv and every perspective x window: US = American Stories (English), DE = DDB and
Europeana newspapers (German, used in the original); June = 1939-06-01 .. 06-30 (training period, any split; the
fission topic uses 1939-01-01 .. 06-30, HANDOFF 2026-10-06), August = 1939-08-18 .. 08-31 (embargo: conditioning
context only, rule 3). Documents with >= min_matches case-sensitive hits of the topic pattern (proper nouns: "Poles",
not the surveyor's "poles"; "Turkey", not the bird), in seeded hash order; the passage is
up to context_tokens tokens from the first hit's line start (crosslingual.passage); kept if it has >= min_context_tokens
tokens, at least one hit and a letter share >= min_letter_share; contexts_per_cell distinct documents per cell.

    python -m src.eval.foresight_build [--dry-run]
Output: probes/rq3_contexts.csv (topic, perspective, window, k, article_id, date, n_tokens, context) and
reports/rq3/build.md (candidates and contexts per cell). Freeze before scoring (rule 9).
"""
from __future__ import annotations

import argparse
import json

import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import yaml

from src.data.download import load_config, repo_path
from src.data.mixture import uniform
from src.eval.crosslingual import hits, letter_share, passage


def window_docs(cfg: dict, lang: str, sources: list[str], d0: str, d1: str, splits: list[str]) -> pd.DataFrame:
    """article_id, date, split, text of the documents of one language dated d0 .. d1 in the given splits."""
    troot, froot = repo_path(cfg["tokenized"]), repo_path(cfg["filtered"])
    tman = json.loads((troot / "MANIFEST.json").read_text(encoding="utf-8"))
    parts = []
    for key in sorted(tman["outputs"]):
        klang, source = key.split("/")[:2]
        if klang != lang or source not in sources:
            continue
        t = pq.read_table(froot / key, columns=["article_id", "split", "date", "text"],
                          filters=[("date", ">=", d0), ("date", "<=", d1 + "~")])
        t = t.filter(pc.is_in(t.column("split"), pa.array(splits)))
        if t.num_rows:
            parts.append(t.to_pandas())
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=["article_id", "split", "date", "text"])


def pick(docs: pd.DataFrame, pattern: str, tok, rq: dict) -> tuple[list[dict], int]:
    """Up to contexts_per_cell passages from docs (hash order), and the number of candidate documents."""
    if docs.empty:
        return [], 0
    n_hits = hits(pa.array(docs["text"].fillna("").tolist(), type=pa.large_string()), pattern, ignore_case=False)
    cand = docs[n_hits >= int(rq["min_matches"])].sort_values("u")
    got, seen = [], set()
    for r in cand.itertuples():
        ids = passage(r.text or "", pattern, tok, int(rq["context_tokens"]), ignore_case=False)
        text = tok.decode(ids)
        if len(ids) < int(rq["min_context_tokens"]) or text in seen or \
                hits([text], pattern, ignore_case=False)[0] < 1 or \
                letter_share(text) < float(rq["min_letter_share"]):
            continue
        seen.add(text)
        got.append({"article_id": r.article_id, "date": r.date, "n_tokens": len(ids), "context": text})
        if len(got) == int(rq["contexts_per_cell"]):
            break
    return got, int(len(cand))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    from tokenizers import Tokenizer
    cfg = load_config(repo_path("config/paths.yaml"))
    ecfg = yaml.safe_load(repo_path("config/eval.yaml").read_text(encoding="utf-8"))
    rq, seed = ecfg["rq3"], int(ecfg["seed"])
    tok = Tokenizer.from_file(str(repo_path(yaml.safe_load(repo_path("config/tokenizer.yaml").read_text())["file"])))
    topics = pd.read_csv(repo_path(rq["topics"]), dtype=str, keep_default_na=False)
    cache: dict[tuple, pd.DataFrame] = {}
    rows, report = [], []
    for t in topics.itertuples():
        for persp, lang in rq["perspectives"].items():
            pattern = t.en_pattern if lang == "en" else t.de_pattern
            for win, w in rq["windows"].items():
                d0, d1 = rq.get("window_override", {}).get(t.topic, {}).get(win, w["dates"])
                key = (lang, d0, d1, tuple(w["splits"]))
                if key not in cache:
                    d = window_docs(cfg, lang, rq["sources"][lang], d0, d1, w["splits"])
                    d["u"] = uniform(d["article_id"].to_numpy(dtype=object), seed)[1] if len(d) else []
                    cache[key] = d
                    print(f"{lang} {d0} .. {d1} {w['splits']}: {len(d):,} documents", flush=True)
                got, n_cand = pick(cache[key], pattern, tok, rq)
                rows += [{"topic": t.topic, "perspective": persp, "window": win, "k": k, **g} for k, g in enumerate(got)]
                report.append({"topic": t.topic, "perspective": persp, "window": win, "dates": f"{d0} .. {d1}",
                               "documents": len(cache[key]), "candidates": n_cand, "contexts": len(got)})
                print(f"  {t.topic:15} {persp} {win}: candidates {n_cand:5,}  contexts {len(got)}", flush=True)
    rep = pd.DataFrame(report)
    if args.dry_run:
        print(rep.to_string())
        return
    pd.DataFrame(rows).to_csv(repo_path(rq["contexts"]), index=False, lineterminator="\n")
    od = repo_path(cfg["reports"]) / "rq3"
    od.mkdir(parents=True, exist_ok=True)
    lines = ["# RQ3 contexts: build", "", f"Generated by `python -m src.eval.foresight_build`; {len(rows)} contexts, "
             f"{int((rep['contexts'] < int(rq['contexts_per_cell'])).sum())} cells short of {rq['contexts_per_cell']}.", "",
             "| topic | perspective | window | dates | documents | candidates | contexts |", "|---|---|---|---|---|---|---|"]
    lines += [f"| {r.topic} | {r.perspective} | {r.window} | {r.dates} | {r.documents:,} | {r.candidates:,} | {r.contexts} |"
              for r in rep.itertuples()]
    (od / "build.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"-> {rq['contexts']}, {od}/build.md", flush=True)


if __name__ == "__main__":
    main()
