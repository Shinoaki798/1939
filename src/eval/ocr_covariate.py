"""OCR quality as a covariate of the per-year bpb curve (TASKS Phase 5; HANDOFF §5.3, success criterion 2;
design agreed with the user 2026-12-03; settings in config/eval.yaml `ocr_covariate`).

Unit: one held-out document of the per-year sets, scored by src.eval.bpb_by_year (per-document NLL in
data/eval/bpb_by_year/scores/<run>/<lang>.parquet); bpb_i = NLL_i / ln 2 / bytes_i. Held-out documents were drawn
before the OCR gates and are not gated, so the sets span the whole OCR range. Covariates: the two scores of the
filter stage (lexicon hit rate `ocr_hit`, word-like share `ocr_word_share`); a document with < 20 scorable tokens
has no score: it is filled with the pooled mean and flagged by `ocr_missing` (missing-indicator method). The
robustness variant adds log document bytes (`log_bytes`).

Fit: byte-weighted least squares with year fixed effects, bpb_i = a_year + b . x_i, where the cutoff year is two
groups (1939-01..06 and 1939-09..12). The fixed effects absorb everything that differs between groups (the cutoff
included), so b is estimated only from documents of the same group. Byte weights make each year's weighted mean the reported per-year bpb (total NLL / total bytes).
Adjusted curve: adj(year) = bpb(year) - b . (mean x(year) - mean x(all years)), every year at the pooled OCR quality;
per document adj_i = bpb_i - b . (x_i - mean x(all years)).

Step or slope (criterion 2): documents dated inside `window` (Test-A, 1939 H1, Test-B; the embargo is not in the
sets), t = years from the cutoff (1939-07-01), post = t > 0; byte-weighted LS of adj_i on [1, t, post, post*t]:
`jump` = coefficient of post (the step at the cutoff), `slope_change` = of post*t, `pre_slope` = of t, `post_slope`
= their sum (bpb per year). `local` = byte-weighted adj of 1939-09..12 minus 1939-01..06. `gap` = mean adjusted
1940-55 minus mean adjusted 1930-38 (yearly values). The "raw" variant (no covariate) gives the same numbers unadjusted.

CIs: 95 % percentile bootstrap, documents resampled within each year (as the per-year CIs of bpb_by_year), b refitted
in every resample (rule 8). The resamples are the same for every variant and every model (paired).

    python -m src.eval.ocr_covariate [--runs main_s335m,gru_50m] [--langs en,de]
Output: reports/ocr_covariate/<run>.json, reports/ocr_covariate/summary.md; covariates cached in
data/eval/bpb_by_year/<lang>_covariates.parquet.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import math

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import yaml

from src.data.download import load_config, repo_path
from src.eval.bpb_by_year import scores_path

OCR = ("ocr_hit", "ocr_word_share")
STEP = ("pre_slope", "jump", "slope_change", "post_slope")


def sha256(path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def covariates(cfg: dict, ecfg: dict, lang: str, ids: set[str]) -> tuple[pd.DataFrame, str]:
    """article_id, date, ocr_hit, ocr_word_share of the held-out documents in `ids` (cached), and the cache's sha256."""
    path = repo_path(cfg["data_root"]) / "eval" / "bpb_by_year" / f"{lang}_covariates.parquet"
    if path.exists():
        c = pq.read_table(path).to_pandas()
        if ids <= set(c["article_id"]):
            return c, sha256(path)
    troot, froot = repo_path(cfg["tokenized"]), repo_path(cfg["filtered"])
    tman = json.loads((troot / "MANIFEST.json").read_text(encoding="utf-8"))
    sources = ecfg["bpb_by_year"][lang]["sources"]
    want = pa.array(sorted(ids))
    parts = []
    for key in sorted(tman["outputs"]):
        klang, source = key.split("/")[:2]
        if klang != lang or source not in sources:
            continue
        t = pq.read_table(froot / key, columns=["article_id", "split", "date", *OCR])
        t = t.filter(pc.and_(pc.equal(t.column("split"), "holdout"), pc.is_in(t.column("article_id"), want)))
        parts.append(t.drop(["split"]).to_pandas())
    c = pd.concat(parts, ignore_index=True)
    if c["article_id"].duplicated().any() or set(c["article_id"]) != ids:
        raise ValueError(f"{lang}: covariates do not match the scored documents one to one")
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pandas(c, preserve_index=False), path, compression="zstd")
    return c, sha256(path)


def prepare(scores: pd.DataFrame, cov: pd.DataFrame, cutoff: str) -> pd.DataFrame:
    """One row per document, sorted by year: bpb, w (bytes), t (years from the cutoff), covariate columns."""
    d = scores.merge(cov, on="article_id", how="left", validate="one_to_one")
    d = d.sort_values("year", kind="stable").reset_index(drop=True)
    d["w"] = d["n_bytes"].astype(np.float64)
    d["bpb"] = d["nll"] / math.log(2) / d["w"]
    date = pd.to_datetime(d["date"], format="%Y-%m-%d", errors="coerce")
    d["t"] = (date - pd.Timestamp(cutoff)).dt.days / 365.25
    miss = d[list(OCR)].isna().any(axis=1)
    d["ocr_missing"] = miss.astype(np.float64)
    for c in OCR:
        obs = d[c].notna()
        d[c + "_obs"] = d[c]
        d[c] = d[c].fillna(float(np.average(d.loc[obs, c], weights=d.loc[obs, "w"])))
    d["log_bytes"] = np.log(d["w"])
    # fixed-effect group: the year, but the cutoff year is split at the cutoff, so that no group mixes documents
    # from before and after it (1939-01..06 and 1939-09..12)
    d["fe"] = d["year"].astype(np.int64) * 2 + ((d["year"] == pd.Timestamp(cutoff).year) & (d["t"] > 0))
    return d


def fit(y: np.ndarray, w: np.ndarray, X: np.ndarray, g: np.ndarray, G: int) -> dict:
    """Weighted LS with fixed effects for the groups g (years); X may have no columns."""
    sw = np.bincount(g, w, G)
    my = np.bincount(g, w * y, G) / sw
    k = X.shape[1]
    if not k:
        return {"b": np.zeros(0), "r2": 0.0, "raw": my, "adj": my, "adj_i": y}
    mX = np.stack([np.bincount(g, w * X[:, j], G) for j in range(k)], 1) / sw[:, None]
    Xd, yd = X - mX[g], y - my[g]
    WX = Xd * w[:, None]
    live = (WX * Xd).sum(0) > 1e-12 * w.sum()          # a covariate with no within-year variation gets b = 0
    b = np.zeros(k)
    b[live] = np.linalg.solve((WX.T @ Xd)[np.ix_(live, live)], (WX.T @ yd)[live])
    r2 = 1.0 - float((w * (yd - Xd @ b) ** 2).sum() / (w * yd ** 2).sum())
    xbar = (w[:, None] * X).sum(0) / w.sum()
    return {"b": b, "r2": r2, "raw": my, "adj": my - (mX - xbar) @ b, "adj_i": y - (X - xbar) @ b}


def wmean(a: np.ndarray, w: np.ndarray) -> float:
    s = w.sum()
    return float((a * w).sum() / s) if s > 0 else float("nan")


def step(adj_i: np.ndarray, w: np.ndarray, t: np.ndarray, m: np.ndarray) -> np.ndarray:
    """[pre_slope, jump, slope_change, post_slope] of the byte-weighted piecewise-linear fit on the rows m."""
    tt, ww, yy = t[m], w[m], adj_i[m]
    post = (tt > 0).astype(np.float64)
    D = np.column_stack([np.ones_like(tt), tt, post, post * tt])
    WD = D * ww[:, None]
    c = np.linalg.solve(WD.T @ D, WD.T @ yy)
    return np.array([c[1], c[2], c[3], c[1] + c[3]])


def statistics(d: pd.DataFrame, w: np.ndarray, names: list[str], groups: dict, masks: dict,
               gap_idx: tuple[np.ndarray, np.ndarray]) -> dict:
    """b from the fixed-effect groups; the adjusted curve is the byte-weighted mean of adj_i per year
    (= bpb(year) - b . (mean x(year) - mean x(all)))."""
    (fe, n_fe), (g, G) = groups["fe"], groups["year"]
    f = fit(d["bpb"].to_numpy(), w, d[names].to_numpy(np.float64), fe, n_fe)
    a = f["adj_i"]
    adj = np.bincount(g, w * a, G) / np.bincount(g, w, G)
    lo, hi = masks["local_pre"], masks["local_post"]
    local = wmean(a[hi], w[hi]) - wmean(a[lo], w[lo])
    gap = adj[gap_idx[1]].mean() - adj[gap_idx[0]].mean()
    return {"b": f["b"], "r2": f["r2"], "adj": adj, "step": step(a, w, d["t"].to_numpy(), masks["window"]),
            "local": local, "gap": gap}


def resample_counts(g: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """How often each document is drawn when every year (g sorted) is resampled with replacement to its size."""
    n = len(g)
    starts = np.searchsorted(g, g, side="left")
    sizes = np.searchsorted(g, g, side="right") - starts
    idx = starts + (rng.random(n) * sizes).astype(np.int64)
    return np.bincount(idx, minlength=n).astype(np.float64)


def analyse(d: pd.DataFrame, oc: dict, n_boot: int, seed: int) -> dict:
    years, g = np.unique(d["year"].to_numpy(), return_inverse=True)
    fes, fe = np.unique(d["fe"].to_numpy(), return_inverse=True)
    groups = {"year": (g, len(years)), "fe": (fe, len(fes))}
    t = d["t"].to_numpy()
    dated = ~np.isnan(t)
    within = lambda a, b: dated & (t >= ts(oc, a)) & (t <= ts(oc, b))   # noqa: E731
    masks = {"window": within(*oc["window"]), "local_pre": within(*oc["local"][0]),
             "local_post": within(*oc["local"][1])}
    gap_idx = tuple(np.flatnonzero((years >= y0) & (years <= y1)) for y0, y1 in oc["gap"])
    w = d["w"].to_numpy()
    point = {v: statistics(d, w, names, groups, masks, gap_idx) for v, names in oc["variants"].items()}
    rng = np.random.default_rng(seed)
    boot = {v: [] for v in point}
    for _ in range(n_boot):
        wb = w * resample_counts(g, rng)
        for v, names in oc["variants"].items():
            boot[v].append(statistics(d, wb, names, groups, masks, gap_idx))
    r = lambda x: round(float(x), 5)                                     # noqa: E731
    ci = lambda p, s: [r(p), r(np.nanpercentile(s, 2.5)), r(np.nanpercentile(s, 97.5))]   # noqa: E731
    out, draws = {}, {}
    for v, names in oc["variants"].items():
        p, B = point[v], boot[v]
        adj_b = np.stack([b["adj"] for b in B])
        draws[v] = {"point": {**dict(zip(STEP, p["step"])), "local": p["local"], "gap": p["gap"]},
                    "boot": {**{k: np.array([b["step"][j] for b in B]) for j, k in enumerate(STEP)},
                             "local": np.array([b["local"] for b in B]), "gap": np.array([b["gap"] for b in B])}}
        out[v] = {
            "covariates": names,
            "coef": {n: ci(p["b"][j], [b["b"][j] for b in B]) for j, n in enumerate(names)},
            "r2_within": r(p["r2"]),
            "years": [{"year": int(y), "adjusted": r(p["adj"][i]), "ci_lo": r(np.percentile(adj_b[:, i], 2.5)),
                       "ci_hi": r(np.percentile(adj_b[:, i], 97.5))} for i, y in enumerate(years)],
            "step": {k: ci(p["step"][j], [b["step"][j] for b in B]) for j, k in enumerate(STEP)},
            "local": ci(p["local"], [b["local"] for b in B]),
            "gap": ci(p["gap"], [b["gap"] for b in B]),
        }
    yr = []
    for i, y in enumerate(years):
        s = d[g == i]
        obs = s["ocr_missing"] == 0
        yr.append({"year": int(y), "documents": int(len(s)), "bytes": int(s["w"].sum()),
                   "bpb": r(np.average(s["bpb"], weights=s["w"])),
                   "ocr_hit": r(np.average(s.loc[obs, "ocr_hit_obs"], weights=s.loc[obs, "w"])),
                   "ocr_word_share": r(np.average(s.loc[obs, "ocr_word_share_obs"], weights=s.loc[obs, "w"])),
                   "missing_bytes_share": r(s.loc[~obs, "w"].sum() / s["w"].sum())})
    info = {"documents": int(len(d)), "ocr_missing_documents": int(d["ocr_missing"].sum()),
            "ocr_missing_bytes_share": r(d.loc[d["ocr_missing"] == 1, "w"].sum() / d["w"].sum()),
            "undated_documents": int((~dated).sum()), **{f"{k}_documents": int(m.sum()) for k, m in masks.items()}}
    return {"info": info, "years": yr, "variants": out, "_draws": draws}


def paired(base: dict, other: dict, variant: str) -> dict:
    """other minus base for every step statistic; CIs from the shared resamples (same documents, same draws)."""
    a, b = base[variant], other[variant]
    return {k: [round(float(b["point"][k] - a["point"][k]), 5),
                round(float(np.nanpercentile(b["boot"][k] - a["boot"][k], 2.5)), 5),
                round(float(np.nanpercentile(b["boot"][k] - a["boot"][k], 97.5)), 5)] for k in a["point"]}


def ts(oc: dict, date: str) -> float:
    return (pd.Timestamp(date) - pd.Timestamp(oc["cutoff"])).days / 365.25


def fmt(c: list) -> str:
    return f"{c[0]:+.4f} [{c[1]:+.4f}, {c[2]:+.4f}]"


def summary(results: dict) -> str:
    out = ["# OCR quality as a covariate of the per-year bpb curve", "",
           "Generated by `python -m src.eval.ocr_covariate`; design in its docstring (agreed 2026-12-03). Byte-weighted",
           "LS with year fixed effects on held-out documents; 95 % CIs from 1,000 resamples of documents within years.",
           "Step / slope: piecewise-linear fit of the adjusted document bpb on 1930-01-01 .. 1945-12-31, t in years from",
           "1939-07-01; slopes in bpb per year. local = 1939-09..12 minus 1939-01..06. gap = mean 1940-55 minus mean 1930-38.", ""]
    for lang in ("en", "de"):
        rows = [(run, res[lang]) for run, res in results.items() if lang in res]
        if not rows:
            continue
        out += [f"## {'English (American Stories, scored)' if lang == 'en' else 'German (reported only)'}", ""]
        i0 = rows[0][1]["info"]
        out += [f"{i0['documents']:,} documents; OCR score missing for {i0['ocr_missing_documents']:,} "
                f"({100 * i0['ocr_missing_bytes_share']:.1f} % of bytes); step window {i0['window_documents']:,}, "
                f"local {i0['local_pre_documents']:,} / {i0['local_post_documents']:,} documents.", ""]
        out += ["| model | variant | coefficients | within R² | jump | slope change | pre slope | post slope | local | gap |",
                "|---|---|---|---|---|---|---|---|---|---|"]
        for run, res in rows:
            for v, s in res["variants"].items():
                coef = "; ".join(f"{k} {c[0]:+.3f} [{c[1]:+.3f}, {c[2]:+.3f}]" for k, c in s["coef"].items()) or "-"
                st = s["step"]
                out.append(f"| {run} | {v} | {coef} | {s['r2_within']:.3f} | {fmt(st['jump'])} | {fmt(st['slope_change'])} "
                           f"| {fmt(st['pre_slope'])} | {fmt(st['post_slope'])} | {fmt(s['local'])} | {fmt(s['gap'])} |")
        out.append("")
        base = rows[0][0]
        out += [f"Paired differences, model minus {base} (same documents and resamples):", "",
                "| model | variant | jump | slope change | post slope | local | gap |", "|---|---|---|---|---|---|---|"]
        for run, res in rows[1:]:
            for v, s in res[f"paired_minus_{base}"].items():
                out.append(f"| {run} | {v} | {fmt(s['jump'])} | {fmt(s['slope_change'])} | {fmt(s['post_slope'])} "
                           f"| {fmt(s['local'])} | {fmt(s['gap'])} |")
        out.append("")
        run, res = rows[0]
        adj = {v: {y["year"]: y for y in s["years"]} for v, s in res["variants"].items()}
        out += [f"### {run}: per year", "",
                "| year | documents | mean ocr_hit | mean word share | missing bytes | raw bpb | OCR-adjusted [95 % CI] | + length |",
                "|---|---|---|---|---|---|---|---|"]
        for y in res["years"]:
            a, b = adj["ocr"][y["year"]], adj["ocr_length"][y["year"]]
            out.append(f"| {y['year']} | {y['documents']:,} | {y['ocr_hit']:.4f} | {y['ocr_word_share']:.4f} | "
                       f"{100 * y['missing_bytes_share']:.1f} % | {y['bpb']:.4f} | {a['adjusted']:.4f} "
                       f"[{a['ci_lo']:.4f}, {a['ci_hi']:.4f}] | {b['adjusted']:.4f} |")
        out.append("")
    return "\n".join(out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", help="comma-separated (default: config ocr_covariate.runs)")
    ap.add_argument("--langs", default="en,de")
    args = ap.parse_args()
    cfg = load_config(repo_path("config/paths.yaml"))
    ecfg = yaml.safe_load(repo_path("config/eval.yaml").read_text(encoding="utf-8"))
    oc = ecfg["ocr_covariate"]
    runs = args.runs.split(",") if args.runs else oc["runs"]
    out_dir = repo_path(cfg["reports"]) / "ocr_covariate"
    out_dir.mkdir(parents=True, exist_ok=True)
    results: dict[str, dict] = {run: {} for run in runs}
    for lang in args.langs.split(","):
        cov = None
        for run in runs:
            path = scores_path(cfg, run, lang)
            sha = sha256(path)
            rep = json.loads((repo_path(cfg["reports"]) / run / "bpb_by_year.json").read_text(encoding="utf-8"))
            if rep.get("scores_sha256", {}).get(lang) != sha:
                raise ValueError(f"{run}/{lang}: scores file is not the one bpb_by_year.json records")
            scores = pq.read_table(path).to_pandas()
            if cov is None:
                cov, cov_sha = covariates(cfg, ecfg, lang, set(scores["article_id"]))
            d = prepare(scores, cov, oc["cutoff"])
            res = analyse(d, oc, int(ecfg["bootstrap"]), int(ecfg["seed"]))
            res["info"].update(scores_sha256=sha, covariates_sha256=cov_sha, set_sha256=rep["sets_sha256"][lang])
            results[run][lang] = res
            ocr = res["variants"]["ocr"]
            print(f"{run} {lang}: b {ocr['coef']}, R2w {ocr['r2_within']}, jump {ocr['step']['jump']}, "
                  f"slope change {ocr['step']['slope_change']}, gap raw {res['variants']['raw']['gap']} "
                  f"-> {ocr['gap']}", flush=True)
        base = runs[0]
        for run in runs:                                  # paired differences need every run's draws first
            res = results[run][lang]
            if run != base:
                res[f"paired_minus_{base}"] = {v: paired(results[base][lang]["_draws"], res["_draws"], v)
                                               for v in oc["variants"]}
        for run in runs:
            results[run][lang].pop("_draws")
    created = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
    for run, res in results.items():
        (out_dir / f"{run}.json").write_text(json.dumps({"run": run, "created_at": created, "config": oc} | res,
                                                        indent=1), encoding="utf-8")
    (out_dir / "summary.md").write_text(summary(results), encoding="utf-8")
    print(f"-> {out_dir}/summary.md", flush=True)


if __name__ == "__main__":
    main()
