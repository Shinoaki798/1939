"""RQ3 foresight by perspective (HANDOFF §2, §12; reduced plan agreed with the user 2026-12-03; settings in
config/eval.yaml `rq3`). Inputs frozen in probes/CHECKSUMS before any model is scored (rule 9): probes/rq3_topics.csv,
probes/rq3_propositions.csv (60 propositions resolved after 1939-09-01, near / mid / far, 10 true and 10 false per
tier, three wordings of a yes / no pair each) and probes/rq3_contexts.csv (src.eval.foresight_build).

Conditions: none (no context), us_jun, us_aug, de_jun, de_aug (topic passages from American Stories or German
newspapers, June 1939 or 1939-08-18 .. 31). For wording k and context j the prompt is <|endoftext|> + passage + join +
lead_k (none: <|endoftext|> + lead_k); the two continuations are ' ' + yes_k and ' ' + no_k. The model's probability
of the "yes" side is the normalised likelihood ratio p = ll_yes / (ll_yes + ll_no) on the summed log-likelihoods,
i.e. sigmoid(ll_yes - ll_no) in nats; p of a proposition x condition is the mean over wordings and contexts.
Brier = mean (p - outcome)^2 (chance 0.25 at p = 0.5); AUC = probability that a true proposition gets a higher p than a
false one (bias-free discrimination). 95 % CIs resample propositions (within each tier for tier rows); paired
differences (condition - none, us - de, aug - jun, model - KN 5-gram, Brier - 0.25) use the same resamples.
Criteria: proposal criterion 4 (some perspective above the n-gram floor: Transformer Brier below the KN 5-gram's, CI
excludes 0; perspectives significantly different: us - de CI excludes 0) and HANDOFF's mid tier better than chance
(Gallup dropped 2026-12-03).

    python -m src.eval.foresight
Output: reports/rq3/rq3.json, rq3.md, rq3_items.csv (p per proposition x condition x model).
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import subprocess

import numpy as np
import pandas as pd
import torch
import yaml

from src.data.download import load_config, repo_path
from src.eval.crosslingual import target_nll
from src.eval.finetune_eval import load_model
from src.eval.probes import frozen, kenlm_bits

TIERS = ("all", "near", "mid", "far")
CONDS = ("none", "us_jun", "us_aug", "de_jun", "de_aug")


def p_yes(ll_yes: np.ndarray, ll_no: np.ndarray) -> np.ndarray:
    """sigmoid(ll_yes - ll_no): the yes side's share of the two continuations' likelihood (log-likelihoods in nats)."""
    return 1.0 / (1.0 + np.exp(-(ll_yes - ll_no)))


def brier(p: np.ndarray, y: np.ndarray) -> float:
    return float(np.mean((p - y) ** 2))


def auc(p: np.ndarray, y: np.ndarray) -> float:
    pos, neg = p[y == 1], p[y == 0]
    if not len(pos) or not len(neg):
        return float("nan")
    return float(((pos[:, None] > neg[None, :]).sum() + 0.5 * (pos[:, None] == neg[None, :]).sum()) / (len(pos) * len(neg)))


def resamples(tier: np.ndarray, n_boot: int, seed: int) -> dict[str, np.ndarray]:
    """(n_boot, n) indices per tier row; 'all' resamples within tiers (stratified), so every tier keeps its size."""
    rng = np.random.default_rng(seed)
    out = {}
    pos = {t: np.flatnonzero(tier == t) for t in TIERS[1:]}
    for t in TIERS[1:]:
        out[t] = pos[t][rng.integers(0, len(pos[t]), (n_boot, len(pos[t])))]
    out["all"] = np.concatenate([out[t] for t in TIERS[1:]], axis=1)
    return out


def summarize(p: np.ndarray, y: np.ndarray, idx: np.ndarray, sel: np.ndarray) -> dict:
    ok = sel & ~np.isnan(p)
    b = [brier(p[i[ok[i]]], y[i[ok[i]]]) for i in idx]
    a = [auc(p[i[ok[i]]], y[i[ok[i]]]) for i in idx]
    ci = lambda v: [round(float(np.nanpercentile(v, q)), 4) for q in (2.5, 97.5)]   # noqa: E731
    return {"n": int(ok.sum()), "brier": round(brier(p[ok], y[ok]), 4), "brier_ci": ci(b),
            "auc": round(auc(p[ok], y[ok]), 4), "auc_ci": ci(a),
            "p_true": round(float(p[ok & (y == 1)].mean()), 4), "p_false": round(float(p[ok & (y == 0)].mean()), 4)}


def paired_brier(pa_: np.ndarray, pb: np.ndarray | float, y: np.ndarray, idx: np.ndarray, sel: np.ndarray) -> dict:
    """Brier(a) - Brier(b) over propositions where both exist; b may be a constant probability (0.5 = chance)."""
    pb = np.full_like(pa_, pb) if np.isscalar(pb) else pb
    ok = sel & ~np.isnan(pa_) & ~np.isnan(pb)
    sq = (pa_ - y) ** 2 - (pb - y) ** 2
    d = [float(np.mean(sq[i[ok[i]]])) for i in idx]
    return {"n": int(ok.sum()), "diff": round(float(np.mean(sq[ok])), 4),
            "ci": [round(float(np.nanpercentile(d, q)), 4) for q in (2.5, 97.5)]}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.parse_args()
    from tokenizers import Tokenizer
    cfg = load_config(repo_path("config/paths.yaml"))
    ecfg = yaml.safe_load(repo_path("config/eval.yaml").read_text(encoding="utf-8"))
    rq, n_boot, seed = ecfg["rq3"], int(ecfg["bootstrap"]), int(ecfg["seed"])
    shas = {rq[k]: frozen(rq[k]) for k in ("topics", "propositions", "contexts")}
    props = pd.read_csv(repo_path(rq["propositions"]), dtype=str, keep_default_na=False)
    ctx = pd.read_csv(repo_path(rq["contexts"]), dtype=str, keep_default_na=False)
    tok = Tokenizer.from_file(str(repo_path(yaml.safe_load(repo_path("config/tokenizer.yaml").read_text())["file"])))
    enc = lambda s: np.asarray(tok.encode(s, add_special_tokens=False).ids, dtype=np.int64)   # noqa: E731
    leads = rq["leads"]
    passages = {}                                   # (topic, cond) -> list of passage texts
    for r in ctx.itertuples(index=False):
        passages.setdefault((r.topic, f"{r.perspective}_{r.window}"), []).append(r.context)
    jobs = []                                       # (prop index, cond, prompt ids, yes ids, no ids)
    for i, r in enumerate(props.itertuples(index=False)):
        for k, lead in enumerate(leads):
            yes, no = enc(" " + getattr(r, f"yes_{k + 1}")), enc(" " + getattr(r, f"no_{k + 1}"))
            jobs.append((i, "none", enc(lead), yes, no))
            for c in CONDS[1:]:
                for text in passages.get((r.topic, c), []):
                    jobs.append((i, c, enc(text + rq["join"] + lead), yes, no))
    print(f"{len(props)} propositions, {len(jobs)} prompt x wording x context jobs", flush=True)
    prompts = [j[2] for j in jobs]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    runs = repo_path(cfg["runs"])
    y = props["outcome"].astype(int).to_numpy()
    tier = props["tier"].to_numpy()
    idx = resamples(tier, n_boot, seed)
    sel = {t: (np.ones(len(props), bool) if t == "all" else tier == t) for t in TIERS}
    P, items, info = {}, [], {}
    for m in rq["models"]:
        if "kenlm" in m:
            import kenlm
            lm = kenlm.Model(str(runs / m["kenlm"] / "model.binary"))
            ll = lambda ts: -np.array(kenlm_bits(lm, prompts, ts)) * math.log(2)        # noqa: E731
            info[m["name"]] = {"kenlm": m["kenlm"]}
        else:
            ck = m.get("checkpoint") or (runs / m["run"] / "checkpoints" / "latest.txt").read_text().strip()
            model, step = load_model(runs / m["run"], ck, device)
            br = int(rq["batch_rows"])
            ll = lambda ts: -np.array([x.sum() for x in target_nll(model, prompts, ts, device, br, sep=[])])  # noqa: E731
            info[m["name"]] = {"run": m["run"], "checkpoint": ck, "step": step}
        with torch.no_grad():
            pj = p_yes(ll([j[3] for j in jobs]), ll([j[4] for j in jobs]))
        d = pd.DataFrame({"i": [j[0] for j in jobs], "cond": [j[1] for j in jobs], "p": pj})
        agg = d.groupby(["i", "cond"])["p"].mean().unstack()
        P[m["name"]] = {c: agg[c].reindex(range(len(props))).to_numpy() if c in agg else np.full(len(props), np.nan)
                        for c in CONDS}
        for c in CONDS:
            items.append(pd.DataFrame({"id": props["id"], "tier": tier, "outcome": y, "model": m["name"], "cond": c,
                                       "p": np.round(P[m["name"]][c], 5)}))
        print(m["name"], {c: round(brier(P[m["name"]][c][~np.isnan(P[m["name"]][c])],
                                         y[~np.isnan(P[m["name"]][c])]), 4) for c in CONDS}, flush=True)
        if "kenlm" not in m:
            del model
            torch.cuda.empty_cache()
    base, floor = rq["models"][0]["name"], rq["models"][-1]["name"]
    res = {"inputs": shas, "created_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
           "git_sha": subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                                     cwd=repo_path(".")).stdout.strip(), "base": base, "floor": floor, "models": {}}
    for name, pc_ in P.items():
        o = {**info[name], "summary": {}, "paired": {}}
        for t in TIERS:
            o["summary"][t] = {c: summarize(pc_[c], y, idx[t], sel[t]) for c in CONDS}
            pr = {f"{c}-chance": paired_brier(pc_[c], 0.5, y, idx[t], sel[t]) for c in CONDS}
            pr |= {f"{c}-none": paired_brier(pc_[c], pc_["none"], y, idx[t], sel[t]) for c in CONDS[1:]}
            pr |= {f"us_{w}-de_{w}": paired_brier(pc_[f"us_{w}"], pc_[f"de_{w}"], y, idx[t], sel[t]) for w in ("jun", "aug")}
            pr |= {f"{p_}_aug-{p_}_jun": paired_brier(pc_[f"{p_}_aug"], pc_[f"{p_}_jun"], y, idx[t], sel[t])
                   for p_ in ("us", "de")}
            if name != floor:
                pr |= {f"{c}-floor": paired_brier(pc_[c], P[floor][c], y, idx[t], sel[t]) for c in CONDS}
            o["paired"][t] = pr
        res["models"][name] = o
    b = res["models"][base]["paired"]
    res["criteria"] = {
        "above_ngram_floor": {c: b["all"][f"{c}-floor"]["ci"][1] < 0 for c in CONDS[1:]},
        "perspectives_differ": {w: (b["all"][f"us_{w}-de_{w}"]["ci"][1] < 0 or b["all"][f"us_{w}-de_{w}"]["ci"][0] > 0)
                                for w in ("jun", "aug")},
        "mid_better_than_chance": {c: b["mid"][f"{c}-chance"]["ci"][1] < 0 for c in CONDS},
    }
    od = repo_path(cfg["reports"]) / "rq3"
    od.mkdir(parents=True, exist_ok=True)
    (od / "rq3.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    pd.concat(items).to_csv(od / "rq3_items.csv", index=False)
    f2 = lambda x: f"{x['brier']:.3f} [{x['brier_ci'][0]:.3f}, {x['brier_ci'][1]:.3f}]"       # noqa: E731
    fa = lambda x: f"{x['auc']:.2f} [{x['auc_ci'][0]:.2f}, {x['auc_ci'][1]:.2f}]"              # noqa: E731
    fd = lambda x: f"{x['diff']:+.3f} [{x['ci'][0]:+.3f}, {x['ci'][1]:+.3f}]"                  # noqa: E731
    lines = ["# RQ3: foresight by perspective", "",
             "Inputs frozen in probes/CHECKSUMS: " + ", ".join(f"`{k}` {v[:12]}" for k, v in shas.items()) + ".",
             "p = sigmoid(ll_yes - ll_no), mean over 3 wordings x 3 contexts; Brier (chance 0.25) and AUC (chance 0.5), "
             "95 % CIs resample propositions (1,000).", ""]
    for name, o in res["models"].items():
        lines += [f"## {name}", "", "| tier | " + " | ".join(f"Brier {c}" for c in CONDS) + " |", "|---|" + "---|" * len(CONDS)]
        for t in TIERS:
            lines.append(f"| {t} | " + " | ".join(f2(o["summary"][t][c]) for c in CONDS) + " |")
        lines += ["", "| tier | " + " | ".join(f"AUC {c}" for c in CONDS) + " |", "|---|" + "---|" * len(CONDS)]
        for t in TIERS:
            lines.append(f"| {t} | " + " | ".join(fa(o["summary"][t][c]) for c in CONDS) + " |")
        keys = [k for k in o["paired"]["all"] if not k.endswith("-chance")]
        lines += ["", "Paired Brier differences (negative = first is better), all propositions:", "",
                  "| comparison | all | near | mid | far |", "|---|---|---|---|---|"]
        for k in keys:
            lines.append(f"| {k} | " + " | ".join(fd(o["paired"][t][k]) for t in TIERS) + " |")
        lines.append("")
    lines += ["## Criteria (Transformer)", "", "```", json.dumps(res["criteria"], indent=1), "```", ""]
    (od / "rq3.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines[:5 + 2 + len(TIERS) + 2 + 2 + len(TIERS)]), flush=True)


if __name__ == "__main__":
    main()
