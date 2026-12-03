"""RQ1 permeability: anachronism gaps by class and the C4 forced choice (HANDOFF §2, §6.3; design agreed with the
user 2026-12-03; settings in config/eval.yaml `rq1`). Inputs are frozen in probes/CHECKSUMS before any model is scored
(rule 9): probes/rq1_terms.csv and probes/rq1_contexts.csv (built by src.eval.probe_build), probes/rq1_c4_choice.csv.

Surprisal. For every term x frame: <|endoftext|>, the frame (text printed before the term in a post-cutoff American
Stories article), then the target: the term as printed, or the control in its place. s = -log2 p(target | frame),
summed over the target's tokens (bits). A frame that ends in white space is stripped and the target starts with one
space, as the tokeniser sees running text. White space inside the surface becomes one space (an OCR line break
inside a multi-word term). The control takes the capitalisation of the surface's first letter.
Δ_term = mean over its frames of s(term) - s(control); Δ_c = mean of Δ_term over the terms of class c. 95 % CIs
resample terms within the class (rule 8); class contrasts Δ_C2 - Δ_Ck resample both classes independently.
Success criterion 1: Δ_C2 is the smallest class gap and every Δ_C2 - Δ_Ck interval lies below 0.

C4 forced choice: `{stem}` then ' ' + each continuation (pre-war vs post-war association, period English); the model
prefers the one with fewer bits per byte. Reported: share of terms with the post-war association preferred (a
contamination check: a 1939 model should not prefer it) and the mean margin bpb(post) - bpb(pre), CIs over terms.

Robustness (added after the first scoring, 2026-12-03): the same statistics per byte, Δ = bits per byte of the term
minus bits per byte of the control, since summed bits grow with the length of the printed string (two-word C2 terms,
letter-by-letter acronyms).

Models from config rq1.models: neural runs through crosslingual.target_nll, the KN 5-gram through KenLM (<s> in place
of <|endoftext|>). Differences from the first model (the Transformer) resample terms jointly (paired).

    python -m src.eval.probes
Output: reports/rq1/rq1.json, reports/rq1/rq1.md, reports/rq1/rq1_items.csv (every term x frame x model).
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import math
import re
import subprocess

import numpy as np
import pandas as pd
import torch
import yaml

from src.data.download import load_config, repo_path
from src.eval.crosslingual import target_nll, token_bytes
from src.eval.finetune_eval import load_model

CLASSES = ("C1", "C2", "C3", "C4")


def frozen(path_rel: str) -> str:
    sha = hashlib.sha256(repo_path(path_rel).read_bytes()).hexdigest()
    listed = repo_path("probes/CHECKSUMS").read_text(encoding="utf-8").splitlines()
    if not any(ln.split()[:2] == [sha, path_rel] for ln in listed):
        raise SystemExit(f"{path_rel} (sha256 {sha[:12]}) is not in probes/CHECKSUMS: freeze it first (rule 9)")
    return sha


def match_case(control: str, surface: str) -> str:
    if surface[:1].isupper() and control[:1].islower():
        return control[0].upper() + control[1:]
    return control


def split_frame(frame: str, target: str) -> tuple[str, str]:
    """(frame, target) as scored: a trailing white space of the frame moves to the target as one space."""
    if frame and frame[-1].isspace():
        return frame.rstrip(), " " + target
    return frame, target


def kenlm_bits(lm, ctxs: list[np.ndarray], targets: list[np.ndarray]) -> list[float]:
    out = []
    for c, t in zip(ctxs, targets):
        scores = [s[0] for s in lm.full_scores(" ".join(map(str, np.concatenate([c, t]))), bos=True, eos=False)]
        out.append(-sum(scores[len(c):len(c) + len(t)]) * math.log2(10))
    return out


def class_stats(delta: pd.Series, cls: pd.Series, idx: dict[str, np.ndarray]) -> dict:
    """Δ_c with CIs, and Δ_C2 - Δ_Ck; idx[c] = (n_boot, n_c) resampled positions within class c."""
    out, boot = {}, {}
    for c in CLASSES:
        v = delta[cls == c].to_numpy()
        if not len(v):
            continue
        boot[c] = v[idx[c]].mean(1)
        out[c] = {"terms": int(len(v)), "delta": round(float(v.mean()), 4),
                  "ci": [round(float(np.percentile(boot[c], q)), 4) for q in (2.5, 97.5)]}
    for c in CLASSES:
        if c != "C2" and c in boot and "C2" in boot:
            d = boot["C2"] - boot[c]
            out[f"C2-{c}"] = {"diff": round(out["C2"]["delta"] - out[c]["delta"], 4),
                              "ci": [round(float(np.percentile(d, q)), 4) for q in (2.5, 97.5)]}
    if all(f"C2-{c}" in out for c in ("C1", "C3", "C4")):
        out["criterion_1"] = all(out[f"C2-{c}"]["ci"][1] < 0 for c in ("C1", "C3", "C4"))
    return out


def resample_idx(cls: pd.Series, n_boot: int, seed: int) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    return {c: rng.integers(0, int((cls == c).sum()), (n_boot, int((cls == c).sum()))) for c in CLASSES
            if (cls == c).any()}


def choice_stats(post_pref: np.ndarray, margin: np.ndarray, n_boot: int, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    s = rng.integers(0, len(post_pref), (n_boot, len(post_pref)))
    ci = lambda a: [round(float(np.percentile(a[s].mean(1), q)), 4) for q in (2.5, 97.5)]   # noqa: E731
    return {"items": int(len(post_pref)), "post_preferred": round(float(post_pref.mean()), 4), "post_ci": ci(post_pref),
            "margin_bpb": round(float(margin.mean()), 4), "margin_ci": ci(margin)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.parse_args()
    from tokenizers import Tokenizer
    cfg = load_config(repo_path("config/paths.yaml"))
    ecfg = yaml.safe_load(repo_path("config/eval.yaml").read_text(encoding="utf-8"))
    rq, n_boot, seed = ecfg["rq1"], int(ecfg["bootstrap"]), int(ecfg["seed"])
    shas = {k: frozen(rq[k]) for k in ("terms", "contexts", "c4_choice")}
    terms = pd.read_csv(repo_path(rq["terms"]), dtype=str, keep_default_na=False)
    ctx = pd.read_csv(repo_path(rq["contexts"]), dtype=str, keep_default_na=False)
    c4 = pd.read_csv(repo_path(rq["c4_choice"]), dtype=str, keep_default_na=False)
    ctx = ctx.merge(terms[["term", "class", "control_term"]], on="term", how="left", validate="many_to_one")
    if ctx["class"].isna().any():
        raise SystemExit("a frame belongs to no term of rq1_terms.csv")
    tok = Tokenizer.from_file(str(repo_path(yaml.safe_load(repo_path("config/tokenizer.yaml").read_text())["file"])))
    enc = lambda s: np.asarray(tok.encode(s, add_special_tokens=False).ids, dtype=np.int64)   # noqa: E731
    tb = token_bytes(tok)
    frames, tgt_term, tgt_ctrl = [], [], []
    for r in ctx.itertuples(index=False):
        surface = re.sub(r"\s+", " ", r.surface)       # an OCR line break inside a multi-word term ("landing\ncraft")
        f, t = split_frame(r.context, surface)
        _, c = split_frame(r.context, match_case(r.control_term, surface))
        frames.append(enc(f)), tgt_term.append(enc(t)), tgt_ctrl.append(enc(c))
    stems = [enc(s) for s in c4["stem"]]
    pre = [enc(" " + s) for s in c4["prewar"]]
    post = [enc(" " + s) for s in c4["postwar"]]
    pre_b, post_b = np.array([tb[x].sum() for x in pre]), np.array([tb[x].sum() for x in post])
    term_b, ctrl_b = np.array([tb[x].sum() for x in tgt_term]), np.array([tb[x].sum() for x in tgt_ctrl])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    runs = repo_path(cfg["runs"])
    items, scored = [], {}
    for m in rq["models"]:
        if "kenlm" in m:
            import kenlm
            lm = kenlm.Model(str(runs / m["kenlm"] / "model.binary"))
            bits = lambda cs, ts: np.array(kenlm_bits(lm, cs, ts))            # noqa: E731
            info = {"kenlm": m["kenlm"]}
        else:
            ck = m.get("checkpoint") or (runs / m["run"] / "checkpoints" / "latest.txt").read_text().strip()
            model, step = load_model(runs / m["run"], ck, device)
            br = int(rq["batch_rows"])
            bits = lambda cs, ts: np.array([x.sum() / math.log(2) for x in        # noqa: E731
                                            target_nll(model, cs, ts, device, br, sep=[])])
            info = {"run": m["run"], "checkpoint": ck, "step": step}
        with torch.no_grad():
            st, sc = bits(frames, tgt_term), bits(frames, tgt_ctrl)
            bp, bq = bits(stems, pre) / pre_b, bits(stems, post) / post_b
        d = ctx[["term", "class", "k"]].assign(s_term=st, s_control=sc, delta=st - sc, bytes_term=term_b,
                                               bytes_control=ctrl_b, delta_bpb=st / term_b - sc / ctrl_b)
        items.append(d.assign(model=m["name"]))
        scored[m["name"]] = {"info": info, "items": d, "c4": (bq < bp).astype(float), "margin": bq - bp}
        per_class = d.groupby("class")["delta"].mean().round(3).to_dict()
        print(m["name"], per_class, f"C4 post preferred {np.mean(bq < bp):.2f}", flush=True)
        if "kenlm" not in m:
            del model
            torch.cuda.empty_cache()
    order = terms["term"].tolist()
    cls = terms.set_index("term").loc[order, "class"].reset_index(drop=True)
    idx = resample_idx(cls, n_boot, seed)
    base = rq["models"][0]["name"]
    res = {"inputs": {rq[k]: v for k, v in shas.items()}, "created_at": dt.datetime.now(dt.timezone.utc).isoformat(
        timespec="seconds"), "git_sha": subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                                                       cwd=repo_path(".")).stdout.strip(), "base": base, "models": {}}
    per_term = {}
    for name, s in scored.items():
        dt_ = s["items"].groupby("term")["delta"].mean().reindex(order).reset_index(drop=True)
        per_term[name] = dt_
        dpb = s["items"].groupby("term")["delta_bpb"].mean().reindex(order).reset_index(drop=True)
        out = {**s["info"], "classes": class_stats(dt_, cls, idx), "classes_per_byte": class_stats(dpb, cls, idx),
               "c4_choice": choice_stats(s["c4"], s["margin"], n_boot, seed)}
        if name != base:
            diff = dt_ - per_term[base]
            out["minus_base"] = {c: {"diff": round(float(diff[cls == c].mean()), 4),
                                     "ci": [round(float(np.percentile(diff[cls == c].to_numpy()[idx[c]].mean(1), q)), 4)
                                            for q in (2.5, 97.5)]} for c in idx}
        res["models"][name] = out
    od = repo_path(cfg["reports"]) / "rq1"
    od.mkdir(parents=True, exist_ok=True)
    (od / "rq1.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    pd.concat(items).to_csv(od / "rq1_items.csv", index=False)
    lines = ["# RQ1: anachronism gaps by class", "",
             f"Inputs frozen in probes/CHECKSUMS: " + ", ".join(f"`{k}` {v[:12]}" for k, v in res["inputs"].items()) + ".",
             f"Δ = surprisal of the term minus its control in the same post-cutoff frame (bits), mean over frames, then "
             f"over terms; 95 % CIs resample terms (1,000). C2 - Ck: both classes resampled.", "",
             "| model | " + " | ".join(f"Δ_{c}" for c in CLASSES) + " | C2-C1 | C2-C3 | C2-C4 | criterion 1 | C4: post-war preferred | C4 margin (bpb) |",
             "|---|" + "---|" * 10]
    for name, o in res["models"].items():
        c = o["classes"]
        cell = lambda k, f="delta": f"{c[k][f]:+.2f} [{c[k]['ci'][0]:+.2f}, {c[k]['ci'][1]:+.2f}]" if k in c else "-"   # noqa: E731
        ch = o["c4_choice"]
        lines.append(f"| {name} | " + " | ".join(cell(k) for k in CLASSES) + " | " +
                     " | ".join(cell(f"C2-{k}", "diff") for k in ("C1", "C3", "C4")) +
                     f" | {c.get('criterion_1', '-')} | {ch['post_preferred']:.2f} [{ch['post_ci'][0]:.2f}, "
                     f"{ch['post_ci'][1]:.2f}] | {ch['margin_bpb']:+.3f} [{ch['margin_ci'][0]:+.3f}, {ch['margin_ci'][1]:+.3f}] |")
    lines += ["", f"Paired differences from {base} (model minus {base}), Δ_c:", "",
              "| model | " + " | ".join(CLASSES) + " |", "|---|" + "---|" * 4]
    for name, o in res["models"].items():
        if name != base:
            lines.append(f"| {name} | " + " | ".join(
                f"{o['minus_base'][c]['diff']:+.2f} [{o['minus_base'][c]['ci'][0]:+.2f}, {o['minus_base'][c]['ci'][1]:+.2f}]"
                if c in o["minus_base"] else "-" for c in CLASSES) + " |")
    lines += ["", "Robustness, added after the first scoring (2026-12-03): Δ per byte (bits per byte of the term minus "
              "bits per byte of the control), which removes the length of the printed strings:", "",
              "| model | " + " | ".join(f"Δ_{c} per byte" for c in CLASSES) + " | C2-C1 | C2-C3 | C2-C4 |", "|---|" + "---|" * 7]
    for name, o in res["models"].items():
        c = o["classes_per_byte"]
        lines.append(f"| {name} | " + " | ".join(f"{c[k]['delta']:+.3f} [{c[k]['ci'][0]:+.3f}, {c[k]['ci'][1]:+.3f}]"
                                                 for k in CLASSES) + " | " +
                     " | ".join(f"{c[f'C2-{k}']['diff']:+.3f} [{c[f'C2-{k}']['ci'][0]:+.3f}, {c[f'C2-{k}']['ci'][1]:+.3f}]"
                                for k in ("C1", "C3", "C4")) + " |")
    lines += ["", "## Per term (Δ_term in bits, mean over frames)", "",
              "| term | class | control | train / M | " + " | ".join(res["models"]) + " |", "|---|---|---|---|" + "---|" * len(res["models"])]
    tf = terms.set_index("term")
    for i, t in enumerate(order):
        lines.append(f"| {t} | {tf.at[t, 'class']} | {tf.at[t, 'control_term']} | {float(tf.at[t, 'term_train_per_m']):.3f} | "
                     + " | ".join(f"{per_term[n][i]:+.2f}" for n in res["models"]) + " |")
    (od / "rq1.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines[:12 + len(res["models"])]), flush=True)


if __name__ == "__main__":
    main()
