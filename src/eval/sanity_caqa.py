"""Success criterion 5: do the models score sensibly on pre-1920 ChroniclingAmericaQA? (HANDOFF §2; design agreed
with the user 2026-12-03; settings in config/eval.yaml `caqa_sanity`).

Items: the caqa_test set of the frozen fine-tuning pairs (data/finetune/<sha12>.parquet, in probes/CHECKSUMS since
2026-10-29; 1800-1920 newspaper passage + machine-written question -> answer span), encoded exactly as
src.eval.finetune_eval does (passage cut to finetune.yaml data.caqa.context_tokens, the American Stories column layout
`passage\\n\\n Q. question\\n\\n A.`, answer ' ' + span). Two conditions: with the passage, and the question only
(`Q. question\\n\\n A.`). Score: bits per byte of the answer (total bits / total answer bytes), 95 % CIs from
resampling items; passage gain = question-only minus passage (positive: the model reads the passage). Subsets: pre-1920
(passage dated <= `before`) and all items. Models: the untuned Transformer, the three recurrent baselines and the KN
5-gram (KenLM, <s> for <|endoftext|>); paired differences from the Transformer. "Sensible" = every model gains from
the passage (CI above 0) and the models keep the ranking of their per-year bpb. Exact match is not used: an untuned
model does not answer in a span (1.3 % for the Transformer, reports/finetune/).

    python -m src.eval.sanity_caqa
Output: reports/caqa_sanity/caqa.json, caqa.md.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import subprocess

import numpy as np
import torch
import yaml

from src.data.download import load_config, repo_path
from src.data.qa_pairs import encode
from src.eval.crosslingual import target_nll, token_bytes
from src.eval.finetune_eval import frozen, load_model, load_pairs, paired
from src.eval.probes import kenlm_bits


def build_items(df, tok, context_tokens: int) -> dict:
    """caqa_test items that keep their answer after the passage cut: prompts with / without passage, answers, dates."""
    d = df[df["set"] == "caqa_test"].reset_index(drop=True)
    out = {"passage": [], "question": [], "answer": [], "date": [], "id": []}
    for r in d.itertuples():
        e = encode(tok, r.question, r.answer, r.context if isinstance(r.context, str) else None, context_tokens)
        if e is None:
            continue
        q, a = encode(tok, r.question, r.answer, None, None)
        assert a == e[1]
        out["passage"].append(np.asarray(e[0])), out["question"].append(np.asarray(q))
        out["answer"].append(np.asarray(a)), out["date"].append(r.date or ""), out["id"].append(r.id)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.parse_args()
    from tokenizers import Tokenizer
    cfg = load_config(repo_path("config/paths.yaml"))
    ecfg = yaml.safe_load(repo_path("config/eval.yaml").read_text(encoding="utf-8"))
    fcfg = yaml.safe_load(repo_path("config/finetune.yaml").read_text(encoding="utf-8"))
    c, nb, seed = ecfg["caqa_sanity"], int(ecfg["bootstrap"]), int(ecfg["seed"])
    df, sha = load_pairs(cfg)
    if not frozen(sha):
        raise SystemExit(f"pairs file sha256 {sha[:12]} is not in probes/CHECKSUMS (rule 9)")
    tok = Tokenizer.from_file(str(repo_path(yaml.safe_load(repo_path("config/tokenizer.yaml").read_text())["file"])))
    it = build_items(df, tok, int(fcfg["data"]["caqa"]["context_tokens"]))
    nbytes = np.array([token_bytes(tok)[a].sum() for a in it["answer"]])
    dates = np.array(it["date"])
    subsets = {"pre1920": (dates != "") & (dates <= c["before"]), "all": np.ones(len(dates), bool)}
    print(f"{len(dates)} items; pre-1920 {int(subsets['pre1920'].sum())}", flush=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    runs = repo_path(cfg["runs"])
    bits, info = {}, {}
    for m in c["models"]:
        if "kenlm" in m:
            import kenlm
            lm = kenlm.Model(str(runs / m["kenlm"] / "model.binary"))
            score = lambda ps: np.array(kenlm_bits(lm, ps, it["answer"]))                     # noqa: E731
            info[m["name"]] = {"kenlm": m["kenlm"]}
        else:
            ck = m.get("checkpoint") or (runs / m["run"] / "checkpoints" / "latest.txt").read_text().strip()
            model, step = load_model(runs / m["run"], ck, device)
            br = int(c["batch_rows"])
            score = lambda ps: np.array([x.sum() / math.log(2) for x in                        # noqa: E731
                                         target_nll(model, ps, it["answer"], device, br, sep=[])])
            info[m["name"]] = {"run": m["run"], "checkpoint": ck, "step": step}
        with torch.no_grad():
            bits[m["name"]] = {"passage": score(it["passage"]), "question": score(it["question"])}
        b = bits[m["name"]]
        print(m["name"], f"passage {b['passage'].sum() / nbytes.sum():.4f} question {b['question'].sum() / nbytes.sum():.4f}",
              flush=True)
        if "kenlm" not in m:
            del model
            torch.cuda.empty_cache()
    base = c["models"][0]["name"]
    res = {"pairs_sha256": sha, "items": int(len(dates)), "created_at": dt.datetime.now(dt.timezone.utc).isoformat(
        timespec="seconds"), "git_sha": subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                                                       cwd=repo_path(".")).stdout.strip(), "base": base, "models": {}}
    for name, b in bits.items():
        o = {**info[name]}
        for s, sel in subsets.items():
            g = paired(b["question"][sel], b["passage"][sel], nbytes[sel], nb, seed)   # diff = question - passage
            o[s] = {"question_only": g["before"], "question_only_ci": g["before_ci"], "passage": g["after"],
                    "passage_ci": g["after_ci"], "passage_gain": g["diff"], "passage_gain_ci": g["diff_ci"],
                    "items": g["items"]}
            if name != base:
                d = paired(bits[base]["passage"][sel], b["passage"][sel], nbytes[sel], nb, seed)
                o[s]["passage_minus_base"] = -d["diff"]
                o[s]["passage_minus_base_ci"] = sorted(-x for x in d["diff_ci"])
        res["models"][name] = o
    res["sensible"] = {s: all(res["models"][n][s]["passage_gain_ci"][0] > 0 for n in res["models"]) for s in subsets}
    od = repo_path(cfg["reports"]) / "caqa_sanity"
    od.mkdir(parents=True, exist_ok=True)
    (od / "caqa.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    f = lambda v, ci: f"{v:.4f} [{ci[0]:.4f}, {ci[1]:.4f}]"                                # noqa: E731
    lines = ["# Success criterion 5: ChroniclingAmericaQA sanity check", "",
             f"Frozen caqa_test items of the fine-tuning pairs (sha256 {sha[:12]}): {len(dates)} items, pre-1920 "
             f"{int(subsets['pre1920'].sum())}. Answer bits per byte (lower is better), 95 % CIs over items; passage gain = "
             "question only minus with passage.", ""]
    for s in subsets:
        lines += [f"## {s}", "", "| model | with passage | question only | passage gain | passage, minus Transformer |",
                  "|---|---|---|---|---|"]
        for name, o in res["models"].items():
            x = o[s]
            mb = f"{x['passage_minus_base']:+.4f} [{x['passage_minus_base_ci'][0]:+.4f}, {x['passage_minus_base_ci'][1]:+.4f}]" \
                if "passage_minus_base" in x else "-"
            lines.append(f"| {name} | {f(x['passage'], x['passage_ci'])} | {f(x['question_only'], x['question_only_ci'])} | "
                         f"{x['passage_gain']:+.4f} [{x['passage_gain_ci'][0]:+.4f}, {x['passage_gain_ci'][1]:+.4f}] | {mb} |")
        lines += ["", f"Every model gains from the passage (CI above 0): {res['sensible'][s]}", ""]
    (od / "caqa.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
