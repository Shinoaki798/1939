"""src.eval.foresight / foresight_build: probability from two log-likelihoods, Brier and AUC, stratified resamples,
paired differences, and the context picker (hits, length, letter share, distinct passages)."""
from types import SimpleNamespace

import numpy as np
import pandas as pd

from src.eval.foresight import auc, brier, p_yes, paired_brier, resamples, summarize
from src.eval.foresight_build import pick


def test_probability_brier_auc():
    p = p_yes(np.array([-10.0, -20.0]), np.array([-12.0, -20.0]))
    assert np.allclose(p, [1 / (1 + np.exp(-2.0)), 0.5])
    y = np.array([1, 0, 1, 0])
    assert brier(np.array([1.0, 0.0, 1.0, 0.0]), y) == 0.0 and brier(np.full(4, 0.5), y) == 0.25
    assert auc(np.array([0.9, 0.1, 0.8, 0.2]), y) == 1.0
    assert auc(np.array([0.6, 0.6, 0.6, 0.6]), y) == 0.5
    assert auc(np.array([0.2, 0.9, 0.1, 0.8]), y) == 0.0


def test_resamples_keep_tier_sizes():
    tier = np.array(["near"] * 4 + ["mid"] * 3 + ["far"] * 5)
    idx = resamples(tier, 50, 0)
    assert idx["mid"].shape == (50, 3) and set(np.unique(idx["mid"])) <= {4, 5, 6}
    assert idx["all"].shape == (50, 12)
    assert all((tier[row] == "near").sum() == 4 for row in idx["all"])


def test_paired_brier_and_summary():
    y = np.array([1, 0, 1, 0, 1, 0])
    tier = np.array(["near", "near", "mid", "mid", "far", "far"])
    idx = resamples(tier, 200, 1)
    good, flat = np.array([0.9, 0.1, 0.8, 0.2, 0.7, 0.3]), np.full(6, 0.5)
    d = paired_brier(good, 0.5, y, idx["all"], np.ones(6, bool))
    assert d["diff"] < 0 and d["ci"][1] < 0
    assert paired_brier(flat, 0.5, y, idx["all"], np.ones(6, bool))["diff"] == 0.0
    with_nan = good.copy()
    with_nan[0] = np.nan
    s = summarize(with_nan, y, idx["all"], np.ones(6, bool))
    assert s["n"] == 5 and s["auc"] == 1.0 and s["p_true"] == round((0.8 + 0.7) / 2, 4)


class WordTok:
    """Whitespace tokeniser with a growing vocabulary (ids are word positions in the vocabulary)."""

    def __init__(self):
        self.vocab, self.words = {}, []

    def encode(self, s, add_special_tokens=False):
        ids = []
        for w in s.split():
            if w not in self.vocab:
                self.vocab[w] = len(self.words)
                self.words.append(w)
            ids.append(self.vocab[w])
        return SimpleNamespace(ids=ids)

    def decode(self, ids):
        return " ".join(self.words[i] for i in ids)


def test_pick_contexts():
    rq = {"min_matches": 2, "context_tokens": 8, "min_context_tokens": 3, "min_letter_share": 0.8, "contexts_per_cell": 2}
    docs = pd.DataFrame({
        "article_id": ["a", "b", "c", "d", "e"],
        "text": ["Danzig and Poland talk of Danzig again today in the paper",
                 "Poland only once here",                                     # one hit: not a candidate
                 "Danzig 12 ## ** 99 ## Danzig %% ## 77 ** ##",               # debris
                 "Danzig and Poland talk of Danzig again today in the paper",  # same passage as a
                 "Talks on Danzig. The Poles and Danzig wait for news"],
        "date": ["1939-06-01"] * 5, "u": [0.1, 0.2, 0.3, 0.4, 0.5]})
    got, n = pick(docs, r"\b(Danzig|Poland|Poles)\b", WordTok(), rq)
    assert n == 4 and [g["article_id"] for g in got] == ["a", "e"]
    assert all(g["n_tokens"] <= 8 for g in got)


def test_pick_is_case_sensitive():
    rq = {"min_matches": 2, "context_tokens": 8, "min_context_tokens": 3, "min_letter_share": 0.8, "contexts_per_cell": 2}
    docs = pd.DataFrame({"article_id": ["a", "b"], "date": ["1939-06-01"] * 2, "u": [0.1, 0.2],
                         "text": ["running north ten poles to a stake then poles east",
                                  "The Poles and the Germans argue while Poles wait"]})
    got, n = pick(docs, r"\b(Danzig|Poland|Poles)\b", WordTok(), rq)
    assert n == 1 and [g["article_id"] for g in got] == ["b"]
