"""src.eval.ocr_covariate: the year fixed effects keep a between-year jump out of the OCR coefficient, the adjusted
curve removes only the OCR part, the piecewise fit recovers a step and a slope change, resampling stays within years."""
import math

import numpy as np
import pandas as pd

from src.eval.ocr_covariate import analyse, fit, paired, prepare, resample_counts, step

OC = {"variants": {"raw": [], "ocr": ["ocr_hit", "ocr_word_share", "ocr_missing"]},
      "cutoff": "1939-07-01", "window": ["1930-01-01", "1945-12-31"],
      "local": [["1939-01-01", "1939-06-30"], ["1939-09-01", "1939-12-31"]], "gap": [[1930, 1938], [1940, 1945]]}


def synthetic(n_per_year=300, seed=0, b_hit=-2.0, jump=0.2):
    """bpb jumps by `jump` at the cutoff (1939-07-01) and OCR is better after it, so a pooled regression would be
    biased; 1939 holds documents from both sides."""
    rng = np.random.default_rng(seed)
    rows = []
    for y in range(1930, 1946):
        months = rng.integers(1, 13, n_per_year)
        if y == 1939:
            months = np.where((months == 7) | (months == 8), 6, months)     # no embargo dates
        post = (y > 1939) | ((y == 1939) & (months >= 9))
        hit = np.clip(0.9 + 0.05 * post + rng.normal(0, 0.03, n_per_year), 0, 1)
        ws = np.clip(0.9 + rng.normal(0, 0.02, n_per_year), 0, 1)
        nbytes = rng.integers(200, 3000, n_per_year)
        bpb = 1.0 + jump * post + b_hit * (hit - 0.9) + rng.normal(0, 0.01, n_per_year)
        for i in range(n_per_year):
            rows.append({"article_id": f"{y}_{i}", "year": y, "n_tokens": int(nbytes[i] // 4), "n_bytes": int(nbytes[i]),
                         "nll": float(bpb[i] * math.log(2) * nbytes[i]), "date": f"{y}-{months[i]:02d}-15",
                         "ocr_hit": float(hit[i]), "ocr_word_share": float(ws[i])})
    d = pd.DataFrame(rows)
    return d[["article_id", "year", "n_tokens", "n_bytes", "nll"]], d[["article_id", "date", "ocr_hit", "ocr_word_share"]]


def test_year_effects_keep_the_jump_out_of_the_ocr_coefficient():
    scores, cov = synthetic()
    d = prepare(scores, cov, "1939-07-01")
    assert sorted(d.loc[d["year"] == 1939, "fe"].unique()) == [3878, 3879]
    groups, fe = np.unique(d["fe"], return_inverse=True)
    f = fit(d["bpb"].to_numpy(), d["w"].to_numpy(), d[["ocr_hit"]].to_numpy(), fe, len(groups))
    assert abs(f["b"][0] + 2.0) < 0.05
    post = (groups >= 1940 * 2) | (groups == 3879)
    raw_gap = f["raw"][post].mean() - f["raw"][~post].mean()
    adj_gap = f["adj"][post].mean() - f["adj"][~post].mean()
    assert abs(raw_gap - 0.1) < 0.01            # 0.2 jump minus 2.0 x 0.05 better OCR
    assert abs(adj_gap - 0.2) < 0.01            # the adjustment restores the jump, nothing more
    # pooled regression without year effects would absorb part of the jump into b
    pooled = np.polyfit(d["ocr_hit"], d["bpb"], 1, w=np.sqrt(d["w"]))[0]
    assert pooled > -1.5


def test_raw_year_means_are_the_reported_bpb():
    scores, cov = synthetic(n_per_year=50)
    d = prepare(scores, cov, "1939-07-01")
    years, g = np.unique(d["year"], return_inverse=True)
    f = fit(d["bpb"].to_numpy(), d["w"].to_numpy(), np.zeros((len(d), 0)), g, len(years))
    for i, y in enumerate(years):
        s = scores[scores["year"] == y]
        assert math.isclose(f["raw"][i], s["nll"].sum() / math.log(2) / s["n_bytes"].sum(), rel_tol=1e-12)
    assert np.array_equal(f["adj"], f["raw"])


def test_piecewise_fit_recovers_jump_and_slope_change():
    t = np.linspace(-9.5, 6.5, 2000)
    y = 1.0 + 0.01 * t + 0.15 * (t > 0) + 0.03 * t * (t > 0)
    s = step(y, np.ones_like(t), t, np.ones_like(t, dtype=bool))
    assert np.allclose(s, [0.01, 0.15, 0.03, 0.04])


def test_resampling_stays_within_years():
    g = np.repeat(np.arange(5), [3, 10, 1, 7, 4])
    c = resample_counts(g, np.random.default_rng(1))
    assert np.array_equal(np.bincount(g, c), [3, 10, 1, 7, 4])


def test_constant_covariate_gets_zero_and_missing_scores_are_flagged():
    scores, cov = synthetic(n_per_year=40)
    cov.loc[cov.index[::17], ["ocr_hit", "ocr_word_share"]] = np.nan
    d = prepare(scores, cov, "1939-07-01")
    assert d["ocr_missing"].sum() == len(cov.index[::17]) and not d[["ocr_hit", "ocr_word_share"]].isna().any().any()
    groups, fe = np.unique(d["fe"], return_inverse=True)
    X = np.column_stack([d["ocr_hit"], np.zeros(len(d))])
    f = fit(d["bpb"].to_numpy(), d["w"].to_numpy(), X, fe, len(groups))
    assert f["b"][1] == 0.0 and abs(f["b"][0] + 2.0) < 0.15


def test_analyse_end_to_end():
    scores, cov = synthetic(n_per_year=120)
    res = analyse(prepare(scores, cov, "1939-07-01"), OC, n_boot=30, seed=3)
    ocr, raw = res["variants"]["ocr"], res["variants"]["raw"]
    lo, hi = ocr["coef"]["ocr_hit"][1:]
    assert lo <= ocr["coef"]["ocr_hit"][0] <= hi and hi < -1.5
    assert abs(ocr["step"]["jump"][0] - 0.2) < 0.03 and abs(raw["step"]["jump"][0] - 0.1) < 0.03
    assert abs(ocr["gap"][0] - 0.2) < 0.02 and abs(ocr["local"][0] - 0.2) < 0.03
    assert len(res["years"]) == 16 and res["info"]["undated_documents"] == 0
    assert all(y["ci_lo"] <= y["adjusted"] <= y["ci_hi"] for y in ocr["years"])


def test_paired_difference_uses_the_shared_resamples():
    scores, cov = synthetic(n_per_year=80)
    a = analyse(prepare(scores, cov, "1939-07-01"), OC, n_boot=40, seed=5)
    s2 = scores.assign(nll=scores["nll"] + 0.05 * np.log(2) * scores["n_bytes"] * (scores["year"] >= 1940))
    b = analyse(prepare(s2, cov, "1939-07-01"), OC, n_boot=40, seed=5)
    same = paired(a["_draws"], a["_draws"], "ocr")
    assert all(v == [0.0, 0.0, 0.0] for v in same.values())
    gap = paired(a["_draws"], b["_draws"], "ocr")["gap"]
    assert abs(gap[0] - 0.05) < 1e-6 and gap[2] - gap[1] < 1e-6      # a constant shift: no spread across resamples
