"""src.eval.probes: frame / target split, control capitalisation, class gaps and the C2 contrasts, the forced-choice
summary, and the KenLM target slice."""
import math

import numpy as np
import pandas as pd

from src.eval.probes import choice_stats, class_stats, kenlm_bits, match_case, resample_idx, split_frame


def test_split_frame_moves_the_space_to_the_target():
    assert split_frame("the new ", "radar") == ("the new", " radar")
    assert split_frame('he said "', "Radar") == ('he said "', "Radar")


def test_control_takes_the_surface_capitalisation():
    assert match_case("searchlight", "Radar") == "Searchlight"
    assert match_case("searchlight", "radar") == "searchlight"
    assert match_case("Scapa Flow", "Pearl Harbor") == "Scapa Flow"


def test_class_gaps_and_criterion():
    cls = pd.Series(["C1"] * 5 + ["C2"] * 5 + ["C3"] * 5 + ["C4"] * 5)
    delta = pd.Series([8, 9, 10, 11, 12] + [1, 2, 1, 2, 1] + [5, 6, 5, 6, 5] + [7, 8, 7, 8, 7], dtype=float)
    out = class_stats(delta, cls, resample_idx(cls, 500, 0))
    assert out["C1"]["delta"] == 10.0 and out["C2"]["delta"] == 1.4
    assert out["C1"]["ci"][0] <= 10.0 <= out["C1"]["ci"][1]
    assert out["C2-C3"]["diff"] == round(1.4 - 5.4, 4) and out["C2-C3"]["ci"][1] < 0
    assert out["criterion_1"] is True
    delta2 = delta.copy()
    delta2[cls == "C3"] = [0, 1, 2, 1, 0]                  # C3 below C2: criterion fails
    assert class_stats(delta2, cls, resample_idx(cls, 500, 0))["criterion_1"] is False


def test_choice_stats():
    out = choice_stats(np.array([0, 0, 1, 0.0]), np.array([0.1, 0.2, -0.1, 0.3]), 200, 0)
    assert out["post_preferred"] == 0.25 and out["items"] == 4
    assert out["post_ci"][0] <= 0.25 <= out["post_ci"][1] and abs(out["margin_bpb"] - 0.125) < 1e-9


class FakeLM:
    """log10 p = -1 for every token, -2 for token 7."""

    def full_scores(self, text, bos, eos):
        for w in text.split():
            yield (-2.0 if w == "7" else -1.0, 1, False)


def test_kenlm_bits_slices_the_target():
    bits = kenlm_bits(FakeLM(), [np.array([1, 2, 3])], [np.array([7, 5])])
    assert math.isclose(bits[0], 3 * math.log2(10))
