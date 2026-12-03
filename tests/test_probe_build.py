"""src.eval.probe_build: whole-word matching with interchangeable spaces / hyphens, frames cut at a word start,
log-closest control, frame checks, and one file scanned end to end."""
import re

import pyarrow as pa
import pyarrow.parquet as pq

from src.eval.probe_build import Matcher, choose_control, frame, key, pick_frames, scan, word_regex

RQ = {"freq_window": ["1930-01-01", "1939-06-30"], "post_window": ["1939-09-01", "1955-12-31"],
      "ocr_gates": {"hit": 0.75, "word_share": 0.70}, "context_chars": 60, "reservoir": 5, "min_context_chars": 10,
      "min_letter_share": 0.8, "contexts_per_term": 2}


def test_matcher_whole_words_case_and_separators():
    m = Matcher([("blackout curtain", False), ("radar", False), ("NATO", True), ("Big Three", True)])
    text = "Black-out  curtain; radars, Radar. NATO nato Big Three big three"
    got = [(text[s:e], k) for s, e, k in m.find(text)]
    assert ("Black-out  curtain", key("blackout curtain", False)) in got
    assert ("Radar", ("radar", False)) in got and not any(g[0] == "radars" for g in got)
    assert ("NATO", ("NATO", True)) in got and not any(g[0] == "nato" for g in got)
    assert [g[0] for g in got].count("Big Three") == 1 and "big three" not in [g[0] for g in got]


def test_frame_cuts_forward_to_a_word_start():
    text = "alpha beta gamma delta epsilon radar"
    s = text.index("radar")
    assert frame(text, s, 14) == "epsilon "
    assert frame(text, 6, 100) == "alpha "


def test_control_closest_in_log_frequency():
    tf = {"a": 10.0, "b": 0.9, "c": 0.0}
    assert choose_control(1.0, ["a", "b", "c"], tf) == "b"
    assert choose_control(1.0, ["c"], tf) is None and choose_control(0.0, ["a"], tf) is None


def test_pick_frames_rules():
    good = "the fleet sailed at dawn and the guns were heard along the coast " * 3      # > 120 characters
    items = [(1, "d1", "1942-01-01", "radar", good),
             (2, "d2", "1942-01-02", "radar", "x1 #### 77 ### ## 9 ## 8 ### 12 ##### 3 # " * 2),   # debris
             (3, "d3", "1942-01-03", "radar", "a new radar set " + good),                         # term inside
             (4, "d4", "1942-01-04", "radar", "a reprint: " + good),                              # same tail
             (5, "d5", "1942-01-05", "radar", "short"),
             (6, "d6", "1942-01-06", "radar", "the periscope showed nothing to the watch officer that night " * 3)]
    got = pick_frames(items, [word_regex("radar", False)], RQ)
    assert [g[0] for g in got] == ["d1", "d6"]


def test_scan_one_file(tmp_path):
    rows = [
        # train window: counts only
        ("t1", "train", "1935-05-01", "The searchlight and the searchlight again.", 6, 0.9, 0.9),
        ("t2", "train", "1925-05-01", "A searchlight outside the window.", 4, 0.9, 0.9),
        # post window: counts and frames; the second radar is not the first occurrence
        ("p1", "post", "1943-02-01", "Navy men on the ship watched the screen as the radar found the plane. Radar again.",
         15, 0.95, 0.9),
        ("p2", "post", "1944-02-01", "In the dark the operators trusted their radar more than their eyes.", 12, 0.5, 0.9),
        ("p3", "post", "1946-03-01", "Before the war the French resistance was small; the Resistance grew.", 12, 0.9, 0.9),
        ("p4", "embargo", "1939-07-15", "radar radar", 2, 0.9, 0.9),
    ]
    cols = ["article_id", "split", "date", "text", "n_words", "ocr_hit", "ocr_word_share"]
    t = pa.table({c: [r[i] for r in rows] for i, c in enumerate(cols)})
    path = tmp_path / "x.parquet"
    pq.write_table(t, path)
    cand = {"term": ["radar", "resistance"], "cs": [False, False], "controls": [["searchlight"], ["opposition"]],
            "context_pattern": ["", r"\b(French|Dutch) resistance\b"]}
    out = scan((path, cand, RQ, 1))
    assert out["words"]["train"] == 6 and out["words"]["post"] == 39
    assert out["train"][("searchlight", False)] == 2
    assert out["post"][("radar", False)] == 3
    res = {k: sorted(v, key=lambda x: -x[0]) for k, v in out["res"].items()}
    assert [x[1] for x in res["radar"]] == ["p1"]                      # p2 fails the OCR gate
    surface, ctx = res["radar"][0][3], res["radar"][0][4]
    assert surface == "radar" and ctx.endswith("as the ") and not re.search("radar", ctx, re.I)
    assert res["resistance"][0][3] == "resistance" and res["resistance"][0][4].endswith("the French ")
