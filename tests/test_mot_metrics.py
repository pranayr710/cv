"""Tracking metrics against cases small enough to work out by hand.

MOTA, IDF1, ID switches, FP, FN and fragmentations were also cross-checked
against py-motmetrics 1.4 on five randomised 120-frame scenes with switches,
splits, misses and false positives, and agreed exactly; that check is not a
test here because it would add a dependency for one comparison.
"""

from __future__ import annotations

import math

import pytest

from tools.evaluate.mot_metrics import evaluate, iou_matrix, read_mot

N = 20


def track(tid, frames, x=0.0):
    return {f: [(tid, (x, 0.0, 10.0, 10.0))] for f in frames}


def merge(*seqs):
    out = {}
    for s in seqs:
        for f, rows in s.items():
            out.setdefault(f, []).extend(rows)
    return out


def test_iou_matrix():
    m = iou_matrix([[0, 0, 10, 10]], [[0, 0, 10, 10], [5, 0, 10, 10], [20, 20, 5, 5]])
    assert m[0, 0] == 1.0
    assert m[0, 1] == pytest.approx(50 / 150)
    assert m[0, 2] == 0.0


def test_perfect_tracking_scores_one_everywhere():
    gt = merge(track(1, range(N)), track(2, range(N), x=50))
    pred = merge(track(7, range(N)), track(9, range(N), x=50))   # ids need not match
    r = evaluate(gt, pred)
    assert r["HOTA"] == 1.0 and r["DetA"] == 1.0 and r["AssA"] == 1.0
    assert r["IDF1"] == 1.0 and r["MOTA"] == 1.0
    assert r["IDSW"] == 0 and r["Frag"] == 0 and r["MT"] == 2


def test_one_person_split_into_two_ids():
    """The over-split this project suffers from: perfect boxes, two ids."""
    gt = track(1, range(N))
    pred = merge(track(5, range(N // 2)), track(6, range(N // 2, N)))
    r = evaluate(gt, pred)
    assert r["DetA"] == 1.0
    assert r["AssA"] == pytest.approx(0.5)            # each half: 10/(20+10-10)
    assert r["HOTA"] == pytest.approx(math.sqrt(0.5), abs=1e-4)
    assert r["IDF1"] == pytest.approx(0.5)            # best id covers 10 of 20
    assert r["IDSW"] == 1
    assert r["MOTA"] == pytest.approx(1 - 1 / N)      # MOTA barely notices
    assert r["Pred_IDs"] == 2 and r["GT_IDs"] == 1


def test_two_people_merged_under_one_id():
    """The worse failure: one predicted id on two people, one after the other."""
    gt = merge(track(1, range(N // 2)), track(2, range(N // 2, N), x=50))
    pred = merge(track(5, range(N // 2)), track(5, range(N // 2, N), x=50))
    r = evaluate(gt, pred)
    assert r["AssA"] == pytest.approx(0.5)
    assert r["IDF1"] == pytest.approx(0.5)
    assert r["IDSW"] == 0                              # CLEAR MOT does not see a merge


def test_misses_and_false_positives():
    gt = track(1, range(N))
    pred = merge(track(5, range(N // 2)), track(8, range(N), x=200))   # half missed + a ghost
    r = evaluate(gt, pred)
    assert r["FN"] == N // 2 and r["FP"] == N
    assert r["MOTA"] == pytest.approx(1 - (N // 2 + N) / N)
    assert r["DetA"] == pytest.approx((N // 2) / (N // 2 + N // 2 + N))
    assert r["PT"] == 1


def test_fragmentation_counts_a_track_that_is_lost_then_found():
    gt = track(1, range(N))
    pred = merge(track(5, range(0, 5)), track(5, range(10, N)))
    r = evaluate(gt, pred)
    assert r["Frag"] == 1 and r["IDSW"] == 0 and r["FN"] == 5


def test_restricting_to_analysed_frames():
    """Only frames the pipeline analysed are scored; others are not misses."""
    gt = track(1, range(N))
    pred = track(5, range(0, N, 5))
    assert evaluate(gt, pred, frames=list(range(0, N, 5)))["MOTA"] == 1.0
    assert evaluate(gt, pred)["FN"] == N - 4


def test_read_mot_drops_ignored_rows(tmp_path):
    p = tmp_path / "gt.txt"
    p.write_text("1,1,10,20,30,40,1,1,1.0\n1,2,0,0,5,5,0,1,1.0\n2,1,11,20,30,40,1,1,0.9\n")
    gt = read_mot(p)
    assert gt == {1: [(1, (10.0, 20.0, 30.0, 40.0))], 2: [(1, (11.0, 20.0, 30.0, 40.0))]}
    assert len(read_mot(p, keep_ignored=True)[1]) == 2
