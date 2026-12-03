"""Multi-object tracking metrics: HOTA, IDF1 and CLEAR-MOT (MOTA, ID switches).

Implemented here rather than imported so the numbers in ``results/tracking.json``
do not depend on a package that is not on PyPI (TrackEval is installed from
GitHub) and so every step is visible and tested. The definitions follow:

* **HOTA** -- Luiten et al., "HOTA: A Higher Order Metric for Evaluating
  Multi-Object Tracking", IJCV 2021, and TrackEval's ``hota.py``: detection
  and association accuracy averaged over IoU thresholds 0.05..0.95.
* **IDF1** -- Ristani et al., ECCV 2016 workshops: the best one-to-one
  assignment of predicted ids to true ids over the whole sequence.
* **MOTA / IDSW** -- Bernardin & Stiefelhagen, 2008 (CLEAR MOT), with
  matches carried over from the previous frame when they still overlap, as in
  py-motmetrics and TrackEval.

``tests/test_mot_metrics.py`` checks each against cases worked out by hand
(perfect tracking, one id split in two, two ids swapped, misses and false
positives).

Why three numbers. The identity work in this project fails in two different
ways -- one student split into several ids, and several students merged into
one -- and the metrics weigh them differently. MOTA barely sees either (an id
switch costs one frame); IDF1 punishes both through the global assignment;
HOTA separates detection (DetA) from association (AssA), which is exactly the
split between "found the student" and "kept them as one person".

Boxes are ``(x, y, w, h)`` in pixels, as in the MOT Challenge format.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment

EPS = np.finfo("float").eps
HOTA_ALPHAS = np.arange(0.05, 0.99, 0.05)

#: frame -> list of (id, (x, y, w, h))
Sequence_ = Mapping[int, Sequence[tuple[int, Sequence[float]]]]


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pairwise IoU between ``(n, 4)`` and ``(m, 4)`` arrays of xywh boxes."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    ax2, ay2 = a[:, 0] + a[:, 2], a[:, 1] + a[:, 3]
    bx2, by2 = b[:, 0] + b[:, 2], b[:, 1] + b[:, 3]
    iw = np.clip(np.minimum(ax2[:, None], bx2[None]) - np.maximum(a[:, None, 0], b[None, :, 0]), 0, None)
    ih = np.clip(np.minimum(ay2[:, None], by2[None]) - np.maximum(a[:, None, 1], b[None, :, 1]), 0, None)
    inter = iw * ih
    union = (a[:, 2] * a[:, 3])[:, None] + (b[:, 2] * b[:, 3])[None] - inter
    out = np.zeros_like(inter)
    mask = union > 0
    out[mask] = inter[mask] / union[mask]
    return out


@dataclass
class _Frame:
    gt_ids: np.ndarray       # indices into the gt id table
    pr_ids: np.ndarray
    sim: np.ndarray          # IoU, gt x pred


def _prepare(gt: Sequence_, pred: Sequence_, frames: Sequence[int] | None):
    """Re-index ids to 0..n-1 and compute IoU per frame."""
    keys = sorted(set(frames) if frames is not None else set(gt) | set(pred))
    gt_index: dict[int, int] = {}
    pr_index: dict[int, int] = {}
    out: list[_Frame] = []
    for f in keys:
        g = list(gt.get(f, ()))
        p = list(pred.get(f, ()))
        gi = np.array([gt_index.setdefault(i, len(gt_index)) for i, _ in g], dtype=int)
        pi = np.array([pr_index.setdefault(i, len(pr_index)) for i, _ in p], dtype=int)
        sim = iou_matrix(np.array([b for _, b in g]).reshape(-1, 4),
                         np.array([b for _, b in p]).reshape(-1, 4))
        out.append(_Frame(gi, pi, sim))
    return out, len(gt_index), len(pr_index)


def hota(gt: Sequence_, pred: Sequence_, frames: Sequence[int] | None = None) -> dict:
    """HOTA, DetA, AssA, LocA (averaged over alphas) and HOTA at alpha 0.5."""
    seq, n_gt, n_pr = _prepare(gt, pred, frames)
    gt_count = np.zeros((n_gt, 1))
    pr_count = np.zeros((1, n_pr))
    potential = np.zeros((n_gt, n_pr))
    for fr in seq:
        if len(fr.gt_ids) and len(fr.pr_ids):
            s = fr.sim
            denom = s.sum(0)[None, :] + s.sum(1)[:, None] - s
            sim_iou = np.zeros_like(s)
            mask = denom > EPS
            sim_iou[mask] = s[mask] / denom[mask]
            potential[fr.gt_ids[:, None], fr.pr_ids[None, :]] += sim_iou
        gt_count[fr.gt_ids] += 1
        pr_count[0, fr.pr_ids] += 1
    global_align = potential / np.maximum(EPS, gt_count + pr_count - potential)

    na = len(HOTA_ALPHAS)
    tp, fn, fp, loc = np.zeros(na), np.zeros(na), np.zeros(na), np.zeros(na)
    matches = [np.zeros((n_gt, n_pr)) for _ in range(na)]
    for fr in seq:
        ng, np_ = len(fr.gt_ids), len(fr.pr_ids)
        if ng == 0 or np_ == 0:
            fn += ng
            fp += np_
            continue
        score = global_align[fr.gt_ids[:, None], fr.pr_ids[None, :]] * fr.sim
        rows, cols = linear_sum_assignment(-score)
        for a, alpha in enumerate(HOTA_ALPHAS):
            keep = fr.sim[rows, cols] >= alpha - EPS
            r, c = rows[keep], cols[keep]
            n = len(r)
            tp[a] += n
            fn[a] += ng - n
            fp[a] += np_ - n
            if n:
                loc[a] += fr.sim[r, c].sum()
                matches[a][fr.gt_ids[r], fr.pr_ids[c]] += 1

    ass_a = np.zeros(na)
    for a in range(na):
        m = matches[a]
        ass_a[a] = (m * (m / np.maximum(1, gt_count + pr_count - m))).sum() / max(1, tp[a])
    det_a = tp / np.maximum(1, tp + fn + fp)
    hota_a = np.sqrt(det_a * ass_a)
    loc_a = np.maximum(1e-10, loc) / np.maximum(1e-10, tp)
    i50 = int(np.argmin(np.abs(HOTA_ALPHAS - 0.5)))
    return {
        "HOTA": float(hota_a.mean()), "DetA": float(det_a.mean()),
        "AssA": float(ass_a.mean()), "LocA": float(loc_a.mean()),
        "HOTA(0.5)": float(hota_a[i50]),
    }


def identity(gt: Sequence_, pred: Sequence_, frames: Sequence[int] | None = None,
             threshold: float = 0.5) -> dict:
    """IDF1, IDP, IDR from the best one-to-one id assignment over the sequence."""
    seq, n_gt, n_pr = _prepare(gt, pred, frames)
    overlap = np.zeros((n_gt, n_pr))
    gt_count = np.zeros(n_gt)
    pr_count = np.zeros(n_pr)
    for fr in seq:
        gt_count[fr.gt_ids] += 1
        pr_count[fr.pr_ids] += 1
        if len(fr.gt_ids) and len(fr.pr_ids):
            r, c = np.nonzero(fr.sim >= threshold - EPS)
            np.add.at(overlap, (fr.gt_ids[r], fr.pr_ids[c]), 1)
    idtp = 0.0
    if n_gt and n_pr:
        rows, cols = linear_sum_assignment(-overlap)
        idtp = float(overlap[rows, cols].sum())
    total_gt, total_pr = gt_count.sum(), pr_count.sum()
    return {
        "IDF1": 2 * idtp / max(1, total_gt + total_pr),
        "IDP": idtp / max(1, total_pr),
        "IDR": idtp / max(1, total_gt),
        "IDTP": int(idtp),
    }


def clear(gt: Sequence_, pred: Sequence_, frames: Sequence[int] | None = None,
          threshold: float = 0.5) -> dict:
    """MOTA, MOTP, ID switches, fragmentations, FP, FN, MT/PT/ML."""
    seq, n_gt, n_pr = _prepare(gt, pred, frames)
    tp = fp = fn = idsw = 0
    iou_sum = 0.0
    last_match: dict[int, int] = {}      # gt -> pred it was last matched to
    prev_frame: dict[int, int] = {}      # gt -> pred matched in the previous frame
    tracked = defaultdict(int)
    present = defaultdict(int)
    was_tracked: dict[int, bool] = {}
    ever_tracked: set[int] = set()
    frag = 0
    for fr in seq:
        for g in fr.gt_ids:
            present[int(g)] += 1
        ng, np_ = len(fr.gt_ids), len(fr.pr_ids)
        if ng == 0 or np_ == 0:
            fn += ng
            fp += np_
            for g in fr.gt_ids:
                was_tracked[int(g)] = False
            prev_frame = {}
            continue
        s = fr.sim.copy()
        s[s < threshold - EPS] = 0
        # Prefer keeping last frame's pairing: a large bonus on those cells,
        # so continuity wins ties as in CLEAR MOT.
        bonus = np.zeros_like(s)
        for i, g in enumerate(fr.gt_ids):
            for j, p in enumerate(fr.pr_ids):
                if prev_frame.get(int(g)) == int(p) and s[i, j] > 0:
                    bonus[i, j] = 1000
        rows, cols = linear_sum_assignment(-(s + bonus))
        keep = s[rows, cols] > 0
        rows, cols = rows[keep], cols[keep]
        matched_now: dict[int, int] = {}
        for i, j in zip(rows, cols):
            g, p = int(fr.gt_ids[i]), int(fr.pr_ids[j])
            matched_now[g] = p
            if g in last_match and last_match[g] != p:
                idsw += 1
            last_match[g] = p
            iou_sum += fr.sim[i, j]
            tracked[g] += 1
        for g in fr.gt_ids:
            g = int(g)
            now = g in matched_now
            # A fragmentation is a track that was lost and then picked up
            # again (py-motmetrics' definition), counted when it resumes.
            if now and was_tracked.get(g) is False and g in ever_tracked:
                frag += 1
            if now:
                ever_tracked.add(g)
            was_tracked[g] = now
        n = len(rows)
        tp += n
        fn += ng - n
        fp += np_ - n
        prev_frame = matched_now
    n_gt_dets = tp + fn
    ratios = [tracked[g] / present[g] for g in present]
    return {
        "MOTA": 1 - (fn + fp + idsw) / max(1, n_gt_dets),
        "MOTP": iou_sum / max(1, tp),
        "IDSW": idsw, "Frag": frag, "TP": tp, "FP": fp, "FN": fn,
        "MT": sum(r >= 0.8 for r in ratios), "PT": sum(0.2 <= r < 0.8 for r in ratios),
        "ML": sum(r < 0.2 for r in ratios),
        "GT_IDs": n_gt, "Pred_IDs": n_pr,
    }


def evaluate(gt: Sequence_, pred: Sequence_, frames: Sequence[int] | None = None) -> dict:
    """Every metric above, on the frames given (default: every frame in either)."""
    out = {}
    out.update(hota(gt, pred, frames))
    out.update(identity(gt, pred, frames))
    out.update(clear(gt, pred, frames))
    return {k: (round(v, 4) if isinstance(v, float) else int(v)) for k, v in out.items()}


def read_mot(path, keep_ignored: bool = False) -> dict[int, list[tuple[int, tuple]]]:
    """Read a MOT 1.1 ``gt.txt`` / tracker file: frame,id,x,y,w,h,conf,...

    In a ground-truth file column 7 is the "consider" flag; rows marked 0 are
    dropped unless ``keep_ignored``. In a tracker file it is a confidence and
    is ignored.
    """
    out: dict[int, list[tuple[int, tuple]]] = defaultdict(list)
    with open(path, encoding="utf-8-sig") as fh:
        for line in fh:
            parts = [p.strip() for p in line.replace(" ", ",").split(",") if p.strip()]
            if len(parts) < 6:
                continue
            frame, tid = int(float(parts[0])), int(float(parts[1]))
            box = tuple(float(v) for v in parts[2:6])
            if not keep_ignored and len(parts) >= 7 and float(parts[6]) == 0:
                continue
            out[frame].append((tid, box))
    return dict(out)
