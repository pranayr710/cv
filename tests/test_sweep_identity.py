"""The identity sweep's grading, on synthetic tracks (no video, no models)."""

from __future__ import annotations

import numpy as np

from tools.diagnose.sweep_identity import (
    evaluate,
    identity_config,
    passes,
    rank_key,
    sweep,
)


def unit(seed):
    v = np.random.default_rng(seed).normal(size=512).astype(np.float32)
    return v / np.linalg.norm(v)


A, B, NOISE = unit(1), unit(2), unit(3)


def jitter(v, seed, amount=0.05):
    w = v + amount * unit(100 + seed)
    return w / np.linalg.norm(w)


def scene():
    """Two students, each lost by the tracker once (4 tracks), plus a blurry
    9 px 'face' on furniture that only a size gate can refuse."""
    frames = []
    for i in range(40):
        a_track = 1 if i < 20 else 3          # student A: track 1 then 3
        b_track = 2 if i < 20 else 4          # student B: track 2 then 4
        frames.append({
            "frame_id": i * 30,
            "track_ids": {"bytetrack": [a_track, b_track, 9]},
            "embeddings": [jitter(A, i), jitter(B, i + 50), jitter(NOISE, i + 90)],
            "scores": [0.8, 0.8, 0.7],
            "sizes": [60, 55, 9],
            "boxes": [(0, 0, 50, 100), (200, 0, 50, 100), (400, 300, 20, 20)],
        })
    return frames


def test_two_tracks_per_student_resolve_to_one_id_each():
    r = evaluate(scene(), identity_config(0.35, "off"), min_frames=3)
    assert r["ids"] == 3                        # A, B and the furniture "face"
    assert r["dup_frames"] == 0
    assert r["unidentified_pct"] == 0.0


def test_quality_gate_refuses_an_identity_founded_on_tiny_faces():
    # Only works because face sizes reach the resolver, as in batch_session.
    r = evaluate(scene(), identity_config(0.35, "35"), min_frames=3)
    assert r["ids"] == 2


def test_cooccurring_tracks_never_share_an_id_even_at_a_loose_threshold():
    r = evaluate(scene(), identity_config(-1.0, "off"), min_frames=3)
    assert r["dup_frames"] == 0 and r["ids"] == 3


def test_plain_track_id_lists_are_accepted():
    frames = scene()
    for f in frames:
        f["track_ids"] = f["track_ids"]["bytetrack"]
    assert evaluate(frames, identity_config(0.35, "off"), min_frames=3)["ids"] == 3


def test_gate_and_ranking_follow_the_project_plan():
    target = 2
    ok = {"ids": 4, "dup_frames": 0, "unidentified_pct": 7.0, "threshold": 0.3}
    assert passes(ok, target)
    assert not passes({**ok, "ids": 5}, target)
    assert not passes({**ok, "dup_frames": 1}, target)
    assert not passes({**ok, "unidentified_pct": 7.1}, target)
    exact_but_failing = {**ok, "ids": 2, "dup_frames": 1}
    assert sorted([exact_but_failing, ok], key=lambda r: rank_key(r, target))[0] is ok


def test_sweep_picks_the_gated_setting_on_the_synthetic_scene():
    rows = sweep(scene(), target=2, thresholds=(0.35,), gates=("off", "35"),
                 trackers=("bytetrack",), min_frames=3)
    best = min(rows, key=lambda r: rank_key(r, 2))
    assert (best["gate"], best["ids"], best["error"], best["passes"]) == ("35", 2, 0, True)
