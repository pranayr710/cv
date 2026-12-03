"""Scene segmentation in batch_session, on synthetic histograms (no video)."""

from __future__ import annotations

import numpy as np

from tools.run.batch_session import segment_scenes

ROOM_A = np.zeros(512, dtype=np.float32)
ROOM_A[[10, 20, 30]] = [1.0, 0.8, 0.6]
ROOM_B = np.zeros(512, dtype=np.float32)
ROOM_B[[200, 300, 400]] = [1.0, 0.7, 0.5]
BLOCKED_A = ROOM_A.copy()
BLOCKED_A[[10, 120]] = [0.4, 0.9]      # room A with something big in front


def seq(*parts):
    return [h.copy() for h, n in parts for _ in range(n)]


def test_one_room_is_one_scene():
    assert set(segment_scenes(seq((ROOM_A, 50)), 180)) == {0}


def test_a_real_room_change_is_kept():
    scenes = segment_scenes(seq((ROOM_A, 50), (ROOM_B, 50)), 180)
    assert scenes[:50] == [0] * 50 and scenes[50:] == [1] * 50


def test_a_room_revisited_is_merged():
    scenes = segment_scenes(seq((ROOM_A, 40), (ROOM_B, 300), (ROOM_A, 40)), 180)
    assert set(scenes[:40]) == set(scenes[-40:]) == {0} and set(scenes[40:340]) == {1}


def test_a_long_obstruction_between_the_same_room_is_that_room():
    """The measured failure: 42 sampled frames of an obstructed view, the same
    room on both sides, became a scene of its own and doubled the roster."""
    hists = seq((ROOM_A, 90), (BLOCKED_A, 42), (ROOM_A, 108))
    assert len(set(segment_scenes(hists, max_occlusion_frames=0))) == 2   # old behaviour
    assert set(segment_scenes(hists, max_occlusion_frames=180)) == {0}


def test_an_obstruction_longer_than_the_limit_stays_separate():
    hists = seq((ROOM_A, 90), (BLOCKED_A, 200), (ROOM_A, 90))
    assert len(set(segment_scenes(hists, max_occlusion_frames=180))) == 2


def test_a_different_room_at_the_end_is_not_folded():
    hists = seq((ROOM_A, 90), (BLOCKED_A, 42), (ROOM_B, 90))
    assert len(set(segment_scenes(hists, max_occlusion_frames=180))) == 3


def test_empty():
    assert segment_scenes([], 180) == []
