"""raw.jsonl -> MOT export and scoring against a CVAT-style gt.txt."""

from __future__ import annotations

import json

from tools.evaluate.eval_tracking import record, score_run
from tools.evaluate.export_mot import frame_step, main, mot_id, to_mot


def rec(frame_id, ts, *persons, scene=None):
    return {"frame_id": frame_id, "timestamp_ms": ts, "scene": scene,
            "persons": [{"person_id": pid, "track_id": tid, "bbox": box, "confidence": 0.9}
                        for pid, tid, box in persons]}


def test_frame_step_batch_numbering_vs_source_indices():
    # batch_session: analysed frames 0,1,2 stamped as 30 fps with sample rate 5
    batch = [rec(i, int(i * 5 * 1000 / 30)) for i in range(10)]
    assert frame_step(batch) == 5
    # integrate.process_video: frame_id is already the source index
    source = [rec(i * 5, int(i * 5 * 1000 / 30)) for i in range(10)]
    assert frame_step(source) == 1


def test_ids_null_skipped_negative_mapped_positive():
    records = [rec(0, 0, (3, 11, [1, 2, 3, 4]), (-2, 12, [5, 6, 7, 8]), (None, 13, [9, 9, 9, 9]))]
    tracks, frames, _ = to_mot(records, "person", step=5)
    assert frames == [1]
    assert tracks[1] == [(3, (1.0, 2.0, 3.0, 4.0)), (1_000_002, (5.0, 6.0, 7.0, 8.0))]
    by_track, _, _ = to_mot(records, "track", step=5)
    assert [i for i, _ in by_track[1]] == [11, 12, 13]
    assert mot_id(-1) == 1_000_001


def test_ids_that_restart_per_scene_are_namespaced():
    records = [rec(0, 0, (3, 1, [0, 0, 5, 5]), (-1, 2, [9, 9, 5, 5]), scene=0),
               rec(1, 166, (4, 1, [0, 0, 5, 5]), (-1, 2, [9, 9, 5, 5]), scene=1)]
    person, _, _ = to_mot(records, "person", step=1)
    assert [i for i, _ in person[1]] == [3, 1_000_001]
    assert [i for i, _ in person[2]] == [4, 10_000_000 + 1_000_001]
    track, _, _ = to_mot(records, "track", step=1)
    assert [i for i, _ in track[1]] == [1, 2]
    assert [i for i, _ in track[2]] == [10_000_001, 10_000_002]


def test_cli_writes_mot_lines(tmp_path):
    raw = tmp_path / "raw.jsonl"
    raw.write_text("\n".join(json.dumps(rec(i, int(i * 5000 / 30), (1, 4, [10, 20, 30, 40])))
                             for i in range(3)), encoding="utf-8")
    out = tmp_path / "mot.txt"
    assert main([str(raw), "-o", str(out)]) == 0
    lines = out.read_text().splitlines()
    assert lines[0] == "1,1,10.00,20.00,30.00,40.00,0.9000,-1,-1,-1"
    assert [line.split(",")[0] for line in lines] == ["1", "6", "11"]


def test_score_run_person_vs_track_and_record(tmp_path):
    # One student. The tracker loses them halfway (new track id); identity
    # resolution puts both tracks under one person id.
    box = [10, 10, 50, 100]
    records = [rec(i, int(i * 5000 / 30), (1, 7 if i < 5 else 8, box)) for i in range(10)]
    raw = tmp_path / "raw.jsonl"
    raw.write_text("\n".join(json.dumps(r) for r in records), encoding="utf-8")
    gt = tmp_path / "gt.txt"
    # Annotated on every source frame; only frames 1, 6, 11, ... were analysed.
    gt.write_text("".join(f"{f},1,10,10,50,100,1,1,1\n" for f in range(1, 50)))

    m = score_run(gt, raw)
    assert m["frame_step"] == 5 and m["frames_scored"] == 10
    assert m["person"]["IDF1"] == 1.0 and m["person"]["Pred_IDs"] == 1
    assert m["track"]["IDF1"] == 0.5 and m["track"]["IDSW"] == 1
    assert m["person"]["FN"] == 0                       # unanalysed frames are not misses

    out = tmp_path / "tracking.json"
    record("after", "gt.txt", "run", m, path=out)
    record("before", "gt.txt", "run", m, path=out)
    data = json.loads(out.read_text())
    assert set(data["runs"]) == {"after", "before"} and "_about" in data
