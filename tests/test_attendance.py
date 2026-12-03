"""Attendance export: who is listed, who is excluded and why, and the minutes."""

from __future__ import annotations

import csv
import json

import pytest

from backend.attendance import (
    build_attendance,
    clock,
    minutes_present,
    sampling_step_ms,
    write_attendance,
)

FACE = {"bbox": [0, 0, 40, 40], "landmarks": None, "ear": None}


def frame(t_ms, *people):
    """people: (person_id, has_face) pairs."""
    return {"frame_id": t_ms // 1000, "timestamp_ms": t_ms, "scene": None,
            "persons": [{"person_id": pid, "face": FACE if face else None}
                        for pid, face in people]}


def student(pid, **kw):
    return {"person_id": pid, "is_student": True, "rejected_reason": None,
            "role": "student", **kw}


def test_clock_formats_offset_from_start():
    assert clock(0) == "00:00:00"
    assert clock(83_500) == "00:01:23"
    assert clock(3_725_000) == "01:02:05"
    assert clock(None) == ""


def test_sampling_step_is_median_gap_and_capped():
    assert sampling_step_ms([0, 1000, 2000, 3000, 10_000]) == 1000
    assert sampling_step_ms([0]) == 0
    assert sampling_step_ms([0, 60_000]) == 5_000      # a pause is not presence


def test_minutes_present_counts_overlap_once_and_gaps_not_at_all():
    # 0..3 s continuous (3 sightings x 1 s), then back at 60 s for 1 s
    assert minutes_present([0, 1000, 2000, 60_000], 1000) == round(4 / 60, 2)
    # duplicate timestamps (two boxes, one frame) are not double counted
    assert minutes_present([0, 0, 0], 60_000) == 1.0
    # partial overlap: [0, 1.5) and [1, 2.5) -> 2.5 s
    assert minutes_present([0, 1000], 1500) == round(2.5 / 60, 2)


def test_students_listed_in_order_of_arrival_with_presence_not_span():
    frames = [frame(t * 1000, (2, True)) for t in range(0, 120)]          # 2 min
    frames += [frame(t * 1000, (1, True)) for t in range(30, 60)]          # 30 s
    frames += [frame(t * 1000, (1, True)) for t in range(600, 630)]        # back later
    rows, excluded = build_attendance(frames, [student(1), student(2)])
    assert [r["student_id"] for r in rows] == [2, 1]
    one = rows[1]
    assert one["first_seen"] == "00:00:30" and one["last_seen"] == "00:10:29"
    assert one["minutes_present"] == 1.0          # 60 sightings, not the 10-minute span
    assert one["confidence"] == 1.0 and one["name"] == ""
    assert excluded == []


def test_nobody_disappears_every_non_student_has_a_reason():
    frames = [frame(t * 1000, (1, True), (8, True), (10, True), (-1, False),
                    (5, False), (None, False))
              for t in range(20)]
    profiles = [
        student(1),
        student(8, role="instructor", is_student=False, rejected_reason="instructor: named"),
        student(10, is_student=False, rejected_reason="printed face: appearance did not change"),
        student(-1, is_student=False, rejected_reason="unidentified: no face"),
        student(5),                                   # a student, but never seen by face
    ]
    rows, excluded = build_attendance(frames, profiles)
    assert [r["student_id"] for r in rows] == [1]
    kinds = {r["kind"]: r for r in excluded}
    assert set(kinds) == {"instructor", "printed face", "unidentified", "low_confidence", "no_id"}
    assert kinds["low_confidence"]["id"] == 5 and kinds["low_confidence"]["confidence"] == 0.0
    assert kinds["no_id"]["sightings"] == 20
    assert excluded[-1]["kind"] == "no_id"            # the summary row comes last
    assert all(r["reason"] for r in excluded)


def test_identity_without_a_profile_is_excluded_not_assumed_a_student():
    rows, excluded = build_attendance([frame(0, (3, True)), frame(1000, (3, True))], [])
    assert rows == []
    assert excluded[0]["kind"] == "unprofiled"


def test_confidence_floor_is_the_share_of_face_sightings():
    frames = [frame(t * 1000, (4, t < 3)) for t in range(10)]          # face in 3 of 10
    rows, _ = build_attendance(frames, [student(4)], min_confidence=0.25)
    assert rows[0]["confidence"] == 0.3
    rows, excluded = build_attendance(frames, [student(4)], min_confidence=0.5)
    assert rows == [] and excluded[0]["kind"] == "low_confidence"


def test_many_clear_sightings_count_even_as_a_small_share():
    # Half turned away: face in 12 of 100 sightings -- 12%, but 12 times over.
    frames = [frame(t * 1000, (6, t % 8 == 0 and t < 96)) for t in range(100)]
    rows, excluded = build_attendance(frames, [student(6)])
    assert [r["student_id"] for r in rows] == [6] and rows[0]["confidence"] == 0.12
    rows, excluded = build_attendance(frames, [student(6)], min_face_sightings=20)
    assert rows == [] and excluded[0]["kind"] == "low_confidence"


def test_names_only_when_supplied():
    rows, _ = build_attendance([frame(0, (1, True))], [student(1)], names={1: "Asha"})
    assert rows[0]["name"] == "Asha"


def test_write_attendance_writes_both_files_and_defuses_formulas(tmp_path):
    frames = [frame(t * 1000, (1, True), (None, False)) for t in range(5)]
    with (tmp_path / "raw.jsonl").open("w", encoding="utf-8") as fh:
        for f in frames:
            fh.write(json.dumps(f) + "\n")
    (tmp_path / "live_profiles.json").write_text(json.dumps([student(1)]), encoding="utf-8")

    a, e, n, m = write_attendance(tmp_path)
    assert (n, m) == (1, 1)
    with a.open(encoding="utf-8-sig", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert rows[0]["student_id"] == "1" and rows[0]["sightings"] == "5"
    assert list(rows[0]) == ["student_id", "name", "first_seen", "last_seen",
                             "minutes_present", "confidence", "sightings"]

    from backend.attendance import _safe_cell
    assert _safe_cell("=HYPERLINK(1)") == "'=HYPERLINK(1)"
    assert _safe_cell("Asha") == "Asha"


def test_write_attendance_needs_a_finished_run(tmp_path):
    with pytest.raises(FileNotFoundError):
        write_attendance(tmp_path)
