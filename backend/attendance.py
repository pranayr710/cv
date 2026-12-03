"""Per-session attendance: who was in the room, from when to when, for how long.

Reads the two files a finished run already writes -- ``raw.jsonl`` (one record
per analysed frame, see ``schema.json``) and ``live_profiles.json`` (one record
per identity, from :func:`backend.student_profile.build_profiles`) -- and writes

``attendance.csv``
    One row per student: ``student_id, name, first_seen, last_seen,
    minutes_present, confidence, sightings``.

``attendance_excluded.csv``
    Everything that was seen but is **not** on the attendance list, each with
    the reason: identities never verified by face, the instructor, printed
    faces, fragments and transients the profile stage rejected, identities
    whose confidence is below the floor, and the count of detections that
    never got an id at all.

Rules this module keeps
-----------------------

* **The roster decision is not made twice.** Whether an identity is a
  student (not a poster, not the teacher, not a 2-frame ghost) is decided once
  in ``build_profiles``; attendance reads ``is_student`` and the stated reason
  instead of re-deriving its own, weaker version.
* **Nobody is dropped silently.** A detection that cannot be attributed to a
  student goes to the excluded file with a reason. An attendance list that
  quietly omits people is the failure the identity audit found
  (docs/IDENTITY_GROUND_TRUTH.md, failure 3).
* **Names are never guessed.** A batch run numbers people 1..N within itself,
  unrelated to the enrolled gallery's ids (see ``tools/run/batch_session.py``),
  so ``name`` is left empty unless the caller passes an id -> name mapping
  that was resolved against the gallery.

``confidence`` is the share of an identity's sightings in which its face was
actually seen. An identity is listed when that share is at least 25% or the
face was seen clearly at least 10 times. The rest were carried by body tracking alone, which keeps a
track but cannot tell who is in it; an identity held mostly by tracking is the
kind that absorbs a neighbour (the 3-person merge in the audit).

``minutes_present`` counts each sighting as covering one sampling interval
(the median gap between analysed frames), merged so overlapping intervals are
not counted twice. ``last_seen - first_seen`` would instead count the time a
student spent out of the room.

Run on a finished batch folder:
    python -m backend.attendance outputs/run1
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from collections import defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

#: Below this share of face-verified sightings an identity is listed as
#: excluded rather than marked present: most of its presence rests on a body
#: track that could belong to anyone...
MIN_CONFIDENCE: float = 0.25

#: ...unless the face was seen clearly at least this many times anyway. The
#: share alone excluded a person who sat in view for a whole 40-second test
#: clip with their face clear in 29 of 197 frames (15%): turned half away,
#: but identified many times over. The share measures how much of the
#: presence is face-backed; this count measures whether the identity is.
MIN_FACE_SIGHTINGS: int = 10

#: A sighting never covers more than this, whatever the sampling gap: a
#: recording with a long pause would otherwise credit the whole pause.
MAX_STEP_MS: int = 5_000

ATTENDANCE_COLUMNS = (
    "student_id", "name", "first_seen", "last_seen", "minutes_present",
    "confidence", "sightings",
)
EXCLUDED_COLUMNS = (
    "id", "kind", "first_seen", "last_seen", "minutes_present", "confidence",
    "sightings", "reason",
)


@dataclass
class _Seen:
    """Every sighting of one person_id."""

    times_ms: list[int] = field(default_factory=list)
    with_face: int = 0


def clock(ms: int | float | None) -> str:
    """``83500`` -> ``"00:01:23"``, time from the start of the recording."""
    if ms is None:
        return ""
    s = int(ms // 1000)
    return f"{s // 3600:02d}:{s % 3600 // 60:02d}:{s % 60:02d}"


def sampling_step_ms(frame_times_ms: Iterable[int]) -> int:
    """The median gap between consecutive analysed frames, capped.

    Returns 0 for fewer than two frames: one frame proves presence at an
    instant, not for any length of time.
    """
    times = sorted(set(int(t) for t in frame_times_ms))
    gaps = [b - a for a, b in zip(times, times[1:]) if b > a]
    if not gaps:
        return 0
    return int(min(statistics.median(gaps), MAX_STEP_MS))


def minutes_present(times_ms: Iterable[int], step_ms: int) -> float:
    """Length of the union of ``[t, t + step)`` over every sighting, in minutes."""
    total = 0
    end = None
    for t in sorted(set(int(t) for t in times_ms)):
        if end is None or t >= end:
            total += step_ms
        else:
            total += t + step_ms - end
        end = t + step_ms
    return round(total / 60_000, 2)


def _has_face(person: Mapping[str, Any]) -> bool:
    face = person.get("face")
    return isinstance(face, Mapping) and face.get("bbox") is not None


def _safe_cell(value: Any) -> Any:
    """Neutralise text a spreadsheet would run as a formula (CSV injection)."""
    if isinstance(value, str) and value[:1] in ("=", "+", "-", "@", "\t", "\r"):
        return "'" + value
    return value


def collect(frames: Iterable[Mapping[str, Any]]) -> tuple[dict[int, _Seen], list[int], list[int]]:
    """Sightings per person_id, all frame times, and times of id-less detections."""
    seen: dict[int, _Seen] = defaultdict(_Seen)
    frame_times: list[int] = []
    no_id: list[int] = []
    for record in frames:
        t = int(record.get("timestamp_ms") or 0)
        frame_times.append(t)
        for person in record.get("persons") or ():
            pid = person.get("person_id")
            if pid is None:
                no_id.append(t)
                continue
            s = seen[int(pid)]
            s.times_ms.append(t)
            if _has_face(person):
                s.with_face += 1
    return seen, frame_times, no_id


def build_attendance(
    frames: Iterable[Mapping[str, Any]],
    profiles: Iterable[Mapping[str, Any]],
    names: Mapping[int, str] | None = None,
    min_confidence: float = MIN_CONFIDENCE,
    min_face_sightings: int = MIN_FACE_SIGHTINGS,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Attendance rows and excluded rows for one session.

    Args:
        frames: ``raw.jsonl`` records.
        profiles: ``live_profiles.json`` records (``person_id``,
            ``is_student``, ``rejected_reason``, ``role``). An identity with no
            profile is excluded, not assumed to be a student.
        names: Optional ``{person_id: name}`` resolved against the enrolled
            gallery. Omit it for an anonymous run.
        min_confidence: Floor on the face-verified share of sightings.
        min_face_sightings: An identity whose face was seen at least this many
            times is listed even below ``min_confidence``.

    Returns:
        ``(attendance, excluded)``, each a list of dicts keyed by
        :data:`ATTENDANCE_COLUMNS` / :data:`EXCLUDED_COLUMNS`. Attendance is
        ordered by first appearance.
    """
    names = names or {}
    seen, frame_times, no_id = collect(frames)
    step = sampling_step_ms(frame_times)
    by_id = {int(p["person_id"]): p for p in profiles if p.get("person_id") is not None}

    attendance: list[dict[str, Any]] = []
    excluded: list[dict[str, Any]] = []
    for pid, s in seen.items():
        n = len(s.times_ms)
        confidence = round(s.with_face / n, 2) if n else 0.0
        common = {
            "first_seen": clock(min(s.times_ms)),
            "last_seen": clock(max(s.times_ms)),
            "minutes_present": minutes_present(s.times_ms, step),
            "confidence": confidence,
            "sightings": n,
        }
        profile = by_id.get(pid)
        if profile is None:
            kind, reason = "unprofiled", "no profile was built for this id"
        elif pid < 0:
            kind, reason = "unidentified", (
                profile.get("rejected_reason")
                or "never matched by a face good enough to say who this is")
        elif profile.get("role") == "instructor":
            kind, reason = "instructor", "declared as the person teaching this recording"
        elif not profile.get("is_student"):
            reason = str(profile.get("rejected_reason") or "not a student")
            kind = reason.split(":", 1)[0].strip() or "rejected"
        elif confidence < min_confidence and s.with_face < min_face_sightings:
            kind, reason = "low_confidence", (
                f"face seen in {s.with_face} of {n} sightings "
                f"({confidence:.0%}), below both the {min_confidence:.0%} floor "
                f"and {min_face_sightings} clear sightings -- presence rests "
                "mostly on a body track that could be anyone")
        else:
            attendance.append({"student_id": pid, "name": names.get(pid, ""),
                               **common, "_t0": min(s.times_ms)})
            continue
        excluded.append({"id": pid, "kind": kind, **common, "reason": reason})

    if no_id:
        excluded.append({
            "id": "", "kind": "no_id",
            "first_seen": clock(min(no_id)), "last_seen": clock(max(no_id)),
            "minutes_present": "", "confidence": "", "sightings": len(no_id),
            "reason": "person detections that never received an id; they may be "
                      "students on the list above or people missing from it",
        })

    attendance.sort(key=lambda r: (r.pop("_t0"), r["student_id"]))
    excluded.sort(key=lambda r: (r["kind"] == "no_id", -int(r["sightings"])))
    return attendance, excluded


def _write_csv(path: Path, columns: tuple[str, ...], rows: list[dict[str, Any]]) -> None:
    # utf-8-sig so Excel on Windows reads names with accents correctly.
    with path.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow({c: _safe_cell(row.get(c, "")) for c in columns})


def _read_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open(encoding="utf-8-sig") as fh:
        for line in fh:
            if line.strip():
                yield json.loads(line)


def write_attendance(
    run_dir: str | Path,
    names: Mapping[int, str] | None = None,
    min_confidence: float = MIN_CONFIDENCE,
) -> tuple[Path, Path, int, int]:
    """Write ``attendance.csv`` and ``attendance_excluded.csv`` into a run folder.

    Returns:
        ``(attendance_path, excluded_path, n_present, n_excluded)``.

    Raises:
        FileNotFoundError: If the folder lacks ``raw.jsonl`` or
            ``live_profiles.json``.
    """
    run = Path(run_dir)
    raw, prof = run / "raw.jsonl", run / "live_profiles.json"
    for p in (raw, prof):
        if not p.is_file():
            raise FileNotFoundError(f"{p} not found -- is this a finished run folder?")
    profiles = json.loads(prof.read_text(encoding="utf-8-sig"))
    if isinstance(profiles, Mapping):
        profiles = list(profiles.values())
    attendance, excluded = build_attendance(
        _read_jsonl(raw), profiles, names, min_confidence)
    a_path, e_path = run / "attendance.csv", run / "attendance_excluded.csv"
    _write_csv(a_path, ATTENDANCE_COLUMNS, attendance)
    _write_csv(e_path, EXCLUDED_COLUMNS, excluded)
    return a_path, e_path, len(attendance), len(excluded)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("run_dir", help="a finished run folder (has raw.jsonl)")
    parser.add_argument("--min-confidence", type=float, default=MIN_CONFIDENCE)
    args = parser.parse_args(argv)
    a, e, n, m = write_attendance(args.run_dir, min_confidence=args.min_confidence)
    print(f"{n} present -> {a}")
    print(f"{m} excluded (with reasons) -> {e}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
