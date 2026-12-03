"""Write a run's tracks in MOT Challenge 1.1 format, for scoring against CVAT ground truth.

One line per person box: ``frame,id,x,y,w,h,conf,-1,-1,-1``, with ``frame``
counted from 1 in the SOURCE video, so it lines up with a ``gt.txt`` exported
from CVAT ("MOT 1.1" format) for the same clip.

Which id is written (``--id``):

``person`` (default)
    The final ``person_id`` after two-pass identity resolution: the id a
    student is reported under, and the one the identity work changes.
``track``
    The raw tracker ``track_id``: what ByteTrack / BoT-SORT alone achieve.

Scoring both is how to see how much identity resolution adds on top of the
tracker.

Detections with no id are left out, so they count as misses: a student the
pipeline found but could not name is absent from every report. Negative
(never face-verified) person ids are real, distinct identities and are written
as ``1000000 + |id|`` because MOT ids must be positive.

Scenes. batch_session splits a recording into scenes where the picture
changes sharply and resolves identity per scene. The tracker restarts at each
scene, so tracker ids and never-verified (negative) person ids are written as
``scene * 10000000 + id``; positive person ids are already unique. A run of
several clips has one frame counter across all of them, so score it against
ground truth for the first clip only, or run each clip on its own.

Frame numbers. ``tools/run/batch_session.py`` numbers ANALYSED frames 0, 1,
2... and stamps ``timestamp_ms`` as if the video were 30 fps, so the source
frame is ``frame_id * sample_rate``. ``backend.integrate`` instead writes the
source index itself. :func:`frame_step` works out which from the file (ids that
jump by more than one are already source indices) and the command prints what
it decided; pass ``--frame-step`` to override.

Run:
    python -m tools.evaluate.export_mot outputs/run1/raw.jsonl -o outputs/run1/mot.txt
"""

from __future__ import annotations

import argparse
import json
import statistics
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

NEGATIVE_ID_BASE = 1_000_000
SCENE_ID_STRIDE = 10_000_000


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    with open(path, encoding="utf-8-sig") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def frame_step(records: Iterable[Mapping[str, Any]], fps: float = 30.0) -> int:
    """How many source frames one ``frame_id`` step is (see module docstring)."""
    recs = sorted(records, key=lambda r: r["frame_id"])
    ids = [int(r["frame_id"]) for r in recs]
    id_gaps = [b - a for a, b in zip(ids, ids[1:]) if b > a]
    if not id_gaps or statistics.median(id_gaps) > 1:
        return 1                                    # already source frame indices
    ts = [int(r.get("timestamp_ms") or 0) for r in recs]
    per_id = [(tb - ta) / (ib - ia)
              for (ia, ta), (ib, tb) in zip(zip(ids, ts), zip(ids[1:], ts[1:]))
              if ib > ia and tb > ta]
    if not per_id:
        return 1
    return max(1, round(statistics.median(per_id) * fps / 1000))


def mot_id(value: int) -> int:
    return value if value > 0 else NEGATIVE_ID_BASE + abs(value)


def to_mot(
    records: Iterable[Mapping[str, Any]], id_kind: str = "person", step: int = 1,
) -> tuple[dict[int, list[tuple[int, tuple]]], list[int], dict[int, list]]:
    """Boxes per MOT frame, every analysed MOT frame, and the boxes with confidence.

    Returns:
        ``({frame: [(id, (x, y, w, h))]}, [analysed frames], {frame: [(id, box, conf)]})``.
    """
    key = "person_id" if id_kind == "person" else "track_id"
    tracks: dict[int, list[tuple[int, tuple]]] = {}
    frames: list[int] = []
    for r in records:
        scene = int(r.get("scene") or 0)
        f = int(r["frame_id"]) * step + 1
        frames.append(f)
        for p in r.get("persons") or ():
            pid = p.get(key)
            if pid is None or not p.get("bbox"):
                continue
            x, y, w, h = (float(v) for v in p["bbox"][:4])
            pid = int(pid)
            # Positive person ids are already unique across scenes
            # (batch_session offsets them). Tracker ids and never-verified
            # negative ids restart in every scene, so they are namespaced by
            # scene or two different people would share one MOT id.
            if id_kind == "track" or pid < 0:
                out_id = scene * SCENE_ID_STRIDE + mot_id(pid)
            else:
                out_id = pid
            tracks.setdefault(f, []).append((out_id, (x, y, w, h), float(p.get("confidence") or 1.0)))
    return {f: [(i, b) for i, b, _ in rows] for f, rows in tracks.items()}, sorted(set(frames)), tracks


def write_mot(path: str | Path, tracks_with_conf: Mapping[int, list]) -> int:
    n = 0
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        for f in sorted(tracks_with_conf):
            for tid, (x, y, w, h), conf in tracks_with_conf[f]:
                fh.write(f"{f},{tid},{x:.2f},{y:.2f},{w:.2f},{h:.2f},{conf:.4f},-1,-1,-1\n")
                n += 1
    return n


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("raw", help="raw.jsonl from a finished run")
    ap.add_argument("-o", "--out", required=True, help="MOT txt to write")
    ap.add_argument("--id", choices=("person", "track"), default="person")
    ap.add_argument("--frame-step", type=int, default=None)
    ap.add_argument("--fps", type=float, default=30.0)
    args = ap.parse_args(argv)
    records = read_jsonl(args.raw)
    step = args.frame_step or frame_step(records, args.fps)
    _, frames, rows = to_mot(records, args.id, step)
    n = write_mot(args.out, rows)
    print(f"{n} boxes over {len(frames)} analysed frames (source frame = frame_id x {step} + 1) "
          f"-> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
