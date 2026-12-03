"""Sweep identity settings against a KNOWN headcount: tune on one clip, report on another.

`IdentityConfig.match_threshold` has been 0.35 since it was written -- a ballpark
figure for this embedding family, never calibrated against this project's own
footage, because there was no identity ground truth to calibrate against. There
is now: the audited clip contains 7 students and 1 teacher, confirmed by the
person who recorded it. That makes identity settings gradeable.

What is swept (every combination):

    --thresholds   IdentityConfig.match_threshold
    --gates        quality-gated identity creation: "off", or the minimum face
                   size in px a cluster's best face needs to found an identity
                   (IdentityConfig.min_face_px_to_found)
    --trackers     bytetrack, botsort (global motion compensation),
                   botsort-reid (plus appearance re-identification)

Tuning and reporting on the same clip overstates every setting, because the
winner is partly chosen for that clip's noise. So with ``--holdout`` the best
setting is picked on ``--video`` alone and then run, unchanged, on the
held-out clip; only the held-out row is a result. Without ``--holdout`` the
output is labelled as tuning numbers.

The pass gate is docs/PROJECT_PLAN.md's: ids <= target + 2, 0 duplicate frames,
<= 7% of detections without an id. A setting is chosen by, in order: passing
the gate, smallest |ids - target|, fewest unidentified, then the lowest
threshold.

It runs the expensive work ONCE per clip (detection, face embedding, and every
tracker on the same detections), holds the result in memory and re-resolves
identity per setting. Pose, expression and behaviour are skipped; none of them
influence identity. The resolver is fed exactly what tools/run/batch_session.py
feeds it -- face sizes for the quality gate and person boxes for the
double-detection check. An earlier version of this sweep passed neither, so
its numbers described a configuration the pipeline never ran.

Deliberately in memory and never on disk. backend/identity.py states that no
face embedding is written to output, and a sweep cache would quietly break that
for the sake of convenience. Only the counts are saved, to
``results/identity_sweep.json`` with ``--save``.

Reported per setting:
    ids         distinct face-verified identities passing the frame minimum
    error       ids minus the true headcount -- the number that matters
    dup frames  frames containing a repeated id, which must stay 0
    no id %     detections left unidentified, i.e. people dropped from output

Run:
    python -m tools.diagnose.sweep_identity --students 7 \\
        --video "dataset/23-08/vedio/WhatsApp Video 2026-08-23 at 10.16.09.mp4" \\
        --holdout <another clip> --holdout-students <its student count> --save
"""

from __future__ import annotations

import argparse
import itertools
import json
from collections import Counter
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
RESULTS = ROOT / "results" / "identity_sweep.json"

DEFAULT_THRESHOLDS = (0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60)
DEFAULT_GATES = ("off", "20", "35", "50")
TRACKERS = ("bytetrack", "botsort", "botsort-reid")

GATE_EXTRA_IDS = 2           # docs/PROJECT_PLAN.md: <= 10 ids for 8 people
GATE_MAX_NO_ID_PCT = 7.0


def tracker_config(name: str):
    """The TrackingConfig for one of :data:`TRACKERS`."""
    from backend.config import CONFIG

    if name == "bytetrack":
        return replace(CONFIG.tracking, tracker="bytetrack")
    if name == "botsort":
        return replace(CONFIG.tracking, tracker="botsort", with_reid=False)
    if name == "botsort-reid":
        return replace(CONFIG.tracking, tracker="botsort", with_reid=True)
    raise ValueError(f"unknown tracker {name!r}; choose from {TRACKERS}")


def identity_config(threshold: float, gate: str):
    """The IdentityConfig for one sweep cell."""
    from backend.config import CONFIG

    if gate == "off":
        return replace(CONFIG.identity, match_threshold=threshold,
                       quality_gated_creation=False)
    return replace(CONFIG.identity, match_threshold=threshold,
                   quality_gated_creation=True, min_face_px_to_found=int(gate))


def collect(video: Path, sample_rate: int, limit: int | None,
            trackers: tuple[str, ...]) -> list[dict]:
    """One expensive pass: detections, faces, and each tracker's ids per frame."""
    import cv2

    from backend.config import CONFIG
    from backend.detection import Detector
    from backend.face import FaceAnalyzer
    from backend.tracking import PersonTracker

    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise SystemExit(f"Could not open video: {video}")

    frames: list[dict] = []
    detector = Detector(CONFIG.detection)
    live = {name: PersonTracker(tracker_config(name)) for name in trackers}
    index = 0
    with FaceAnalyzer(CONFIG.face) as faces:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if index % sample_rate == 0:
                persons, _objects = detector.detect(frame)
                boxes = [p.bbox for p in persons]
                results = faces.analyze(frame, boxes)
                frames.append({
                    "frame_id": index,
                    "track_ids": {n: t.update(persons, frame) for n, t in live.items()},
                    "embeddings": [r.embedding for r in results],
                    "scores": [r.score for r in results],
                    "sizes": [None if r.face_bbox is None
                              else int(min(r.face_bbox[2], r.face_bbox[3]))
                              for r in results],
                    "boxes": boxes,
                })
                if len(frames) % 25 == 0:
                    print(f"  ...{len(frames)} frames collected", flush=True)
                if limit and len(frames) >= limit:
                    break
            index += 1
    cap.release()
    total = sum(len(f["boxes"]) for f in frames)
    print(f"collected {len(frames)} frames, {total} person detections from {video.name} "
          f"(sample_rate={sample_rate}, trackers={', '.join(trackers)})\n")
    return frames


def evaluate(frames: list[dict], cfg, min_frames: int, tracker: str = "bytetrack") -> dict:
    """Re-resolve identity under ``cfg`` with one tracker's ids, and grade it.

    ``frames`` are as :func:`collect` returns them; ``track_ids`` may also be a
    plain list (one tracker), which is what the unit tests pass.
    """
    from backend.identity import TwoPassIdentityResolver

    resolver = TwoPassIdentityResolver(cfg)
    keyed = []
    for f in frames:
        tids = f["track_ids"][tracker] if isinstance(f["track_ids"], dict) else f["track_ids"]
        keys = resolver.keys_for(tids, f["embeddings"], f["scores"])
        resolver.observe(keys, f["embeddings"], f["scores"], f.get("sizes"),
                         person_boxes=f.get("boxes"))
        keyed.append(keys)
    mapping = resolver.finalise()

    seen = Counter()
    dup_frames = 0
    unidentified = total = 0
    for keys in keyed:
        here = Counter()
        for key in keys:
            total += 1
            pid = mapping.get(key) if key is not None else None
            if pid is None:
                unidentified += 1
                continue
            here[pid] += 1
            seen[pid] += 1
        if any(n > 1 for pid, n in here.items() if pid > 0):
            dup_frames += 1

    ids = [p for p, n in seen.items() if p > 0 and n >= min_frames]
    return {
        "ids": len(ids),
        "dup_frames": dup_frames,
        "unidentified_pct": round(100 * unidentified / total, 2) if total else 0.0,
        "id_list": sorted(ids),
    }


def passes(row: dict, target: int) -> bool:
    return (row["ids"] <= target + GATE_EXTRA_IDS and row["dup_frames"] == 0
            and row["unidentified_pct"] <= GATE_MAX_NO_ID_PCT)


def rank_key(row: dict, target: int):
    """Sort key: passing first, then closest to the headcount, fewest dropped."""
    return (not passes(row, target), abs(row["ids"] - target),
            row["unidentified_pct"], row["threshold"])


def sweep(frames: list[dict], target: int, thresholds, gates, trackers,
          min_frames: int) -> list[dict]:
    rows = []
    for tracker, gate, thresh in itertools.product(trackers, gates, thresholds):
        r = evaluate(frames, identity_config(thresh, gate), min_frames, tracker)
        rows.append({"tracker": tracker, "gate": gate, "threshold": thresh,
                     **{k: v for k, v in r.items() if k != "id_list"},
                     "error": r["ids"] - target})
    for r in rows:
        r["passes"] = passes(r, target)
    return rows


def _print(rows: list[dict], title: str) -> None:
    print(title)
    print(f"{'tracker':>13}{'gate':>6}{'thresh':>8}{'ids':>5}{'error':>7}"
          f"{'dup':>5}{'no id %':>9}  gate")
    for r in rows:
        print(f"{r['tracker']:>13}{r['gate']:>6}{r['threshold']:>8.2f}{r['ids']:>5}"
              f"{r['error']:>+7}{r['dup_frames']:>5}{r['unidentified_pct']:>9.1f}  "
              f"{'PASS' if r['passes'] else '-'}")
    print()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--video",
        default="dataset/23-08/vedio/WhatsApp Video 2026-08-23 at 10.16.09.mp4",
        help="Clip to TUNE on.")
    parser.add_argument("--students", type=int, required=True,
                        help="True student count for --video, excluding the instructor.")
    parser.add_argument("--instructors", type=int, default=1,
                        help="True instructor count; added to --students for the "
                             "target, since identity resolution has no notion of role.")
    parser.add_argument("--holdout", default=None, help="Clip to REPORT on.")
    parser.add_argument("--holdout-students", type=int, default=None)
    parser.add_argument("--holdout-instructors", type=int, default=1)
    parser.add_argument("--sample-rate", type=int, default=30)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--thresholds", default=",".join(str(t) for t in DEFAULT_THRESHOLDS))
    parser.add_argument("--gates", default=",".join(DEFAULT_GATES))
    parser.add_argument("--trackers", default="bytetrack,botsort")
    parser.add_argument("--save", action="store_true",
                        help=f"write the counts to {RESULTS.relative_to(ROOT)}")
    args = parser.parse_args(argv)

    from backend.config import CONFIG

    if args.holdout and args.holdout_students is None:
        parser.error("--holdout needs --holdout-students")
    thresholds = tuple(float(t) for t in args.thresholds.split(","))
    gates = tuple(g.strip() for g in args.gates.split(","))
    trackers = tuple(t.strip() for t in args.trackers.split(","))
    for t in trackers:
        tracker_config(t)
    min_frames = CONFIG.profile.min_frames_for_profile

    target = args.students + args.instructors
    frames = collect(Path(args.video), args.sample_rate, args.limit, trackers)
    rows = sweep(frames, target, thresholds, gates, trackers, min_frames)
    rows.sort(key=lambda r: rank_key(r, target))
    _print(rows, f"TUNING on {Path(args.video).name}: target {target} people "
                 f"({args.students} students + {args.instructors} instructor). "
                 "These numbers are chosen on this clip and are not a result.")
    best = rows[0]
    print(f"chosen: {best['tracker']}, gate {best['gate']}, threshold "
          f"{best['threshold']:.2f} -> {best['ids']} ids for {target} people"
          f"{'' if best['passes'] else '  (no setting passes the gate)'}\n")
    if any(r["dup_frames"] for r in rows):
        print("NOTE: a non-zero dup column means the co-occurrence constraint is "
              "not holding -- that is a bug, not a tuning choice.\n")

    held = None
    if args.holdout:
        h_target = args.holdout_students + args.holdout_instructors
        h_frames = collect(Path(args.holdout), args.sample_rate, args.limit, (best["tracker"],))
        default = sweep(h_frames, h_target, (CONFIG.identity.match_threshold,),
                        ("off",), (best["tracker"],), min_frames)[0]
        chosen = sweep(h_frames, h_target, (best["threshold"],), (best["gate"],),
                       (best["tracker"],), min_frames)[0]
        held = {"video": Path(args.holdout).name, "target": h_target,
                "default": default, "chosen": chosen}
        _print([default, chosen],
               f"HELD OUT {Path(args.holdout).name}: target {h_target}. First row: "
               "shipped defaults without the gate; second: the setting chosen above.")

    if args.save:
        RESULTS.write_text(json.dumps({
            "_about": "Identity settings tuned on one clip and, where given, reported "
                      "on a held-out clip. Written by tools/diagnose/sweep_identity.py.",
            "date": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
            "sample_rate": args.sample_rate,
            "tune": {"video": Path(args.video).name, "target": target,
                     "chosen": best, "rows": rows},
            "holdout": held,
        }, indent=2) + "\n", encoding="utf-8")
        print(f"saved -> {RESULTS.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
