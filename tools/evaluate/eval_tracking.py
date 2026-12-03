"""Score a run's tracking and identity against hand-annotated MOT ground truth.

Ground truth: annotate one clip in CVAT in "Track" mode (one track per person
for the whole clip, including when they turn away), export as "MOT 1.1" and
put the ``gt/gt.txt`` from the zip at ``dataset/mot/<clip>/gt/gt.txt``. Run the
pipeline on the same clip, then:

    python -m tools.evaluate.eval_tracking \\
        --gt dataset/mot/clip01/gt/gt.txt --run outputs/clip01 --label before

Scores both the final ``person_id`` and the raw tracker ``track_id`` on the
frames the pipeline actually analysed (a skipped frame is not a miss), and
records the result under ``--label`` in ``results/tracking.json``, so a
before/after pair for the identity work sits side by side. Re-running with the
same label replaces that entry.

What to read in the output:

* ``Pred_IDs`` vs ``GT_IDs``    -- the over-split in one number.
* ``AssA`` / ``IDF1``           -- whether each person kept one id.
* ``DetA``                      -- whether people were found at all.
* ``IDSW``                      -- frame-to-frame swaps; misses merges.

Metric definitions and their checks: ``tools/evaluate/mot_metrics.py``.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

from tools.evaluate.export_mot import frame_step, read_jsonl, to_mot
from tools.evaluate.mot_metrics import evaluate, read_mot

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results" / "tracking.json"

SHOWN = ("HOTA", "DetA", "AssA", "IDF1", "MOTA", "IDSW", "Frag", "FP", "FN",
         "GT_IDs", "Pred_IDs")


def score_run(gt_path: str | Path, raw_path: str | Path, step: int | None = None,
              fps: float = 30.0) -> dict:
    """Metrics for ``person_id`` and ``track_id`` on the analysed frames."""
    gt = read_mot(gt_path)
    if not gt:
        raise ValueError(f"{gt_path} has no usable rows")
    records = read_jsonl(raw_path)
    step = step or frame_step(records, fps)
    out = {"frame_step": step}
    for kind in ("person", "track"):
        pred, frames, _ = to_mot(records, kind, step)
        scored = [f for f in frames if f <= max(gt)]
        out[kind] = evaluate(gt, pred, frames=scored)
        out["frames_scored"] = len(scored)
    out["gt_frames_annotated"] = len(gt)
    return out


def record(label: str, gt: str, run: str, metrics: dict, note: str = "",
           path: Path = RESULTS) -> dict:
    data = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    data.setdefault("_about", (
        "Tracking and identity scored against hand-annotated MOT ground truth "
        "by tools/evaluate/eval_tracking.py. 'person' is the final person_id, "
        "'track' the raw tracker id. Only analysed frames are scored."))
    runs = data.setdefault("runs", {})
    runs[label] = {"gt": gt, "run": run, "note": note,
                   "scored_at": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
                   **metrics}
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    return data


def _table(metrics: dict) -> str:
    lines = ["          " + " ".join(f"{k:>8}" for k in SHOWN)]
    for kind in ("person", "track"):
        m = metrics[kind]
        cells = [f"{m[k]:>8.3f}" if isinstance(m[k], float) else f"{m[k]:>8}" for k in SHOWN]
        lines.append(f"{kind:<9} " + " ".join(cells))
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--gt", required=True, help="MOT 1.1 gt.txt from CVAT")
    ap.add_argument("--run", required=True, help="run folder (with raw.jsonl) or a raw.jsonl")
    ap.add_argument("--label", required=True, help="e.g. before, after, bytetrack, botsort")
    ap.add_argument("--note", default="", help="what was different in this run")
    ap.add_argument("--frame-step", type=int, default=None)
    ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--no-save", action="store_true")
    args = ap.parse_args(argv)

    raw = Path(args.run)
    if raw.is_dir():
        raw = raw / "raw.jsonl"
    metrics = score_run(args.gt, raw, args.frame_step, args.fps)
    print(f"{metrics['frames_scored']} analysed frames scored "
          f"(source frame = frame_id x {metrics['frame_step']} + 1)\n")
    print(_table(metrics))
    if not args.no_save:
        record(args.label, str(args.gt), str(args.run), metrics, args.note)
        print(f"\nsaved as '{args.label}' in {RESULTS.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
