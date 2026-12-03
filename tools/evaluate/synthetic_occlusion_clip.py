"""Build a test clip with exact tracking ground truth, from a photo pip already installed.

No classroom footage is needed. The photo is InsightFace's bundled test image
``t1.jpg`` (six people round a table), which ships inside the ``insightface``
package this project already depends on. A 1280x720 window pans and zooms
over it for 40 seconds at 30 fps, and from 15 s to 22 s person 4 is hidden
behind a patch of the room's own wall -- the way a teacher standing near the
camera hides a student.

Because the camera motion is generated, every person's box is known in every
frame, so ``gt/gt.txt`` is exact rather than hand-drawn. The six still-image
boxes below came from the pipeline's own person detector and were checked by
eye: one box per person, no misses. A person is written only while at least
half of their box is in view and they are not hidden.

What it tests: that one person stays one id across a pan, a zoom and a
7-second occlusion, and that the occlusion is not mistaken for a change of
room. Measured with tools/evaluate/eval_tracking.py (results/tracking.json):

    before the fixes of 2026-12-03   11 ids for 6 people, IDF1 0.527, HOTA 0.535
    after                             6 ids for 6 people, IDF1 0.980, HOTA 0.864

It does not test what a real classroom adds -- small faces, real people
moving, lighting -- which is why the ground-truth slot for a real annotated
clip (dataset/mot/README.md) stays open.

Run:
    python -m tools.evaluate.synthetic_occlusion_clip --out dataset/mot/synthetic_table6
    python -m tools.run.batch_session --dir dataset/mot/synthetic_table6/video \\
        --out outputs/synthetic_table6 --sample-rate 5 --no-db
    python -m tools.evaluate.eval_tracking --gt dataset/mot/synthetic_table6/gt/gt.txt \\
        --run outputs/synthetic_table6 --label synthetic_table6
"""

from __future__ import annotations

import argparse
from pathlib import Path

#: Person boxes on t1.jpg as (x1, y1, x2, y2), left to right.
STILL_BOXES = {
    1: (1, 244, 310, 721),
    2: (257, 105, 474, 545),
    3: (337, 217, 697, 648),
    4: (654, 278, 986, 661),
    5: (871, 14, 1276, 469),
    6: (980, 244, 1278, 671),
}
WALL = (slice(0, 190), slice(470, 590))     # plain wall, used as the occluder
OUT_W, OUT_H, FPS, SECONDS = 1280, 720, 30, 40
OCCLUDED_ID, OCCLUDED_FROM_S, OCCLUDED_TO_S = 4, 15, 22


def bundled_photo():
    import cv2
    import insightface

    path = Path(insightface.__file__).parent / "data" / "images" / "t1.jpg"
    img = cv2.imread(str(path))
    if img is None:
        raise SystemExit(f"InsightFace's test image was not found at {path}")
    return img


def window(t: float, w: int, h: int) -> tuple[float, float, float]:
    """(x0, y0, scale) of the camera window at time t in [0, 1]."""
    import math

    ww = 1280 - 240 * math.sin(math.pi * t)          # zoom in and back out
    wh = ww * OUT_H / OUT_W
    x0 = (w - ww) * (0.5 + 0.5 * math.sin(2 * math.pi * t - math.pi / 2))  # pan
    y0 = (h - wh) * 0.5
    return x0, y0, OUT_W / ww


def build(out: Path) -> tuple[Path, Path, int]:
    import cv2
    import numpy as np

    img = bundled_photo()
    h, w = img.shape[:2]
    (out / "video").mkdir(parents=True, exist_ok=True)
    (out / "gt").mkdir(parents=True, exist_ok=True)
    video, gt_path = out / "video" / "synthetic_table6.mp4", out / "gt" / "gt.txt"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (OUT_W, OUT_H))
    n = FPS * SECONDS
    rows = 0
    with gt_path.open("w", encoding="utf-8", newline="\n") as gt:
        for f in range(n):
            x0, y0, s = window(f / (n - 1), w, h)
            m = np.float32([[s, 0, -x0 * s], [0, s, -y0 * s]])
            frame = cv2.warpAffine(img, m, (OUT_W, OUT_H), flags=cv2.INTER_LINEAR,
                                   borderMode=cv2.BORDER_REPLICATE)
            hidden = OCCLUDED_FROM_S * FPS <= f < OCCLUDED_TO_S * FPS
            for pid, (x1, y1, x2, y2) in STILL_BOXES.items():
                bx1, by1, bx2, by2 = (x1 - x0) * s, (y1 - y0) * s, (x2 - x0) * s, (y2 - y0) * s
                if pid == OCCLUDED_ID and hidden:
                    ox1, oy1 = max(0, int(bx1) - 10), max(0, int(by1) - 10)
                    ox2, oy2 = min(OUT_W, int(bx2) + 10), min(OUT_H, int(by2) + 10)
                    if ox2 > ox1 and oy2 > oy1:
                        frame[oy1:oy2, ox1:ox2] = cv2.resize(img[WALL], (ox2 - ox1, oy2 - oy1))
                    continue
                cx1, cy1, cx2, cy2 = max(0, bx1), max(0, by1), min(OUT_W, bx2), min(OUT_H, by2)
                if (cx2 - cx1) * (cy2 - cy1) < 0.5 * (bx2 - bx1) * (by2 - by1):
                    continue
                gt.write(f"{f + 1},{pid},{cx1:.1f},{cy1:.1f},{cx2 - cx1:.1f},"
                         f"{cy2 - cy1:.1f},1,1,1\n")
                rows += 1
            writer.write(frame)
    writer.release()
    return video, gt_path, rows


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", default="dataset/mot/synthetic_table6")
    args = ap.parse_args(argv)
    video, gt, rows = build(Path(args.out))
    print(f"{video}\n{gt} ({rows} boxes, 6 people, person {OCCLUDED_ID} hidden "
          f"{OCCLUDED_FROM_S}-{OCCLUDED_TO_S} s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
