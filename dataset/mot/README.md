# Tracking ground truth

Hand-annotated tracks for scoring identity with
`tools/evaluate/eval_tracking.py`. One folder per clip:

```
dataset/mot/clip01/gt/gt.txt     # MOT 1.1, exported from CVAT
dataset/mot/clip01/clip.txt      # which video, which seconds, who annotated it
```

Only boxes and ids are committed, never frames or video (see `.gitignore`).

## Annotating a clip in CVAT

1. Cut 2–3 minutes from a recording **not used to tune identity settings**. Tuning
   and scoring on the same clip makes the score optimistic.
2. In CVAT (app.cvat.ai or a local install), create a task with a single label
   `person` and upload the clip.
3. Annotate in **Track** mode: one track per person for the whole clip. Keep
   the same track when someone turns away or is partly hidden. Mark the track
   **outside** only when the person has actually left the frame. The teacher is
   a person too.
4. Draw a keyframe every 10–20 frames and let CVAT interpolate between them.
   Fix it wherever the box drifts.
5. Export the task as **MOT 1.1**, then copy `gt/gt.txt` from the zip into the
   clip's folder.

## Scoring

Run the pipeline on the same clip, then score it:

```bash
python -m tools.run.batch_session --dir <folder holding only that clip> --out outputs/clip01 --sample-rate 5
python -m tools.evaluate.eval_tracking --gt dataset/mot/clip01/gt/gt.txt --run outputs/clip01 --label before
```

Change one thing, re-run, and score again under `--label after`. Both entries
then sit side by side in `results/tracking.json`.
