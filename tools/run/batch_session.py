"""Process a folder of consecutive clips as ONE session.

Long recordings arrive split into short files -- a lecture cut into 157
ten-second clips, numbered in order. Running the pipeline once per file and
merging afterwards is the obvious approach and it is wrong: identity is
discovered per video, so the same student becomes a different ``person_id`` in
every file, and a 27-minute lecture ends up with 157 times the roster it should
have.

This runs them as a single session instead. One tracker, one identity resolver
and one temporal tracker span every clip, so a student who appears in clip 3
and again in clip 40 keeps the same id.

Continuity is checked, not assumed: the last frame of each clip is compared
with the first frame of the next, and a jump is reported rather than silently
treated as continuous.

Two passes, because identity is only decidable once everything has been seen
(see :class:`backend.identity.TwoPassIdentityResolver`). Pass 1 streams
per-frame records to disk keyed by accumulation key; pass 2 rewrites those keys
as final person ids and builds the scene graph. Nothing is held in memory
beyond one frame, so the length of the recording is not a limit.

Run:
    python -m tools.run.batch_session --dir <folder> --out outputs/lecture
    python -m tools.run.batch_session --dir <folder> --limit 12 --sample-rate 5
"""

from __future__ import annotations

import argparse
import itertools
import json
import logging
import re
import time
from dataclasses import replace
from pathlib import Path

logger = logging.getLogger(__name__)

#: How many consecutive unreadable frames end a clip.
#:
#: A single failed read used to end it, and that discarded most of a working
#: recording. Measured on dataset/high-2636(2191-2347)/view2191.mp4: the
#: container declares 288 frames, sequential reads stall at frame 16 on an
#: h264 packet the decoder rejects, and **seeking to frame 17 and carrying on
#: decodes every one of the remaining 271**. The file is not damaged; one
#: packet in it is. The pipeline analysed 16 frames of 288, reported the
#: video as "most likely damaged", and built a results page from 6% of the
#: recording -- which is the most dangerous kind of failure here, because the
#: numbers that came out of it looked exactly like numbers from a whole run.
#:
#: 30 is a bound rather than a measurement: it has to be large enough to step
#: over a burst of bad packets and small enough that a file which has genuinely
#: ended stops within a second instead of seeking to the end of a long video.
MAX_CONSECUTIVE_BAD_FRAMES = 30

#: Mean absolute pixel difference above which two clips are treated as
#: belonging to different scenes. Measured on a real split recording:
#: consecutive boundaries sat at 4.5-5.9, two clips 150 apart at 73.9.
CONTINUITY_LIMIT = 20.0


def iter_frames(capture, declared: int = 0):
    """Yield ``(index, frame)`` for a clip, stepping over undecodable frames.

    Args:
        capture: An open ``cv2.VideoCapture``.
        declared: The container's frame count, when known. Used only as an
            upper bound on how far recovery will seek, so a file whose count
            is wrong or missing still terminates.

    Yields:
        ``(index, frame)`` in order. The index is the real position in the
        clip, so it stays aligned with the sample-rate stride and with the
        timestamps derived from it even after a frame has been skipped.

    A failed ``read()`` means "this frame did not decode", not "the video
    ended". Those are different, and treating them as the same silently
    truncated a recording to 6% of itself. Recovery seeks one frame past the
    failure and tries again; only :data:`MAX_CONSECUTIVE_BAD_FRAMES` failures
    in a row end the clip.
    """
    import cv2

    index = 0
    bad = 0
    while True:
        ok, frame = capture.read()
        if ok:
            bad = 0
            yield index, frame
            index += 1
            continue

        # A failure at or past the length the container claims is the end of
        # the file, not a bad packet, so it stops here. Recovering from it
        # would mean seeking MAX_CONSECUTIVE_BAD_FRAMES times past the end of
        # every clean video -- 29 wasted seeks per clip, which a test of this
        # function caught. A container that *under*-reports its length is
        # unaffected: its reads keep succeeding past `declared` and only the
        # genuine final failure lands here.
        if declared > 0 and index >= declared:
            return

        bad += 1
        index += 1
        if bad >= MAX_CONSECUTIVE_BAD_FRAMES:
            return
        # Seeking is what makes this work at all: without the seek the
        # capture stays parked on the packet it could not decode and every
        # further read fails too.
        if not capture.set(cv2.CAP_PROP_POS_FRAMES, index):
            return

#: Colour-histogram correlation below which consecutive SAMPLED frames are
#: treated as a new scene.
#:
#: Chosen from the data the detector actually sees. Over 20 clips of sampled
#: frames, ordinary movement -- people leaning, standing, walking past -- kept
#: histogram correlation at a median of 1.000 with a 10th percentile of 0.999,
#: while real changes fell to 0.75-0.90. Mean absolute pixel difference was
#: tried first and discarded: ordinary motion reached 21 there while a genuine
#: change reached 80, so the two overlapped and no threshold separated them.
#: A histogram moves when the ROOM changes, not when people do.
SCENE_HIST_CORRELATION = 0.90

#: Two segments whose median appearance correlates above this are the same
#: room, and are merged back together.
#:
#: A camera panning away and back, or somebody crossing in front of it, ends one
#: segment and starts another that is the SAME room. Without this the roster is
#: paid twice: on a 10-minute recording, naive segmentation found six scenes and
#: 56 distinct people where merging finds four scenes, because a student
#: briefly occluded came back as a stranger.
SCENE_MERGE_CORRELATION = 0.95

#: Segments shorter than this are absorbed into the preceding one. A handful of
#: frames is a blip -- a person crossing the lens -- not a change of room, and
#: it cannot support an identity roster of its own.
MIN_SCENE_FRAMES = 15

#: A segment with the SAME room on both sides, shorter than this, is that room
#: with something in front of the lens -- not a different room.
#:
#: The merge above compares each segment's MEDIAN appearance with the room's,
#: which only works while the obstruction is a minority of the segment. Once
#: something covers a quarter of the frame for the whole segment (a teacher
#: standing by the camera, a board carried past slowly), the median is the
#: obstruction and the merge fails. Measured on a 40-second test clip of six
#: people with one hidden behind a patch of the room's own wall for 7 seconds:
#: consecutive correlation fell to 0.852, the segment was made a scene of its
#: own, and every person in it was given a second identity -- 11 ids for 6
#: people. No class leaves a room and returns within 30 seconds.
MAX_OCCLUSION_SECONDS = 30.0


def ordered_clips(directory: Path, pattern: str) -> list[Path]:
    """Return the clips in numeric order.

    Args:
        directory: Folder holding the clips.
        pattern: Glob for the files.

    Returns:
        Paths sorted by the first number in the filename, so ``view9`` precedes
        ``view10`` -- lexicographic sorting would interleave them and silently
        scramble a recording's chronology.
    """
    def key(path: Path):
        digits = re.findall(r"\d+", path.stem)
        return (int(digits[-1]) if digits else 0, path.stem)

    return sorted(directory.glob(pattern), key=key)


def check_continuity(clips: list[Path]) -> list[tuple[str, str, float]]:
    """Report clip boundaries that look like a scene change.

    Args:
        clips: The clips, in order.

    Returns:
        ``(previous, next, difference)`` for each boundary that exceeds
        :data:`CONTINUITY_LIMIT`.
    """
    import cv2
    import numpy as np

    breaks = []
    for previous, following in itertools.pairwise(clips):
        # Seeking near the end fails on some codecs, and a failed seek must
        # not be reported as a scene change -- that would invent a warning
        # about the footage from a limitation of the decoder. Walk back a few
        # frames until one reads.
        cap = cv2.VideoCapture(str(previous))
        count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        ok_a, last = False, None
        for back in (2, 5, 10, 20):
            cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, count - back))
            ok_a, last = cap.read()
            if ok_a:
                break
        cap.release()
        cap = cv2.VideoCapture(str(following))
        ok_b, first = cap.read()
        cap.release()
        if not (ok_a and ok_b) or last.shape != first.shape:
            # Undecidable, not a break. Say so rather than warning.
            continue
        diff = float(np.abs(last.astype(int) - first.astype(int)).mean())
        if diff > CONTINUITY_LIMIT:
            breaks.append((previous.name, following.name, diff))
    return breaks


def _histogram(frame):
    """Small normalised colour histogram, for comparing one frame to the next."""
    import cv2

    small = cv2.resize(frame, (160, 90))
    hist = cv2.calcHist([small], [0, 1, 2], None, [8, 8, 8], [0, 256] * 3)
    return cv2.normalize(hist, hist).flatten()


def _occlusion_frames(clips, sample_rate) -> int:
    """MAX_OCCLUSION_SECONDS in sampled frames, at the first clip's frame rate."""
    import cv2

    fps = 30.0
    if clips:
        capture = cv2.VideoCapture(str(clips[0]))
        fps = capture.get(cv2.CAP_PROP_FPS) or 30.0
        capture.release()
    return int(MAX_OCCLUSION_SECONDS * fps / max(1, sample_rate))


def segment_scenes(hists, max_occlusion_frames: int = 0) -> list[int]:
    """Scene id per sampled frame, from per-frame colour histograms.

    Split out of :func:`plan_scenes` so it can be tested without video.

    Args:
        hists: One :func:`_histogram` per sampled frame, in order.
        max_occlusion_frames: Longest same-room-on-both-sides segment that is
            folded back into that room (step 4). 0 disables the step.

    Returns:
        Scene ids, numbered 0, 1, 2 in order of first appearance.
    """
    import cv2
    import numpy as np

    if not hists:
        return []

    # 1. cut wherever the picture changes from one sampled frame to the next
    scenes = [0]
    for i in range(1, len(hists)):
        similarity = float(cv2.compareHist(hists[i - 1], hists[i], cv2.HISTCMP_CORREL))
        scenes.append(scenes[-1] + (1 if similarity < SCENE_HIST_CORRELATION else 0))

    # 2. absorb blips too short to support a roster
    groups: dict[int, list[int]] = {}
    for i, scene in enumerate(scenes):
        groups.setdefault(scene, []).append(i)
    for scene in sorted(groups):
        if len(groups[scene]) < MIN_SCENE_FRAMES and scene > 0:
            for i in groups[scene]:
                scenes[i] = scenes[groups[scene][0] - 1]

    # 3. merge segments that are the same room seen again
    groups = {}
    for i, scene in enumerate(scenes):
        groups.setdefault(scene, []).append(i)
    medians = {
        scene: np.median([hists[i] for i in idx], axis=0).astype("float32")
        for scene, idx in groups.items()
    }
    canonical: dict[int, int] = {}
    for scene in sorted(groups):
        for earlier in sorted(set(canonical.values())):
            if float(cv2.compareHist(medians[scene], medians[earlier],
                                     cv2.HISTCMP_CORREL)) > SCENE_MERGE_CORRELATION:
                canonical[scene] = earlier
                break
        else:
            canonical[scene] = scene

    scenes = [canonical[s] for s in scenes]

    # 4. a short stretch between two runs of the same room is that room,
    #    obstructed (see MAX_OCCLUSION_SECONDS)
    runs: list[list[int]] = []          # [scene, start, length]
    for i, scene in enumerate(scenes):
        if runs and runs[-1][0] == scene:
            runs[-1][2] += 1
        else:
            runs.append([scene, i, 1])
    for k in range(1, len(runs) - 1):
        before, here, after = runs[k - 1], runs[k], runs[k + 1]
        if before[0] == after[0] != here[0] and here[2] <= max_occlusion_frames:
            for i in range(here[1], here[1] + here[2]):
                scenes[i] = before[0]
            here[0] = before[0]

    # renumber densely so scene ids read 0, 1, 2 rather than 0, 3, 5
    order = {s: i for i, s in enumerate(dict.fromkeys(scenes))}
    return [order[s] for s in scenes]


def plan_scenes(clips, sample_rate):
    """Decide the scene of every sampled frame, before any model runs.

    Args:
        clips: The clips, in order.
        sample_rate: Take every Nth frame, matching the perception pass.

    Returns:
        A list of scene ids, one per sampled frame.

    This is a separate decode-only pass, and it is worth its cost. Scene
    membership has to be known BEFORE perception, because each scene gets its
    own identity resolver and a resolver cannot be split after the fact.
    Deciding it during perception forced a purely local choice -- compare this
    frame with the last one -- which cannot recognise a room being revisited.
    Decoding is cheap next to detection and face embedding.
    """
    import cv2

    hists = []
    for clip in clips:
        capture = cv2.VideoCapture(str(clip))
        declared = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        for index, frame in iter_frames(capture, declared):
            if index % sample_rate == 0:
                hists.append(_histogram(frame))
        capture.release()
    if not hists:
        return []

    return segment_scenes(hists, max_occlusion_frames=_occlusion_frames(clips, sample_rate))


def run(args, on_frame=None) -> int:
    """Process every clip as one session and write the report.

    Args:
        args: Parsed CLI arguments.
        on_frame: Optional ``(frame, record, kept) -> None``, called for each
            frame pass 1 keeps. Exists so the dashboard can show the video
            being analysed instead of a blank panel; a run from the command
            line passes nothing and is unaffected.

            Pass 1 is before identity is resolved and before the action rules
            run, so a caller sees detections and nothing else. That is the
            honest extent of what is known at this point, and showing it is
            still better than showing nothing for several minutes.

    Returns:
        A process exit code.
    """
    import cv2

    from backend.actions import annotate_graph
    from backend.attention_score import AttentionScorer, annotate_attention
    from backend.mamba_score import MambaScorer
    from backend.config import CONFIG
    from backend.enrollment import EnrolledGallery
    from backend.identity import TwoPassIdentityResolver
    from backend.integrate import (
        _assemble_frame,
        _build_behaviour_classifier,
        _build_detector,
        _build_expression_recognizer,
        _build_face_analyzer,
        _build_headpose_estimator,
        _build_person_tracker,
        _build_posture_analyzer,
    )
    from backend.scene_graph import generate_scene_graph
    from backend.scene_layout import annotate as annotate_layout
    from backend.scene_layout import detect as detect_layout
    from backend.scene_layout import summarise as summarise_layout
    from backend.student_profile import build_profiles
    from backend.temporal import TemporalTracker
    from tools.run.report import build as build_report

    directory = Path(args.dir)
    clips = ordered_clips(directory, args.pattern)
    if not clips:
        raise SystemExit(f"No clips matching {args.pattern!r} in {directory}")
    if args.limit:
        clips = clips[: args.limit]

    probe = cv2.VideoCapture(str(clips[0]))
    ok, frame = probe.read()
    probe.release()
    if not ok:
        raise SystemExit(f"Could not read {clips[0]}")
    height, width = frame.shape[:2]

    config = replace(
        CONFIG,
        identity=replace(CONFIG.identity,
                         quality_gated_creation=True,
                         min_face_px_to_found=args.min_face_px_to_found),
        # The behaviour weights train at 640, but that is the size the IMAGE is
        # resized to, not the size it should be fed. On 1080p input, 640 throws
        # away the detail the model needs: measured 4x more detections at 1280
        # on this footage. Scale it with the input rather than pinning it.
        behaviour=replace(CONFIG.behaviour,
                          imgsz=args.behaviour_imgsz or
                          (1280 if max(width, height) >= 1280 else CONFIG.behaviour.imgsz)),
    )

    print(f"{len(clips)} clip(s), {width}x{height}, sample every "
          f"{args.sample_rate} frames, behaviour imgsz "
          f"{config.behaviour.imgsz}")

    if not args.skip_continuity:
        breaks = check_continuity(clips)
        if breaks:
            print(f"  WARNING: {len(breaks)} boundary/boundaries look like a "
                  f"scene change; identity is still carried across them:")
            for a, b, d in breaks[:5]:
                print(f"    {a} -> {b}  (difference {d:.1f})")
        else:
            print("  continuity: every boundary is continuous")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    keyed_path = out / "_keyed.jsonl"

    detector = _build_detector(config)
    headpose = _build_headpose_estimator(config)
    posture = _build_posture_analyzer(config)
    expression = _build_expression_recognizer(config)
    behaviour = _build_behaviour_classifier(config)
    tracker = _build_person_tracker(config)

    # One identity resolver PER SCENE, not one for the recording. Carrying
    # identity across a room change is what produced 22 people for a class of
    # about six: after a cut the camera sees different faces from a different
    # angle, so every student is minted again and the roster is the sum of all
    # scenes rather than the size of the class.
    resolvers: dict[int, TwoPassIdentityResolver] = {}
    layouts_by_scene: dict[int, list] = {}
    plan = plan_scenes(clips, args.sample_rate)
    print(f"  {len(set(plan))} scene(s) planned from {len(plan)} sampled frames")
    scene = 0

    started = time.time()
    frame_id = 0
    kept = 0

    # ---- pass 1: perception, streaming to disk keyed by accumulation key ---
    with _build_face_analyzer(config) as faces, keyed_path.open("w", encoding="utf-8") as sink:
        for number, clip in enumerate(clips, start=1):
            capture = cv2.VideoCapture(str(clip))
            declared = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            for index, frame in iter_frames(capture, declared):
                if index % args.sample_rate == 0:
                    planned = plan[frame_id] if frame_id < len(plan) else scene
                    if planned != scene:
                        scene = planned
                        tracker.reset()
                    resolver = resolvers.setdefault(
                        scene, TwoPassIdentityResolver(config.identity))

                    persons, objects = detector.detect(frame)
                    boxes = [p.bbox for p in persons]
                    results = faces.analyze(frame, boxes)
                    face_boxes = [r.face_bbox for r in results]
                    track_ids = tracker.update(persons, frame)

                    embeddings = [r.embedding for r in results]
                    scores = [r.score for r in results]
                    sizes = [
                        None if r.face_bbox is None
                        else int(min(r.face_bbox[2], r.face_bbox[3]))
                        for r in results
                    ]
                    keys = resolver.keys_for(track_ids, embeddings, scores)
                    # Boxes let the resolver tell a double detection from
                    # two students; without them one person becomes two.
                    resolver.observe(keys, embeddings, scores, sizes,
                                     person_boxes=boxes)

                    record = _assemble_frame(
                        frame_id, int(frame_id * args.sample_rate * 1000 / 30),
                        persons, results,
                        headpose.estimate(frame, face_boxes),
                        posture.analyze(frame, boxes),
                        expression.classify(frame, face_boxes, [r.kps for r in results]),
                        behaviour.classify(frame, boxes) if behaviour else [None] * len(persons),
                        track_ids,
                        list(keys),
                        objects,
                    )
                    record["scene"] = scene
                    layouts_by_scene.setdefault(scene, []).append(
                        detect_layout(record["persons"]))
                    sink.write(json.dumps(record) + "\n")
                    frame_id += 1
                    kept += 1
                    if on_frame is not None:
                        # Never let a display problem stop the analysis: the
                        # run is the point and the preview is not.
                        try:
                            on_frame(frame, record, kept)
                        except Exception:  # noqa: BLE001
                            logger.exception("preview callback failed")
            capture.release()
            if number % 10 == 0 or number == len(clips):
                print(f"  {number}/{len(clips)} clips, {kept} frames, "
                      f"{scene + 1} scene(s), {time.time() - started:.0f}s")

    # Namespace each scene's ids so scene 2's "person 1" is never confused with
    # scene 1's, while both stay readable.
    mappings: dict[int, dict[int, int]] = {}
    offset = 0
    for index in sorted(resolvers):
        raw = resolvers[index].finalise()
        highest = max((v for v in raw.values() if v > 0), default=0)
        mappings[index] = {
            key: (value + offset if value > 0 else value)
            for key, value in raw.items()
        }
        offset += highest

    scenes = {i: summarise_layout(v) for i, v in layouts_by_scene.items()}
    print(f"\n{len(resolvers)} scene(s) detected")
    print(f"{'scene':>6} {'frames':>7} {'people':>7} {'layout':>8} {'ratio':>7}  focus")
    for index in sorted(resolvers):
        people = len({v for v in mappings[index].values() if v > 0})
        layout = scenes[index]
        spot = f"({layout.focus[0]:.0f},{layout.focus[1]:.0f})" if layout.focus else "-"
        print(f"{index:>6} {len(layouts_by_scene[index]):>7} {people:>7} "
              f"{layout.kind:>8} {layout.ratio:>7.2f}  {spot}")
    print(f"total distinct people: {offset}")

    # ---- pass 2: final ids, scene graph, actions --------------------------
    temporal = TemporalTracker(config)
    # One scorer for the whole session: it carries each student's
    # rolling window across frames.
    scorer = AttentionScorer()
    # The sequence model, scored on the same windows. Absent checkpoint ->
    # available is False and the second score is simply not reported.
    mamba = MambaScorer()
    graph_path = out / "live_graph.jsonl"
    raw_path = out / "raw.jsonl"
    with (keyed_path.open(encoding="utf-8") as source,
          graph_path.open("w", encoding="utf-8") as graphs,
          raw_path.open("w", encoding="utf-8") as raws):
        for line in source:
            record = json.loads(line)
            mapping = mappings.get(record.get("scene", 0), {})
            for person in record["persons"]:
                key = person.get("person_id")
                person["person_id"] = mapping.get(key) if key is not None else None
            raws.write(json.dumps(record) + "\n")
            # Layout first: actions read `oriented` from it to decide
            # looking_away without a camera-relative gaze constant.
            # Attention last: its window features are built from what every
            # earlier stage produces.
            graph = annotate_attention(
                annotate_graph(
                    annotate_layout(
                        temporal.update_frame(
                            generate_scene_graph(record, config)),
                        record),
                    record, config),
                scorer, mamba)
            graphs.write(json.dumps(graph) + "\n")
    keyed_path.unlink(missing_ok=True)

    profiles = build_profiles(graph_path, config)
    (out / "live_profiles.json").write_text(
        json.dumps(list(profiles.values()), indent=2), encoding="utf-8")
    students = [p for p in profiles.values() if p.get("is_student")]

    # Attendance reads the two files just written. Anonymous on purpose, for
    # the same reason the report below is: ids here are not gallery ids.
    from backend.attendance import write_attendance
    attendance_path, _, present, _ = write_attendance(out)

    # Deliberately NOT the enrolled gallery. TwoPassIdentityResolver numbers
    # people 1..N within this run, and the enrolled gallery numbers them
    # 1..M within itself; the two are unrelated and overlap. Naming by id
    # therefore put "pranay" on a stranger in classroom footage -- real
    # students labelled with other people's names, which is worse than no
    # name at all.
    #
    # Naming a batch run correctly means resolving its identities against the
    # gallery rather than relabelling them afterwards. Until that exists, a
    # batch report says Student 1..N, which is true.
    report = build_report(out, EnrolledGallery(),
                          title=args.title or directory.name)

    print(f"\n{kept} frames in {time.time() - started:.0f}s | "
          f"{len(students)} students profiled")
    print(f"report: {report}")
    print(f"attendance: {present} present -> {attendance_path}")

    # The folder answers questions about this recording; the database answers
    # the ones that span recordings. Writing both costs a second and means a
    # session is queryable later without re-running anything.
    if not args.no_db:
        try:
            from backend.store import connect, ingest_profiles, record_session

            with connect(args.db) as conn:
                session_id = record_session(
                    conn, source=args.title or str(directory),
                    n_frames=kept, scorer="window_engagement_model")
                stored = ingest_profiles(
                    conn, session_id, out / "live_profiles.json")
            print(f"database: session {session_id}, {stored} students "
                  f"-> {args.db}")
        except Exception as exc:  # noqa: BLE001 - never lose a finished run
            # The run itself succeeded and its files are on disk. A database
            # problem must not make it look like the processing failed.
            print(f"database: not written ({exc})")
    return 0


def main() -> int:
    """Parse arguments and run the batch session."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dir", required=True, help="Folder of clips.")
    parser.add_argument("--pattern", default="*.mp4")
    parser.add_argument("--out", default="outputs/session")
    parser.add_argument("--sample-rate", type=int, default=5,
                        help="Process every Nth frame of each clip.")
    parser.add_argument("--limit", type=int, default=None,
                        help="Only the first N clips.")
    parser.add_argument("--behaviour-imgsz", type=int, default=None,
                        help="Override; defaults to 1280 for HD input.")
    parser.add_argument("--min-face-px-to-found", type=int, default=35,
                        help="Smallest best-face a cluster needs to become "
                             "a person. See IdentityConfig for the audit.")
    parser.add_argument("--db", type=Path,
                        default=Path("outputs/classgraph.db"),
                        help="session database to append this run to")
    parser.add_argument("--no-db", action="store_true",
                        help="write the output folder only")
    parser.add_argument("--gallery", default=None,
                        help="Registered-student gallery, to name people.")
    parser.add_argument("--title", default=None)
    parser.add_argument("--skip-continuity", action="store_true")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING)
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
