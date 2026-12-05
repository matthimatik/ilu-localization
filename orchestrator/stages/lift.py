"""3D lift: PnP-solve the 2D pose detections, sized by the ISO size/type code.

`pose` only detects corners (2D). After `identify` has decoded the size/type
code painted on each container (`22G1` = 20 ft, `42G1` / `45G1` = 40 ft), this
stage runs the pose backend's PnP once on the saved detections
(`pipeline/run.py --detections ... --types ...`, no second YOLO pass). Boxes
with a 20/40 ft code are fitted with that length; every other box keeps the
backend's 20-vs-40 guess by reprojection error. The 3D solve cannot run before
identify: identify needs the text spots that associate assigns through the 2D
pose boxes.
"""

import json
from pathlib import Path

from orchestrator.stage import StageContext
from orchestrator.stages.pose import (
    DEFAULT_TIMEOUT_S,
    backend_dir_checked,
    backend_source_files,
    pnp_args,
    pose_boxes_from_backend,
    read_backend_output,
    resolve_image,
    run_backend,
)
from orchestrator.stages.util import load_model
from schemas.identification import IdentifiedILUs
from schemas.image import ImageRef
from schemas.vision import LiftNote, LiftNotes, PoseBox, PoseBoxes

# ISO 6346 container lengths (m) -> pose backend box size. Anything else (45 ft
# `L5G1`, 30 ft, swap bodies) has no pose size and is skipped.
POSE_SIZE_BY_LENGTH_M = {"20": 6.058, "40": 12.192}
LENGTH_TOL_M = 0.05
# Half size of the hint box around the detection's anchor point. The backend
# gives a detection the hint whose polygon contains the mean of its visible
# corners (nearest first, ties by detection order), so a hint as large as the
# detection box could be taken by a neighbouring detection whose anchor also
# lies inside it (stacked or adjacent containers). A tiny box around the
# detection's own anchor only matches that detection.
HINT_HALF_PX = 2.0


def pose_size_for_length(length_m: float | None) -> str | None:
    """"20" / "40" for an ISO 20 / 40 ft length, else None."""
    if length_m is None:
        return None
    for size, length in POSE_SIZE_BY_LENGTH_M.items():
        if abs(length_m - length) <= LENGTH_TOL_M:
            return size
    return None


def hint_anchor(box: PoseBox) -> tuple[float, float] | None:
    """The point the backend matches hints with: the mean of the visible corners.

    Falls back to the detection box centre when no corner is visible.
    """
    visible = [c.position_px for c in box.corners_px if c.position_px is not None]
    if visible:
        return (
            sum(p[0] for p in visible) / len(visible),
            sum(p[1] for p in visible) / len(visible),
        )
    if box.bbox_px is not None:
        x1, y1, x2, y2 = box.bbox_px
        return ((x1 + x2) / 2, (y1 + y2) / 2)
    return None


def plan_hints(
    pose_boxes: PoseBoxes, identified: IdentifiedILUs | None
) -> tuple[dict[int, dict], list[LiftNote]]:
    """Type hints keyed by box index, plus one note per box with a size/type code.

    A hint is a `--types` entry (`{"bbox": [...], "type": "20"|"40"}`); hinted
    boxes get a provisional "used" note that the caller finalizes.
    """
    if identified is None:
        return {}, []
    ids_by_box = {r.ilu_id: r for r in identified.results}
    hints: dict[int, dict] = {}
    notes: list[LiftNote] = []
    for index, box in enumerate(pose_boxes.boxes):
        entry = ids_by_box.get(box.box_id)
        if entry is None or entry.size_type is None:
            continue
        st = entry.size_type
        code_size = pose_size_for_length(st.length_m)
        note = LiftNote(
            box_id=box.box_id,
            type_code=st.code,
            length_m=st.length_m,
            pose_size=box.size_class,
            code_size=code_size,
            action="skipped",
        )
        if code_size is None:
            note.reason = f"length {st.length_m} m is not a 20/40 ft pose size"
        elif box.size_class == "trailer":
            note.reason = "pose box is a trailer"
        elif (anchor := hint_anchor(box)) is None:
            note.reason = "no visible corner and no detection box to place the hint"
        else:
            x, y = anchor
            hints[index] = {
                "bbox": [x - HINT_HALF_PX, y - HINT_HALF_PX, x + HINT_HALF_PX, y + HINT_HALF_PX],
                "type": code_size,
            }
            note.action = "used"
        notes.append(note)
    return hints, notes


def finalize_lift(
    pose_boxes: PoseBoxes,
    lifted: PoseBoxes,
    lifted_detections: dict,
    hints: dict[int, dict],
    notes: list[LiftNote],
) -> PoseBoxes:
    """Carry the 2D box ids over and record each box's `size_source`.

    The backend keeps detection order, so box i of the lift is detection i of
    `pose`. A box counts as sized by the type code only when the backend
    applied the hint to exactly that detection.
    """
    if len(lifted.boxes) != len(pose_boxes.boxes):
        raise RuntimeError(
            f"pose backend lift returned {len(lifted.boxes)} detections, "
            f"expected {len(pose_boxes.boxes)} (detection order must be kept)"
        )
    notes_by_id = {n.box_id: n for n in notes}
    dets = lifted_detections["detections"]
    boxes: list[PoseBox] = []
    for index, (box2d, box3d) in enumerate(zip(pose_boxes.boxes, lifted.boxes)):
        hint = hints.get(index)
        got = dets[index].get("type_hint")
        source = "pose"
        if hint is not None:
            note = notes_by_id[box2d.box_id]
            if got == hint["type"]:
                source = "type_code"
                if box3d.center_m is None:
                    note.reason = f"no PnP solution for the {hint['type']} ft size"
            else:
                note.action = "not_applied"
                note.reason = f"backend applied type hint {got!r}, expected {hint['type']!r}"
        boxes.append(box3d.model_copy(update={"box_id": box2d.box_id, "size_source": source}))
    return PoseBoxes(image_path=pose_boxes.image_path, boxes=boxes)


def _identified(ctx: StageContext) -> IdentifiedILUs | None:
    if "ilu_ids" not in ctx.inputs:
        return None
    return load_model(ctx, "ilu_ids", IdentifiedILUs)


def _write_notes(ctx, pose_boxes, use_type_codes, hints, notes) -> None:
    ctx.store.write_model(
        ctx.stage_name,
        "lift_notes",
        LiftNotes(
            image_path=pose_boxes.image_path,
            use_type_codes=use_type_codes,
            n_hints=len(hints),
            notes=notes,
        ),
    )


class LiftStage:
    name = "lift"

    def cache_files(self, cfg: dict) -> dict[str, Path]:
        return backend_source_files(cfg) if "backend_dir" in cfg else {}

    def run(self, ctx: StageContext) -> None:
        pose_boxes = load_model(ctx, "pose_boxes", PoseBoxes)
        image_ref = load_model(ctx, "image", ImageRef)
        use_type_codes = bool(ctx.cfg.get("use_type_codes", True))

        hints, notes = plan_hints(pose_boxes, _identified(ctx))
        if not use_type_codes:
            for note in notes:
                if note.action == "used":
                    note.action = "skipped"
                    note.reason = "use_type_codes is false"
            hints = {}

        backend_dir = backend_dir_checked(ctx)
        image_path = resolve_image(ctx, image_ref)
        det_path = Path(ctx.inputs["detections"])
        n_dets = len(json.loads(det_path.read_text())["detections"])
        if n_dets != len(pose_boxes.boxes):
            raise RuntimeError(
                f"{det_path} has {n_dets} detections but pose_boxes has "
                f"{len(pose_boxes.boxes)} boxes"
            )

        raw_dir = ctx.store.stage_dir(ctx.stage_name) / "raw"
        raw_dir.mkdir(parents=True, exist_ok=True)
        types_path = raw_dir / "types.json"
        types_path.write_text(json.dumps([hints[i] for i in sorted(hints)], indent=1))

        cmd = [
            "uv",
            "run",
            "pipeline/run.py",
            str(image_path),
            "--detections",
            str(det_path),
            "--types",
            str(types_path),
            "--out",
            str(raw_dir),
            *pnp_args(ctx.cfg, image_ref),
        ]
        if "box_sizes" in ctx.cfg:
            cmd += ["--box-sizes", str(ctx.cfg["box_sizes"])]
        run_backend(cmd, backend_dir, float(ctx.cfg.get("timeout_s", DEFAULT_TIMEOUT_S)))

        detections, boxes_json = read_backend_output(raw_dir, image_path.stem)
        lifted = pose_boxes_from_backend(detections, boxes_json, pose_boxes.image_path)
        result = finalize_lift(pose_boxes, lifted, detections, hints, notes)
        ctx.store.write_model(ctx.stage_name, "pose_boxes", result)
        _write_notes(ctx, pose_boxes, use_type_codes, hints, notes)


class PassthroughLiftStage:
    """Fixture lift: the input boxes already carry their 3D pose; pass them on.

    Writes the same `lift_notes` (which codes would have sized which box) so
    the fixture pipeline exercises the hint planning without a pose backend.
    """

    name = "fixture_lift"

    def run(self, ctx: StageContext) -> None:
        pose_boxes = load_model(ctx, "pose_boxes", PoseBoxes)
        use_type_codes = bool(ctx.cfg.get("use_type_codes", True))
        hints, notes = plan_hints(pose_boxes, _identified(ctx))
        for note in notes:
            if note.action == "used":
                if note.code_size == note.pose_size:
                    note.action = "agrees"
                else:
                    note.action = "not_applied"
                    note.reason = "passthrough lift keeps the input boxes"
        ctx.store.write_model(ctx.stage_name, "pose_boxes", pose_boxes)
        _write_notes(ctx, pose_boxes, use_type_codes, {}, notes)
