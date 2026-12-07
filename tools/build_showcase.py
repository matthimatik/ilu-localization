#!/usr/bin/env python3
"""Export a completed pose-backend run as the data behind the GitHub Pages site.

Writes (default --out docs/):
    data/showcase.json                 records with 2D outline, 3D box, colour,
                                       ID, eval match; ground truth; camera;
                                       optional "size guessed" variant; metrics
    assets/img/showcase/input.jpg      downscaled input image
    assets/img/showcase/stage-*.jpg    crops that follow one unit (--focus)
                                       through the pipeline for the flowchart

The run must have world corners (`lift/raw`) and the scene a `pose.jsonl`
beside its image (synthetic scenes), since the page compares against it.

Usage:
    uv run python tools/build_showcase.py --run <runs>/v4_default_1166 \
        --guess-run <runs>/v4_default_1166_guess
    uv run python tools/build_showcase.py --run <dir> --focus det-8
"""

import argparse
import colorsys
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

import cv2
import numpy as np

from core.evaluation.api import evaluate
from core.evaluation.ground_truth import load_pose_jsonl
from core.visualization.draw import SKELETON
from core.visualization.loader import load_pose_raw, load_run
from schemas.ilu import ILURecords

INPUT_WIDTH = 1600
THUMB_W, THUMB_H = 560, 350
# BGR
CYAN = (238, 211, 34)
YELLOW = (71, 224, 253)
WHITE = (235, 235, 235)
GREY = (150, 150, 150)
MASK_COLORS = [
    (238, 211, 34), (71, 224, 253), (128, 222, 74), (247, 85, 168),
    (60, 146, 251), (250, 139, 167), (113, 113, 248), (212, 182, 45),
]


def read_json(path: Path) -> dict | None:
    return json.loads(path.read_text()) if path.exists() else None


def rounded(values, nd: int = 3):
    return [round(float(v), nd) for v in values]


def sample_color(img: np.ndarray, poly: np.ndarray | None) -> str:
    """Median colour inside the mask, lifted so dark scenes stay readable."""
    if poly is None or len(poly) < 3:
        return "#8b97a8"
    mask = np.zeros(img.shape[:2], np.uint8)
    cv2.fillPoly(mask, [poly.astype(np.int32).reshape(-1, 1, 2)], 255)
    pixels = img[mask > 0]
    if len(pixels) == 0:
        return "#8b97a8"
    b, g, r = np.median(pixels, axis=0) / 255.0
    h, s, v = colorsys.rgb_to_hsv(r, g, b)
    r, g, b = colorsys.hsv_to_rgb(h, min(1.0, s * 1.1), max(v, 0.62))
    return "#{:02x}{:02x}{:02x}".format(int(r * 255), int(g * 255), int(b * 255))


def outline(poly: np.ndarray | None, pose) -> list[list[float]]:
    """2D hover outline: the instance mask, else the visible-corner hull."""
    if poly is not None and len(poly) >= 3:
        approx = cv2.approxPolyDP(poly.astype(np.float32).reshape(-1, 1, 2), 3.0, True)
        return [rounded(p, 1) for p in approx.reshape(-1, 2)]
    pts = [c.position_px for c in pose.corners_px if c.position_px is not None]
    if len(pts) >= 3:
        hull = cv2.convexHull(np.asarray(pts, np.float32)).reshape(-1, 2)
        return [rounded(p, 1) for p in hull]
    if pose.bbox_px is not None:
        x1, y1, x2, y2 = pose.bbox_px
        return [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]
    return []


def frustum(camera: dict, depth: float) -> dict:
    r_cw = np.asarray(camera["r_cw"], float)
    cam = np.asarray(camera["cam"], float)
    k = np.asarray(camera["K"], float)
    w, h = camera.get("image_size") or [k[0, 2] * 2, k[1, 2] * 2]
    k_inv = np.linalg.inv(k)
    corners = []
    for u, v in ((0, 0), (w, 0), (w, h), (0, h)):
        ray = r_cw @ (k_inv @ np.array([u, v, 1.0]))
        corners.append(rounded(cam + ray / np.linalg.norm(ray) * depth))
    return {
        "position": rounded(cam),
        "frustum": corners,
        # camera-to-world rotation (columns: image right, image down, view dir)
        "r_cw": [rounded(row, 5) for row in r_cw],
        "fy": round(float(k[1, 1]), 2),
        "image_size": [int(w), int(h)],
    }


def crop_box(img_shape, poly: np.ndarray, extra: list[np.ndarray]) -> tuple[int, int, int, int]:
    pts = np.concatenate([poly.reshape(-1, 2)] + [e.reshape(-1, 2) for e in extra])
    x1, y1 = pts.min(axis=0)
    x2, y2 = pts.max(axis=0)
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    w = max(x2 - x1, (y2 - y1) * THUMB_W / THUMB_H) * 1.8
    h = w * THUMB_H / THUMB_W
    H, W = img_shape[:2]
    w, h = min(w, W), min(h, H)
    x1 = int(np.clip(cx - w / 2, 0, W - w))
    y1 = int(np.clip(cy - h / 2, 0, H - h))
    return x1, y1, int(w), int(h)


def fill(im, poly, color, alpha):
    mask = np.zeros(im.shape[:2], np.uint8)
    cv2.fillPoly(mask, [poly.astype(np.int32).reshape(-1, 1, 2)], 255)
    region = mask > 0
    im[region] = (im[region] * (1 - alpha) + np.asarray(color) * alpha).astype(np.uint8)


def write_thumb(im: np.ndarray, box, path: Path) -> None:
    x, y, w, h = box
    crop = im[y : y + h, x : x + w]
    crop = cv2.resize(crop, (THUMB_W, THUMB_H), interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(path), crop, [cv2.IMWRITE_JPEG_QUALITY, 84])


def stage_thumbs(img, arts, records, focus, poly_by_id, spots_by_id, out: Path) -> None:
    """Crops of the focus unit: corners, masks, text, association."""
    out.mkdir(parents=True, exist_ok=True)
    focus_poly = poly_by_id[focus.ilu_id]
    x1, y1, x2, y2 = focus.pose.bbox_px
    det_box = np.array([[x1, y1], [x2, y2]], np.float32)
    spot_quads = [np.asarray(s.quad, np.float32) for s in spots_by_id.get(focus.ilu_id, [])]
    box = crop_box(img.shape, det_box, spot_quads)
    lw = max(2, round(box[2] / THUMB_W * 2.2))
    lift = cv2.convertScaleAbs(img, alpha=1.35, beta=18)  # the v4 scenes run dark

    # whole frame with the focus unit marked
    full = lift.copy()
    x, y, w, h = box
    cv2.rectangle(full, (x, y), (x + w, y + h), CYAN, max(4, img.shape[1] // 300))
    small = cv2.resize(full, (THUMB_W, round(THUMB_W * img.shape[0] / img.shape[1])), interpolation=cv2.INTER_AREA)
    canvas = np.full((THUMB_H, THUMB_W, 3), 21, np.uint8)
    top = (THUMB_H - small.shape[0]) // 2
    canvas[top : top + small.shape[0]] = small
    cv2.imwrite(str(out / "stage-photo.jpg"), canvas, [cv2.IMWRITE_JPEG_QUALITY, 84])

    # corners: every unit's visible skeleton, focus in cyan
    im = lift.copy()
    for record in records:
        if record.pose is None:
            continue
        color = CYAN if record.ilu_id == focus.ilu_id else WHITE
        vis = {k: c.position_px for k, c in enumerate(record.pose.corners_px) if c.position_px is not None}
        for a, b in SKELETON:
            if a in vis and b in vis:
                cv2.line(im, tuple(map(int, vis[a])), tuple(map(int, vis[b])), color, lw, cv2.LINE_AA)
        for p in vis.values():
            cv2.circle(im, (int(p[0]), int(p[1])), lw * 3, color, -1, cv2.LINE_AA)
    write_thumb(im, box, out / "stage-corners.jpg")

    # masks: every instance in its own colour
    im = lift.copy()
    if arts.instances is not None:
        for i, inst in enumerate(arts.instances.instances):
            poly = np.asarray(inst.polygon_px, np.float32)
            if len(poly) < 3:
                continue
            color = MASK_COLORS[i % len(MASK_COLORS)]
            fill(im, poly, color, 0.45)
            cv2.polylines(im, [poly.astype(np.int32).reshape(-1, 1, 2)], True, color, lw, cv2.LINE_AA)
    write_thumb(im, box, out / "stage-masks.jpg")

    # text: every OCR quad
    im = lift.copy()
    if arts.text_spots is not None:
        for spot in arts.text_spots.spots:
            quad = np.asarray(spot.quad, np.float32)
            fill(im, quad, YELLOW, 0.25)
            cv2.polylines(im, [quad.astype(np.int32).reshape(-1, 1, 2)], True, YELLOW, lw, cv2.LINE_AA)
    write_thumb(im, box, out / "stage-text.jpg")

    # association: focus mask lit, its text spots tied to it, rest dimmed
    im = (lift * 0.45).astype(np.uint8)
    mask = np.zeros(img.shape[:2], np.uint8)
    cv2.fillPoly(mask, [focus_poly.astype(np.int32).reshape(-1, 1, 2)], 255)
    im[mask > 0] = lift[mask > 0]
    fill(im, focus_poly, CYAN, 0.18)
    cv2.polylines(im, [focus_poly.astype(np.int32).reshape(-1, 1, 2)], True, CYAN, lw, cv2.LINE_AA)
    if arts.text_spots is not None:
        own = {id(s) for s in spots_by_id.get(focus.ilu_id, [])}
        for spot in arts.text_spots.spots:
            quad = np.asarray(spot.quad, np.float32)
            color = YELLOW if id(spot) in own else GREY
            cv2.polylines(im, [quad.astype(np.int32).reshape(-1, 1, 2)], True, color, lw, cv2.LINE_AA)
    write_thumb(im, box, out / "stage-associate.jpg")

    # problem section: the plain stack, and close-ups of the ID marking
    write_thumb(lift, box, out / "problem-stack.jpg")
    own = spots_by_id.get(focus.ilu_id, [])
    id_spot = next((s for s in own if len(s.text) == 11), None)
    if id_spot is not None:
        quads = [np.asarray(s.quad, np.float32) for s in own]
        write_closeup(lift, np.concatenate(quads), out / "problem-id.jpg", width=480)
        q = np.asarray(id_spot.quad, np.float32)
        x1, y1 = q.min(axis=0)
        x2, y2 = q.max(axis=0)
        owner = np.array([[x1, y1], [x1 + (x2 - x1) * 0.4, y2]], np.float32)  # owner code part
        write_centered(lift, owner, out / "problem-owner.jpg", width=400, aspect=2.5)


def write_centered(im: np.ndarray, pts: np.ndarray, path: Path, width: int, aspect: float) -> None:
    """Crop of a fixed aspect, centred on `pts`, the text filling about half its height."""
    x1, y1 = pts.min(axis=0)
    x2, y2 = pts.max(axis=0)
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    w = max((x2 - x1) * 1.35, (y2 - y1) * 1.8 * aspect)
    h = w / aspect
    H, W = im.shape[:2]
    # OCR quads carry uneven padding: centre vertically on the glyph rows inside the quad
    qy1, qy2 = int(max(y1, 0)), int(min(y2, H))
    gray = cv2.cvtColor(im[qy1:qy2, int(max(x1, 0)) : int(min(x2, W))], cv2.COLOR_BGR2GRAY).astype(int)
    ink = np.abs(gray - np.median(gray)) > 50
    prof = ink.sum(axis=1)  # door bars add a low floor to every row
    rows = np.where(prof > 0.4 * prof.max())[0]
    if len(rows):
        cy = qy1 + (rows.min() + rows.max()) / 2
    x1, y1 = int(np.clip(cx - w / 2, 0, W - w)), int(np.clip(cy - h / 2, 0, H - h))
    crop = im[y1 : y1 + int(h), x1 : x1 + int(w)]
    crop = cv2.resize(crop, (width, round(width / aspect)), interpolation=cv2.INTER_CUBIC)
    cv2.imwrite(str(path), crop, [cv2.IMWRITE_JPEG_QUALITY, 88])


def write_closeup(im: np.ndarray, pts: np.ndarray, path: Path, width: int) -> None:
    """Upscaled crop around `pts` with some margin (small text, shown big)."""
    x1, y1 = pts.min(axis=0)
    x2, y2 = pts.max(axis=0)
    pad = max(x2 - x1, y2 - y1) * 0.18
    H, W = im.shape[:2]
    x1, y1 = int(max(0, x1 - pad)), int(max(0, y1 - pad))
    x2, y2 = int(min(W, x2 + pad)), int(min(H, y2 + pad))
    crop = im[y1:y2, x1:x2]
    h = round(crop.shape[0] * width / crop.shape[1])
    crop = cv2.resize(crop, (width, h), interpolation=cv2.INTER_CUBIC)
    cv2.imwrite(str(path), crop, [cv2.IMWRITE_JPEG_QUALITY, 88])


def bbox_iou(a, b) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def pick_focus(records, pairs_by_id, poly_by_id, spots_by_id, repaired: set[str]):
    """A correctly identified unit sized by its type code, with a clean mask.

    "Clean": the mask's bounding box agrees with the pose detection box, so
    the mask doesn't also cover a neighbour (which would drag its text in).
    Units whose code identify had to repair come first: they show more.
    """
    best, best_key = None, None
    for record in records:
        pair = pairs_by_id.get(record.ilu_id)
        poly = poly_by_id.get(record.ilu_id)
        pose = record.pose
        if pair is None or not pair.id_correct or poly is None or pose is None:
            continue
        if pose.size_source != "type_code" or pose.bbox_px is None:
            continue
        if len(spots_by_id.get(record.ilu_id, [])) != 2:  # ID + type code, nothing else
            continue
        x, y = poly[:, 0], poly[:, 1]
        if bbox_iou(pose.bbox_px, (x.min(), y.min(), x.max(), y.max())) < 0.8:
            continue
        key = (record.ilu_id in repaired, float(cv2.contourArea(poly.astype(np.float32))))
        if best_key is None or key > best_key:
            best, best_key = record, key
    return best


def id_repair(result: dict, iso: str | None) -> dict | None:
    """The OCR reading and the edit, when identify had to repair the code."""
    best = (result.get("candidates") or [{}])[0]
    if not iso or best.get("source") != "repaired" or best.get("code") != iso:
        return None
    return {"edits": best.get("edits", "").split(" (")[0]}


def off_by_truth(ilu_id, world_by_id, pairs_by_id, gt_by_index) -> float | None:
    pair = pairs_by_id.get(ilu_id)
    world = world_by_id.get(ilu_id)
    if pair is None or world is None:
        return None
    truth = np.asarray(gt_by_index[pair.gt_index].world_corners, float)
    return round(float(np.linalg.norm(np.mean(world, axis=0) - truth.mean(axis=0))), 2)


def metrics_dict(m) -> dict:
    return {
        "n_gt": m.n_gt_visible,
        "n_pred": m.n_pred,
        "n_matched": m.n_matched,
        "median_center_error_m": m.median_center_error_m,
        "mean_corner_error_m": m.mean_corner_error_m,
        "id_accuracy": m.id_accuracy,
        "size_accuracy": m.size_accuracy,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--guess-run", type=Path, help="same scene, lift with use_type_codes: false")
    parser.add_argument("--gt", type=Path, help="pose.jsonl (default: beside the run's image)")
    parser.add_argument("--focus", help="record id followed through the flowchart (default: auto)")
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "docs")
    args = parser.parse_args()

    arts = load_run(args.run, REPO_ROOT)
    records = arts.records.records
    img = cv2.imread(str(arts.image_path))
    H, W = img.shape[:2]
    gt_path = args.gt or arts.image_path.with_name("pose.jsonl")
    gt = load_pose_jsonl(gt_path)
    report = evaluate(arts.records, arts.world_by_id, gt)
    pairs_by_id = {p.pred_ilu_id: p for p in report.pairs}

    ids = read_json(args.run / "identify" / "ilu_ids.json") or {"results": []}
    id_by = {r["ilu_id"]: r for r in ids["results"]}
    notes = read_json(args.run / "lift" / "lift_notes.json") or {"notes": []}
    note_by = {n["box_id"]: n for n in notes["notes"]}

    inst_by = {i.instance_id: i for i in (arts.instances.instances if arts.instances else [])}
    assoc_by = {a.pose_box_id: a for a in (arts.associations.associations if arts.associations else [])}
    spots = arts.text_spots.spots if arts.text_spots else []
    poly_by_id: dict[str, np.ndarray] = {}
    spots_by_id: dict = {}
    for record in records:
        assoc = assoc_by.get(record.ilu_id)
        if assoc is None:
            continue
        inst = inst_by.get(assoc.instance_id) if assoc.instance_id else None
        if inst is not None and len(inst.polygon_px) >= 3:
            poly_by_id[record.ilu_id] = np.asarray(inst.polygon_px, np.float32)
        spots_by_id[record.ilu_id] = [spots[i] for i in assoc.text_spot_indices if 0 <= i < len(spots)]

    raw_out = read_json(args.run / "identify" / "raw" / "identify_output.json") or {}
    raw_by = {r.get("ilu_id"): (r.get("result") or {}) for r in raw_out.get("results", [])}
    out_records = []
    for record in records:
        pose = record.pose
        world = arts.world_by_id.get(record.ilu_id)
        pair = pairs_by_id.get(record.ilu_id)
        ident = id_by.get(record.ilu_id) or {}
        size_type = ident.get("size_type") or {}
        out_records.append({
            "id": record.ilu_id,
            "category": record.category,
            "size": record.size_class,
            "size_source": pose.size_source if pose else None,
            "type_code": size_type.get("code"),
            "iso": record.iso_code,
            "method": record.identification_method.value,
            "id_warnings": ident.get("warnings", []),
            "id_repair": id_repair(raw_by.get(record.ilu_id, {}), record.iso_code),
            "color": sample_color(img, poly_by_id.get(record.ilu_id)),
            "outline_px": outline(poly_by_id.get(record.ilu_id), pose) if pose else [],
            "world": [rounded(c) for c in world] if world is not None else None,
            "ocr": [{"text": s.text, "conf": round(s.confidence, 2)} for s in spots_by_id.get(record.ilu_id, [])],
            "eval": None if pair is None else {
                "gt_index": pair.gt_index,
                "gt_iso": pair.gt_iso_code,
                "id_correct": pair.id_correct,
                "center_error_m": round(pair.center_error_m, 3),
                "size_correct": pair.size_correct,
            },
        })

    matched_gt = {p.gt_index for p in report.pairs}
    out_gt = [{
        "index": b.index,
        "iso": b.iso_code,
        "size": b.size_class,
        "world": [rounded(c) for c in b.world_corners],
        "matched": b.index in matched_gt,
    } for b in gt.boxes if any(b.visible)]

    gt_by_index = {b.index: b for b in gt.boxes}
    guess = None
    if args.guess_run:
        g_records = ILURecords.model_validate_json((args.guess_run / "fuse" / "ilu_records.json").read_text())
        g_world, _ = load_pose_raw(args.guess_run)
        g_report = evaluate(g_records, g_world, gt)
        g_pairs = {p.pred_ilu_id: p for p in g_report.pairs}
        guess = {
            "metrics": metrics_dict(g_report.metrics),
            "records": [{
                "id": r.ilu_id,
                "size": r.size_class,
                "world": [rounded(c) for c in g_world[r.ilu_id]] if r.ilu_id in g_world else None,
                "matched": r.ilu_id in g_pairs,
                # distance to the true box this unit was matched to with the code
                "off_m": off_by_truth(r.ilu_id, g_world, pairs_by_id, gt_by_index),
            } for r in g_records.records],
        }

    repaired = {
        ilu_id for ilu_id, result in raw_by.items()
        if (result.get("candidates") or [{}])[0].get("source") == "repaired"
    }
    if args.focus:
        focus = next((r for r in records if r.ilu_id == args.focus), None)
    else:
        focus = pick_focus(records, pairs_by_id, poly_by_id, spots_by_id, repaired)
    if focus is None:
        raise SystemExit("no focus record (pass --focus <id>)")
    img_dir = args.out / "assets" / "img" / "showcase"
    stage_thumbs(img, arts, records, focus, poly_by_id, spots_by_id, img_dir)
    f_ident = id_by.get(focus.ilu_id) or {}
    f_pair = pairs_by_id[focus.ilu_id]
    candidates = raw_by.get(focus.ilu_id, {}).get("candidates", [])[:3]
    f_spots = spots_by_id.get(focus.ilu_id, [])
    chosen_chars = None
    if candidates and candidates[0].get("spot_indices"):
        # indices into this unit's own spot list (the identify payload)
        spot = f_spots[candidates[0]["spot_indices"][0]]
        if spot.chars:
            chosen_chars = [
                {"c": ch.c, "p": round(ch.p, 2), "alts": [[a, round(p, 2)] for a, p in ch.alts[:2]]}
                for ch in spot.chars
            ]

    scale = INPUT_WIDTH / W
    small = cv2.resize(img, (INPUT_WIDTH, round(H * scale)), interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(img_dir / "input.jpg"), small, [cv2.IMWRITE_JPEG_QUALITY, 84])

    depth = 8.0
    data = {
        "scene": args.run.name,
        "image": {"src": "assets/img/showcase/input.jpg", "width": W, "height": H},
        "camera": frustum(arts.camera, depth) if arts.camera else None,
        "metrics": metrics_dict(report.metrics),
        "records": out_records,
        "gt": out_gt,
        "guess": guess,
        "focus": {
            "id": focus.ilu_id,
            "ocr": [{"text": s.text, "conf": round(s.confidence, 2)} for s in f_spots],
            "candidates": [
                {k: c.get(k) for k in ("code", "score", "source", "edits")} for c in candidates
            ],
            "chars": chosen_chars,
            "iso": focus.iso_code,
            "id_confidence": round(f_ident.get("id_confidence", 0.0), 2),
            "size_type": f_ident.get("size_type"),
            "lift_note": note_by.get(focus.ilu_id),
            "gt_iso": f_pair.gt_iso_code,
            "center_error_m": round(f_pair.center_error_m, 2),
            "mean_corner_error_m": round(f_pair.mean_corner_error_m, 2),
            "record": focus.model_dump(mode="json"),
        },
    }
    data_path = args.out / "data" / "showcase.json"
    data_path.parent.mkdir(parents=True, exist_ok=True)
    data_path.write_text(json.dumps(data, separators=(",", ":")))
    print(f"wrote {data_path} ({data_path.stat().st_size // 1024} KB), focus {focus.ilu_id}, "
          f"matched {report.metrics.n_matched}/{report.metrics.n_gt_visible}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
