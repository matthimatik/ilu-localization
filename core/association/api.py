"""Assign OCR text spots to pose boxes, each spot to at most one box.

Instance segmentation is the glue between text spots and keypoints. Each mask
is the *visible* region of one ILU, so it already resolves occlusion:

1. Every mask is matched one-to-one to the pose box whose keypoint hull (convex
   hull of the visible corners) overlaps it most (greedy on descending IoU).
2. A spot goes to the mask that contains its centre, and through it to that
   mask's box. If the mask matched no box, the spot belongs to an ILU the pose
   model missed and stays unassigned.
3. Only a spot outside every mask (the mask missed part of a container) falls
   back to the keypoint hulls: the smallest hull containing the spot centre.
"""

from dataclasses import dataclass

import cv2
import numpy as np

from schemas.association import Association, Associations
from schemas.vision import (
    Embeddings,
    Instance,
    Instances,
    Point2D,
    PoseBox,
    PoseBoxes,
    TextSpots,
)

Rect = tuple[float, float, float, float]


def quad_center(quad: list[Point2D]) -> Point2D:
    xs = [p[0] for p in quad]
    ys = [p[1] for p in quad]
    return sum(xs) / len(xs), sum(ys) / len(ys)


def visible_bbox(box: PoseBox, margin_px: float = 0.0) -> Rect | None:
    pts = [c.position_px for c in box.corners_px if c.position_px is not None]
    if not pts:
        return None
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    return (
        min(xs) - margin_px,
        min(ys) - margin_px,
        max(xs) + margin_px,
        max(ys) + margin_px,
    )


def _rect_polygon(rect: Rect) -> np.ndarray:
    x0, y0, x1, y1 = rect
    return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=np.float32)


def visible_hull(box: PoseBox) -> np.ndarray | None:
    """Image footprint of a pose box: convex hull of its visible corners, (N, 2) float32.

    With fewer than 3 visible corners there is no area to test against; the
    pose model's detection box stands in when present (it is trained to the
    object's visible extent), else the axis-aligned rectangle of the corners
    (a single corner or a vertical edge then yields a degenerate polygon that
    only margins can hit).
    """
    pts = [c.position_px for c in box.corners_px if c.position_px is not None]
    if len(pts) < 3 and box.bbox_px is not None:
        return _rect_polygon(box.bbox_px)
    if not pts:
        return None
    arr = np.asarray(pts, dtype=np.float32)
    if len(arr) < 3:
        return _rect_polygon(
            (arr[:, 0].min(), arr[:, 1].min(), arr[:, 0].max(), arr[:, 1].max())
        )
    hull = cv2.convexHull(arr).reshape(-1, 2)
    if len(hull) < 3 or cv2.contourArea(hull) <= 0.0:
        return _rect_polygon(
            (arr[:, 0].min(), arr[:, 1].min(), arr[:, 0].max(), arr[:, 1].max())
        )
    return hull


def polygon_signed_distance(polygon: np.ndarray, point: Point2D) -> float:
    """Positive inside, negative outside, 0 on the edge (pixels)."""
    return float(
        cv2.pointPolygonTest(
            polygon.reshape(-1, 1, 2), (float(point[0]), float(point[1])), True
        )
    )


def _poly_rect(polygon: np.ndarray) -> Rect:
    return (
        float(polygon[:, 0].min()),
        float(polygon[:, 1].min()),
        float(polygon[:, 0].max()),
        float(polygon[:, 1].max()),
    )


def polygon_iou(a: np.ndarray, b: np.ndarray, raster_scale: float = 0.25) -> float:
    """IoU of two (possibly non-convex) polygons, rasterised at `raster_scale`."""
    ax0, ay0, ax1, ay1 = _poly_rect(a)
    bx0, by0, bx1, by1 = _poly_rect(b)
    if ax1 < bx0 or bx1 < ax0 or ay1 < by0 or by1 < ay0:
        return 0.0
    x0, y0 = min(ax0, bx0), min(ay0, by0)
    x1, y1 = max(ax1, bx1), max(ay1, by1)
    width = int(np.ceil((x1 - x0) * raster_scale)) + 2
    height = int(np.ceil((y1 - y0) * raster_scale)) + 2
    offset = np.array([x0, y0], dtype=np.float32)

    def raster(poly: np.ndarray) -> np.ndarray:
        mask = np.zeros((height, width), dtype=np.uint8)
        pts = np.round((poly - offset) * raster_scale).astype(np.int32)
        cv2.fillPoly(mask, [pts.reshape(-1, 1, 2)], 1)
        return mask.astype(bool)

    ma, mb = raster(a), raster(b)
    union = np.count_nonzero(ma | mb)
    if union == 0:
        return 0.0
    return float(np.count_nonzero(ma & mb)) / union


@dataclass
class _BoxGeom:
    box: PoseBox
    hull: np.ndarray | None
    area: float


def rect_iou(a: Rect, b: Rect) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def box_instance_score(geom: "_BoxGeom", instance: Instance, poly: np.ndarray) -> float:
    """How well a pose box and a mask describe the same ILU, in [0, 1].

    The better of two overlaps:
    * keypoint hull vs mask polygon: precise when 3+ corners are visible;
    * pose detection box vs mask bounding box: the pose model's box is trained
      to the object's visible segmentation extent, so it still covers the ILU
      when only one or two corners are visible (container cut by the image
      edge, mostly occluded), where the hull has no area.
    """
    hull_iou = polygon_iou(poly, geom.hull) if geom.hull is not None else 0.0
    bbox_iou = (
        rect_iou(geom.box.bbox_px, instance.bbox_px) if geom.box.bbox_px is not None else 0.0
    )
    return max(hull_iou, bbox_iou)


def match_instances_to_boxes(
    instances: list[Instance],
    geoms: list["_BoxGeom"],
    min_iou: float,
) -> dict[int, tuple[int, float]]:
    """Greedy one-to-one matching on descending score: instance idx -> (box idx, score)."""
    inst_polys = [np.asarray(i.polygon_px, dtype=np.float32) for i in instances]
    pairs: list[tuple[float, int, int]] = []
    for ii, poly in enumerate(inst_polys):
        if len(poly) < 3:
            continue
        for bi, geom in enumerate(geoms):
            iou = box_instance_score(geom, instances[ii], poly)
            if iou >= min_iou:
                pairs.append((iou, ii, bi))
    pairs.sort(key=lambda t: (-t[0], t[1], t[2]))
    matched: dict[int, tuple[int, float]] = {}
    used_boxes: set[int] = set()
    for iou, ii, bi in pairs:
        if ii in matched or bi in used_boxes:
            continue
        matched[ii] = (bi, iou)
        used_boxes.add(bi)
    return matched


def spot_instance(
    center: Point2D, inst_polys: list[np.ndarray]
) -> int | None:
    """Index of the instance whose polygon contains `center` most deeply."""
    best: tuple[float, int] | None = None
    for ii, poly in enumerate(inst_polys):
        if len(poly) < 3:
            continue
        dist = polygon_signed_distance(poly, center)
        if dist >= 0.0 and (best is None or dist > best[0]):
            best = (dist, ii)
    return None if best is None else best[1]


def spot_box_by_hull(
    center: Point2D, geoms: list[_BoxGeom], margin_px: float
) -> int | None:
    """Smallest hull containing `center` (within `margin_px`); ties by pose confidence."""
    best: tuple[float, float, int] | None = None
    for bi, geom in enumerate(geoms):
        if geom.hull is None:
            continue
        if polygon_signed_distance(geom.hull, center) < -margin_px:
            continue
        key = (geom.area, -geom.box.confidence, bi)
        if best is None or key < best:
            best = key
    return None if best is None else best[2]


def associate(
    text_spots: TextSpots,
    pose_boxes: PoseBoxes,
    instances: Instances,
    embeddings: Embeddings | None = None,
    margin_px: float = 0.0,
    min_instance_iou: float = 0.3,
) -> Associations:
    embeddings_by_crop: dict[str, str] = {}
    if embeddings is not None:
        for emb in embeddings.embeddings:
            embeddings_by_crop[emb.crop_id] = emb.crop_id

    geoms: list[_BoxGeom] = []
    for box in pose_boxes.boxes:
        hull = visible_hull(box)
        area = float(cv2.contourArea(hull)) if hull is not None else 0.0
        geoms.append(_BoxGeom(box=box, hull=hull, area=area))

    inst_list = instances.instances
    inst_polys = [np.asarray(i.polygon_px, dtype=np.float32) for i in inst_list]
    inst_to_box = match_instances_to_boxes(
        inst_list, geoms, min_instance_iou
    )
    box_to_inst = {bi: (ii, iou) for ii, (bi, iou) in inst_to_box.items()}

    spots_per_box: dict[int, list[int]] = {bi: [] for bi in range(len(geoms))}
    for si, spot in enumerate(text_spots.spots):
        center = quad_center(spot.quad)
        ii = spot_instance(center, inst_polys)
        if ii is not None:
            # The mask decides; an unmatched mask means an ILU without pose.
            target = inst_to_box[ii][0] if ii in inst_to_box else None
        else:
            # Outside every mask: the hull of any box may hold it, including
            # boxes owned by an instance whose mask just missed the spot.
            target = spot_box_by_hull(center, geoms, margin_px)
        if target is not None:
            spots_per_box[target].append(si)

    associations: list[Association] = []
    for bi, geom in enumerate(geoms):
        indices = sorted(
            spots_per_box[bi], key=lambda si: -text_spots.spots[si].confidence
        )
        top = text_spots.spots[indices[0]].confidence if indices else 0.0
        scores = {"text_match": top, "pose": geom.box.confidence}
        instance_id = None
        if bi in box_to_inst:
            ii, iou = box_to_inst[bi]
            instance_id = inst_list[ii].instance_id
            scores["instance_iou"] = iou
        associations.append(
            Association(
                pose_box_id=geom.box.box_id,
                text_spot_indices=indices,
                embedding_crop_id=embeddings_by_crop.get(geom.box.box_id),
                instance_id=instance_id,
                scores=scores,
            )
        )
    return Associations(associations=associations)
