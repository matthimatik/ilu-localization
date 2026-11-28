from core.association import associate
import random

import pytest

from orchestrator.stage import StageContext
from orchestrator.stages.associate import AssociateStage
from orchestrator.store import ArtifactStore
from schemas.association import Associations
from tests.builders import (
    make_box,
    make_box_from_points,
    make_embeddings,
    make_instance,
    make_instances,
    make_poseboxes,
    make_spot,
    make_textspots,
    rect,
)

NO_MASKS = make_instances([])


def test_spot_inside_box_is_matched():
    spots = make_textspots([make_spot(center=(100.0, 100.0))])
    boxes = make_poseboxes([make_box(x0=0.0, y0=0.0, x1=200.0, y1=200.0)])
    result = associate(spots, boxes, NO_MASKS)
    assert len(result.associations) == 1
    assert result.associations[0].pose_box_id == "box-A"
    assert result.associations[0].text_spot_indices == [0]


def test_spot_outside_all_boxes_is_unmatched():
    spots = make_textspots([make_spot(center=(500.0, 500.0))])
    boxes = make_poseboxes([make_box(x0=0.0, y0=0.0, x1=200.0, y1=200.0)])
    result = associate(spots, boxes, NO_MASKS)
    assert result.associations[0].text_spot_indices == []
    assert result.associations[0].scores["text_match"] == 0.0


def test_multiple_spots_sorted_by_confidence():
    low = make_spot(text="AAAA1111111", confidence=0.4, center=(50.0, 50.0))
    high = make_spot(text="BMOU2372713", confidence=0.9, center=(150.0, 150.0))
    boxes = make_poseboxes([make_box(x0=0.0, y0=0.0, x1=200.0, y1=200.0)])
    result = associate(make_textspots([low, high]), boxes, NO_MASKS)
    assert result.associations[0].text_spot_indices == [1, 0]


def test_margin_expands_match_region():
    spot = make_spot(center=(210.0, 100.0))
    boxes = make_poseboxes([make_box(x0=0.0, y0=0.0, x1=200.0, y1=200.0)])
    without = associate(make_textspots([spot]), boxes, NO_MASKS, margin_px=0.0)
    with_margin = associate(make_textspots([spot]), boxes, NO_MASKS, margin_px=20.0)
    assert without.associations[0].text_spot_indices == []
    assert with_margin.associations[0].text_spot_indices == [0]


def test_embedding_attached_by_crop_id():
    boxes = make_poseboxes([make_box(box_id="box-A"), make_box(box_id="box-B")])
    embs = make_embeddings([("box-B", [0.1, 0.2, 0.3])])
    result = associate(make_textspots([]), boxes, NO_MASKS, embs)
    by_id = {a.pose_box_id: a for a in result.associations}
    assert by_id["box-A"].embedding_crop_id is None
    assert by_id["box-B"].embedding_crop_id == "box-B"


def test_single_occluded_corner_still_matches():
    boxes = make_poseboxes([make_box(occlude_last=True)])
    spot = make_spot(center=(100.0, 100.0))
    result = associate(make_textspots([spot]), boxes, NO_MASKS)
    assert result.associations[0].text_spot_indices == [0]


# --- one spot, at most one box (issue #1) -----------------------------------


def _owners(result) -> dict[int, list[str]]:
    owners: dict[int, list[str]] = {}
    for assoc in result.associations:
        for index in assoc.text_spot_indices:
            owners.setdefault(index, []).append(assoc.pose_box_id)
    return owners


def _front_back():
    # The front container occludes the left part of the back one. The back
    # box's keypoint hull is the smaller one, so the hull rule alone picks it.
    front = make_box(box_id="front", x0=0.0, y0=0.0, x1=200.0, y1=200.0)
    back = make_box(box_id="back", x0=150.0, y0=50.0, x1=250.0, y1=150.0)
    instances = make_instances(
        [
            make_instance(rect(0.0, 0.0, 200.0, 200.0), instance_id="seg-front"),
            make_instance(rect(200.0, 50.0, 250.0, 150.0), instance_id="seg-back"),
        ]
    )
    spots = make_textspots([make_spot(center=(175.0, 100.0), size=10.0)])
    return make_poseboxes([front, back]), instances, spots


def test_spot_in_two_overlapping_hulls_goes_to_one_box():
    back = make_box(box_id="back", x0=0.0, y0=0.0, x1=300.0, y1=300.0)
    front = make_box(box_id="front", x0=100.0, y0=100.0, x1=250.0, y1=250.0)
    spots = make_textspots([make_spot(center=(150.0, 150.0))])
    result = associate(spots, make_poseboxes([back, front]), NO_MASKS)
    assert _owners(result) == {0: ["front"]}


def test_hull_not_bounding_rect_is_used():
    # Slanted box (parallelogram): its axis-aligned rectangle is 0..400 x 0..200,
    # but its footprint leaves the top-left area free.
    slanted = make_box_from_points(
        [(0.0, 200.0), (100.0, 200.0), (400.0, 0.0), (300.0, 0.0)], box_id="slanted"
    )
    upright = make_box(box_id="upright", x0=20.0, y0=0.0, x1=120.0, y1=100.0)
    spot = make_spot(center=(60.0, 40.0), size=10.0)
    result = associate(make_textspots([spot]), make_poseboxes([slanted, upright]), NO_MASKS)
    assert _owners(result) == {0: ["upright"]}

    lone = make_spot(center=(30.0, 20.0), size=4.0)
    result = associate(make_textspots([lone]), make_poseboxes([slanted]), NO_MASKS)
    assert _owners(result) == {}


def test_instance_mask_decides_between_overlapping_boxes():
    boxes, instances, spots = _front_back()
    assert _owners(associate(spots, boxes, NO_MASKS)) == {0: ["back"]}

    result = associate(spots, boxes, instances)
    assert _owners(result) == {0: ["front"]}
    by_id = {a.pose_box_id: a for a in result.associations}
    assert by_id["front"].instance_id == "seg-front"
    assert by_id["back"].instance_id == "seg-back"
    assert by_id["front"].scores["instance_iou"] > 0.9


def test_spot_outside_instances_falls_back_to_hull():
    box = make_box(box_id="A", x0=0.0, y0=0.0, x1=200.0, y1=200.0)
    instances = make_instances([make_instance(rect(0.0, 0.0, 200.0, 100.0))])
    spot = make_spot(center=(100.0, 150.0), size=10.0)
    result = associate(make_textspots([spot]), make_poseboxes([box]), instances)
    assert _owners(result) == {0: ["A"]}


def test_spot_in_unmatched_mask_stays_unassigned():
    # The spot's mask matched no pose box: it belongs to an ILU the pose
    # model missed, so the hull of the surrounding box must not claim it.
    box = make_box(box_id="A", x0=0.0, y0=0.0, x1=200.0, y1=200.0)
    small = make_instance(rect(50.0, 50.0, 70.0, 70.0))  # IoU 0.01 with the box
    spot = make_spot(center=(60.0, 60.0), size=4.0)
    result = associate(
        make_textspots([spot]),
        make_poseboxes([box]),
        make_instances([small]),
        min_instance_iou=0.2,
    )
    assert _owners(result) == {}
    assert result.associations[0].instance_id is None


def _edge_cut_box(bbox):
    # Container cut by the bottom image edge: only the two top-front corners
    # are visible, on one vertical-ish edge, so the corners span no area.
    pts = [None] * 8
    pts[1] = (100.0, 300.0)
    pts[5] = (102.0, 380.0)
    box = make_box_from_points(pts, box_id="cut")
    return box.model_copy(update={"bbox_px": bbox})


def test_sparse_box_matches_mask_through_detection_box():
    mask = make_instance(rect(90.0, 290.0, 400.0, 500.0), instance_id="seg-cut")
    spot = make_spot(center=(250.0, 450.0), size=20.0)

    without_bbox = associate(
        make_textspots([spot]), make_poseboxes([_edge_cut_box(None)]), make_instances([mask])
    )
    assert without_bbox.associations[0].instance_id is None
    assert _owners(without_bbox) == {}

    cut = _edge_cut_box((92.0, 292.0, 398.0, 500.0))
    result = associate(make_textspots([spot]), make_poseboxes([cut]), make_instances([mask]))
    assert result.associations[0].instance_id == "seg-cut"
    assert result.associations[0].scores["instance_iou"] > 0.9
    assert _owners(result) == {0: ["cut"]}


def test_sparse_box_hull_fallback_uses_detection_box():
    cut = _edge_cut_box((92.0, 292.0, 398.0, 500.0))
    spot = make_spot(center=(250.0, 450.0), size=20.0)
    result = associate(make_textspots([spot]), make_poseboxes([cut]), NO_MASKS)
    assert _owners(result) == {0: ["cut"]}


def test_instances_match_boxes_one_to_one():
    a = make_box(box_id="A", x0=0.0, y0=0.0, x1=200.0, y1=200.0)
    b = make_box(box_id="B", x0=10.0, y0=10.0, x1=190.0, y1=190.0)
    inst = make_instance(rect(0.0, 0.0, 200.0, 200.0), instance_id="seg-0")
    result = associate(make_textspots([]), make_poseboxes([a, b]), make_instances([inst]))
    assert [x.instance_id for x in result.associations] == ["seg-0", None]


def test_random_scenes_assign_each_spot_at_most_once():
    rng = random.Random(1234)
    for _ in range(50):
        boxes = []
        for k in range(rng.randint(1, 8)):
            pts = [
                (rng.uniform(0, 1000), rng.uniform(0, 1000)) if rng.random() > 0.2 else None
                for _ in range(8)
            ]
            boxes.append(make_box_from_points(pts, box_id=f"det-{k}"))
        spots = [
            make_spot(center=(rng.uniform(0, 1000), rng.uniform(0, 1000)), size=10.0)
            for _ in range(rng.randint(0, 15))
        ]
        instances = []
        for k in range(rng.randint(0, 6)):
            x0, y0 = rng.uniform(0, 800), rng.uniform(0, 800)
            instances.append(
                make_instance(
                    rect(x0, y0, x0 + rng.uniform(20, 400), y0 + rng.uniform(20, 400)),
                    instance_id=f"seg-{k}",
                )
            )
        result = associate(
            make_textspots(spots), make_poseboxes(boxes), make_instances(instances), margin_px=5.0
        )
        for index, owners in _owners(result).items():
            assert len(owners) == 1, (index, owners)
        used = [a.instance_id for a in result.associations if a.instance_id]
        assert len(used) == len(set(used))


def _stage_ctx(tmp_path, with_instances: bool) -> tuple[ArtifactStore, StageContext]:
    boxes, instances, spots = _front_back()
    store = ArtifactStore(tmp_path, "run")
    store.write_model("in", "text_spots", spots)
    store.write_model("in", "pose_boxes", boxes)
    store.write_model("in", "embeddings", make_embeddings([]))
    store.write_model("in", "instances", instances)
    names = ["text_spots", "pose_boxes", "embeddings"] + (["instances"] if with_instances else [])
    ctx = StageContext(
        store=store,
        stage_name="associate",
        cfg={},
        inputs={n: store.path_for("in", n) for n in names},
    )
    return store, ctx


def test_associate_stage_uses_instances(tmp_path):
    store, ctx = _stage_ctx(tmp_path, with_instances=True)
    AssociateStage().run(ctx)
    result = store.read_model("associate", "associations", Associations)
    assert _owners(result) == {0: ["front"]}


def test_associate_stage_requires_instances(tmp_path):
    _, ctx = _stage_ctx(tmp_path, with_instances=False)
    with pytest.raises(ValueError, match="instances"):
        AssociateStage().run(ctx)
