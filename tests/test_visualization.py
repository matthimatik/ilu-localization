import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

from core.visualization import (
    build_overlay,
    build_report,
    find_latest_run,
    load_run,
    plot_scene,
    write_html,
)
from core.visualization.draw import (
    FONT,
    _overlaps,
    _wrap_items,
    draw_seg_masks,
    plan_labels,
    record_label_items,
    record_table_cells,
    stroke,
)
from core.visualization.report import write_report
from core.visualization.scene import spot_world
from orchestrator.config import build_pipeline
from orchestrator.store import ArtifactStore
from schemas.association import Association, Associations
from schemas.ilu import IdentificationMethod, ILURecord, ILURecords
from schemas.vision import Instance, Instances, TextSpots
from tests.builders import make_box, make_spot

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture()
def fixture_run(tmp_path):
    pipeline = build_pipeline(REPO_ROOT / "configs" / "pipeline.yaml", base_dir=REPO_ROOT)
    store = ArtifactStore(tmp_path / "runs", "viz-run")
    manifest = pipeline.run(store)
    assert manifest.status == "success"
    return store.run_dir


def test_overlay_adds_annotation_and_table(fixture_run):
    artifacts = load_run(fixture_run, base_dir=REPO_ROOT)
    image = cv2.imread(str(artifacts.image_path))
    assert image is not None

    overlay = build_overlay(
        image,
        artifacts.records,
        text_spots=artifacts.text_spots,
        associations=artifacts.associations,
        title="test title",
    )

    assert overlay.shape[1] == image.shape[1]
    assert overlay.shape[0] > image.shape[0]  # table strip appended below
    # boxes, badges and OCR quads painted over the source pixels
    assert (overlay[: image.shape[0]] != image).any()
    # table strip starts with its header band (row background follows below)
    assert (overlay[image.shape[0]] == 48).all()


def test_draw_seg_masks_tints_inside_only():
    # synthetic triangle: interior pixels blend toward the mask colour, a far
    # pixel outside the polygon stays untouched
    image = np.zeros((100, 100, 3), np.uint8)
    instances = Instances(
        image_path="img.png",
        instances=[
            Instance(
                instance_id="seg-0",
                label="container",
                confidence=0.9,
                bbox_px=(10.0, 10.0, 60.0, 60.0),
                polygon_px=[(10.0, 10.0), (60.0, 10.0), (35.0, 60.0)],
            )
        ],
    )

    out = draw_seg_masks(image, instances)

    assert (out[30, 35] != image[30, 35]).any()  # interior changed
    assert (out[90, 90] == image[90, 90]).all()  # outside unchanged


def test_draw_seg_masks_use_matched_box_colour():
    # matched mask tints toward its box colour, an unmatched one stays grey
    image = np.zeros((100, 200, 3), np.uint8)
    tri = [(10.0, 10.0), (60.0, 10.0), (35.0, 60.0)]
    instances = Instances(
        image_path="img.png",
        instances=[
            Instance(instance_id="seg-0", label="container", confidence=0.9,
                     bbox_px=(10.0, 10.0, 60.0, 60.0), polygon_px=tri),
            Instance(instance_id="seg-1", label="container", confidence=0.9,
                     bbox_px=(110.0, 10.0, 160.0, 60.0),
                     polygon_px=[(x + 100.0, y) for x, y in tri]),
        ],
    )
    red = (0, 0, 255)
    out = draw_seg_masks(image, instances, {"seg-0": red})

    matched, unmatched = out[30, 35], out[30, 135]
    assert matched[2] > 0 and matched[0] == 0 and matched[1] == 0
    assert unmatched[0] == unmatched[1] == unmatched[2] > 0


def test_draw_seg_masks_none_and_empty_are_noops():
    image = np.zeros((50, 50, 3), np.uint8)

    assert draw_seg_masks(image, None) is image
    empty = Instances(image_path="img.png", instances=[])
    assert draw_seg_masks(image, empty) is image


def test_overlay_with_instances_draws_masks_and_title(fixture_run):
    artifacts = load_run(fixture_run, base_dir=REPO_ROOT)
    image = cv2.imread(str(artifacts.image_path))
    instances = Instances(
        image_path=artifacts.records.image_path,
        instances=[
            Instance(
                instance_id="seg-0",
                label="container",
                confidence=0.9,
                bbox_px=(10.0, 10.0, 60.0, 60.0),
                polygon_px=[(10.0, 10.0), (60.0, 10.0), (35.0, 60.0)],
            )
        ],
    )

    overlay = build_overlay(
        image,
        artifacts.records,
        text_spots=artifacts.text_spots,
        associations=artifacts.associations,
        instances=instances,
        title="with masks",
    )

    assert overlay.shape[1] == image.shape[1]
    assert overlay.shape[0] > image.shape[0]
    # the mask polygon region is tinted even where no record wireframe sits
    assert (overlay[30, 35] != image[30, 35]).any()


def test_labels_default_to_id_badges():
    records = [
        ILURecord(
            ilu_id="box-A",
            category="container",
            iso_code="BMOU2372713",
            size_class="40",
            identification_method=IdentificationMethod.code,
        ),
        ILURecord(
            ilu_id="box-B",
            category="trailer",
            identification_method=IdentificationMethod.embedding_rank,
        ),
    ]

    items = record_label_items(records)

    assert all(item.badge for item in items)
    assert [item.text for item in items] == ["A", "B"]  # short id after the hyphen
    assert all(item.sub is None for item in items)


def test_badges_fall_back_to_full_id_on_collisions():
    records = [
        ILURecord(
            ilu_id=ilu_id,
            category="container",
            identification_method=IdentificationMethod.unknown,
        )
        for ilu_id in ("det-1", "box-1")
    ]

    items = record_label_items(records)

    assert [item.text for item in items] == ["det-1", "box-1"]


def test_scene_from_fixture_run(fixture_run, tmp_path):
    artifacts = load_run(fixture_run, base_dir=REPO_ROOT)
    fig = plot_scene(
        artifacts.records, artifacts.world_by_id, artifacts.camera, title="scene"
    )
    assert fig is not None
    # fixture run has no pose backend output: centre markers only, no camera
    assert len(fig.data) == len(artifacts.records.records)
    assert all(trace.type == "scatter3d" for trace in fig.data)

    path = write_html(fig, tmp_path / "scene.html")
    assert "scatter3d" in path.read_text()


def test_scene_hover_includes_ocr(fixture_run):
    artifacts = load_run(fixture_run, base_dir=REPO_ROOT)
    fig = plot_scene(
        artifacts.records,
        artifacts.world_by_id,
        artifacts.camera,
        text_spots=artifacts.text_spots,
        associations=artifacts.associations,
    )
    assert fig is not None
    hover_parts: list[str] = []
    for trace in fig.data:
        hover = trace.hovertext
        if hover is None:
            continue
        hover_parts.append(hover if isinstance(hover, str) else " ".join(hover))
    hovers = " ".join(hover_parts)
    # box-A is associated with the BMOU code and the 45G1 size-code spots
    assert "text read: " in hovers
    assert "BMOU2372713 (94%)" in hovers


def test_spot_world_lands_on_box():
    # camera at the origin looking +z; a 1x1x1 box from z=2..3 centred on the axis;
    # a spot at the image centre must hit the box's near face at z=2
    camera = {
        "r_cw": np.eye(3).tolist(),
        "cam": [0.0, 0.0, 0.0],
        "K": [[100.0, 0.0, 50.0], [0.0, 100.0, 50.0], [0.0, 0.0, 1.0]],
        "image_size": [100, 100],
    }
    corners = np.array(
        [
            (-0.5, -0.5, 2.0), (-0.5, -0.5, 3.0),
            (-0.5, 0.5, 3.0), (-0.5, 0.5, 2.0),
            (0.5, -0.5, 2.0), (0.5, -0.5, 3.0),
            (0.5, 0.5, 3.0), (0.5, 0.5, 2.0),
        ]
    )

    hit = spot_world(camera, (50.0, 50.0), corners)

    assert hit is not None
    assert np.allclose(hit, (0.0, 0.0, 2.0), atol=1e-6)


def test_labels_avoid_ocr_quads():
    # the badge's default spot (above the box top) sits inside an OCR quad rect
    records = [
        ILURecord(
            ilu_id="box-A",
            category="container",
            size_class="40",
            identification_method=IdentificationMethod.code,
            pose=make_box(box_id="box-A", x0=100, y0=100, x1=610, y1=500),
        )
    ]
    lw, fs, tf = stroke(np.zeros((700, 800, 3), np.uint8))
    obstacle = (100, 30, 620, 95)

    placements = plan_labels(
        800, 700, record_label_items(records), "title", lw, fs, tf,
        obstacles=[obstacle],
    )

    assert len(placements) == 1
    assert not _overlaps(placements[0].rect, [obstacle])


def test_scene_iso_tags_and_spot_markers():
    # synthetic geometry: camera at the origin, box at z=2..3, spot at image centre
    record = ILURecord(
        ilu_id="box-A",
        category="container",
        size_class="40",
        iso_code="BMOU2372713",
        identification_method=IdentificationMethod.code,
        pose=make_box(box_id="box-A"),
    )
    records = ILURecords(image_path="img.png", records=[record])
    corners = np.array(
        [
            (-0.5, -0.5, 2.0), (-0.5, -0.5, 3.0),
            (-0.5, 0.5, 3.0), (-0.5, 0.5, 2.0),
            (0.5, -0.5, 2.0), (0.5, -0.5, 3.0),
            (0.5, 0.5, 3.0), (0.5, 0.5, 2.0),
        ]
    )
    camera = {
        "r_cw": np.eye(3).tolist(),
        "cam": [0.0, 0.0, 0.0],
        "K": [[100.0, 0.0, 50.0], [0.0, 100.0, 50.0], [0.0, 0.0, 1.0]],
        "image_size": [100, 100],
    }
    spots = TextSpots(image_path="img.png", spots=[make_spot(center=(50.0, 50.0))])
    associations = Associations(
        associations=[Association(pose_box_id="box-A", text_spot_indices=[0])]
    )

    fig = plot_scene(
        records,
        {"box-A": corners},
        camera,
        text_spots=spots,
        associations=associations,
    )

    assert fig is not None
    by_name = {trace.name: trace for trace in fig.data}
    tag = by_name["iso codes"]
    assert list(tag.text) == ["BMOU2372713"]
    assert np.allclose([tag.x[0], tag.y[0], tag.z[0]], (0.0, 0.0, 3.0))  # top centre
    marker = by_name["text spots"]
    assert len(marker.x) == 1
    assert np.allclose(  # ray through the quad centre hits the near face
        [marker.x[0], marker.y[0], marker.z[0]], (0.0, 0.0, 2.0)
    )
    hover = by_name["ID read"].hovertext
    assert "text read: BMOU2372713 (90%)" in hover
    assert "<b>BMOU 237271 3</b>" in hover
    # the face mesh carries the same hover, so the whole box is hoverable
    mesh = next(t for t in fig.data if t.type == "mesh3d")
    assert mesh.hovertext == hover


def test_ocr_cell_items_wrap_without_loss():
    items = [f"TEXT{i:04d} 0.9{i}" for i in range(8)]

    lines = _wrap_items(items, 0.5, 1, 140)

    assert len(lines) > 1
    assert ", ".join(lines) == ", ".join(items)  # wrapping never drops an item
    assert all(
        cv2.getTextSize(line, FONT, 0.5, 1)[0][0] <= 140 for line in lines
    )


def test_record_table_lists_details(fixture_run):
    artifacts = load_run(fixture_run, base_dir=REPO_ROOT)

    headers, rows = record_table_cells(
        artifacts.records.records, artifacts.text_spots, artifacts.associations
    )

    assert headers[0] == "id" and "OCR texts" in headers
    by_id = {row[0]: row for row in rows}
    box_a = by_id["box-A"]
    assert box_a[3] == "BMOU2372713"  # ISO column
    assert box_a[4] == "code"  # ident method
    assert box_a[9] == "2"  # associated spots
    assert "BMOU2372713 0.94" in box_a[10] and "45G1 0.87" in box_a[10]
    # box-B has no text associations
    assert by_id["box-B"][9] == "0" and by_id["box-B"][10] == "—"


def test_report_lists_records(fixture_run, tmp_path):
    artifacts = load_run(fixture_run, base_dir=REPO_ROOT)
    html = build_report(
        artifacts.records,
        overlay_jpeg=b"\xff\xd8\xff\xd9",
        links={"3D scene": "scene.html"},
        associations=artifacts.associations,
        text_spots=artifacts.text_spots,
        title="report title",
    )
    assert "box-A" in html and "box-B" in html
    assert "BMOU2372713" in html
    assert "embedding_rank" in html
    assert "OCR texts" in html
    assert "<table>" in html
    assert "data:image/jpeg;base64" in html
    assert 'href="scene.html"' in html

    path = write_report(html, tmp_path / "report.html")
    assert path.exists()


def test_label_placement_never_overlaps():
    # stacked boxes compete for the same spot; the planner must separate them
    records = [
        ILURecord(
            ilu_id=f"box-{i}",
            category="container",
            size_class="20",
            identification_method=IdentificationMethod.unknown,
            pose=make_box(box_id=f"box-{i}", x0=1200, y0=800, x1=1700, y1=1300),
            confidences={"pose": 0.9},
        )
        for i in range(8)
    ]
    lw, fs, tf = stroke(np.zeros((2160, 3840, 3), np.uint8))

    # worst case: verbose full labels
    placements = plan_labels(
        3840, 2160, record_label_items(records, "all"), "title", lw, fs, tf
    )

    rects = [placement.rect for placement in placements]
    assert len(rects) == len(records)
    for i, rect in enumerate(rects):
        for other in rects[i + 1 :]:
            assert not _overlaps(rect, [other])


def test_load_run_reads_instances_artifact(fixture_run):
    # the fixture pipeline writes its fixture masks
    artifacts = load_run(fixture_run, base_dir=REPO_ROOT)
    assert artifacts.instances is not None
    assert [i.instance_id for i in artifacts.instances.instances] == ["seg-0", "seg-1"]

    # runs from before instanceseg was mandatory have no artifact: loads as None
    seg_path = fixture_run / "instanceseg" / "instances.json"
    seg_path.unlink()
    assert load_run(fixture_run, base_dir=REPO_ROOT).instances is None

    # drop a minimal instances.json where load_run looks for it
    seg_path.write_text(
        json.dumps(
            {
                "schema_version": "1",
                "image_path": str(artifacts.image_path),
                "instances": [
                    {
                        "instance_id": "seg-0",
                        "label": "container",
                        "confidence": 0.9,
                        "bbox_px": [10.0, 10.0, 60.0, 60.0],
                        "polygon_px": [[10.0, 10.0], [60.0, 10.0], [35.0, 60.0]],
                    }
                ],
            }
        )
    )
    reloaded = load_run(fixture_run, base_dir=REPO_ROOT)
    assert reloaded.instances is not None
    assert len(reloaded.instances.instances) == 1
    assert reloaded.instances.instances[0].label == "container"


def test_find_latest_run_picks_newest_successful(tmp_path):
    runs = tmp_path / "runs"
    for run_id, status in (("20260101-000000-a", "success"), ("20260102-000000-b", "failed")):
        run_dir = runs / run_id
        run_dir.mkdir(parents=True)
        (run_dir / "manifest.json").write_text(json.dumps({"status": status}))

    assert find_latest_run(runs).name == "20260101-000000-a"

    (runs / "20260101-000000-a" / "manifest.json").write_text(
        json.dumps({"status": "failed"})
    )
    with pytest.raises(FileNotFoundError):
        find_latest_run(runs)


def test_visualize_run_cli(fixture_run, tmp_path):
    out_dir = tmp_path / "out"
    proc = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "tools" / "visualize_run.py"),
            "--runs-root",
            str(fixture_run.parent),
            "--run-id",
            fixture_run.name,
            "--out",
            str(out_dir),
        ],
        capture_output=True,
        text=True,
        cwd=str(REPO_ROOT),
    )
    assert proc.returncode == 0, proc.stderr
    assert (out_dir / "overlay.jpg").exists()
    assert (out_dir / "report.html").exists()
    assert (out_dir / "scene.html").exists()
    assert (out_dir / "overlay.jpg").stat().st_size > 0
