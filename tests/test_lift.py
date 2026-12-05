"""2D pose + 3D lift: PnP after identify, sized by the ISO size/type code.

The pose backend is never run: `subprocess.run` is replaced by a fake that
mimics `pipeline/run.py` — detection only without camera arguments, and
`--detections ... --types ...` PnP on saved detections (keeps detection order,
applies the hints like the backend, writes detections.json + boxes.json).
"""

import json
import subprocess
from pathlib import Path

import pytest

from core.visualization import load_pose_raw
from orchestrator.stage import StageContext
from orchestrator.stages import pose as pose_mod
from orchestrator.stages.lift import (
    LiftStage,
    PassthroughLiftStage,
    plan_hints,
    pose_size_for_length,
)
from orchestrator.stages.pose import PoseBackendStage, backend_source_files
from orchestrator.store import ArtifactStore
from schemas.identification import IdentifiedILU, IdentifiedILUs, IdSizeType
from schemas.image import CameraExtrinsics, CameraIntrinsics, CameraModel, ImageRef
from schemas.vision import LiftNotes, PoseBoxes
from tests.builders import make_box, make_poseboxes

LEN_20 = 6.058
LEN_40 = 12.192
LEN_45 = 13.716
LENGTH_BY_SIZE = {"20": LEN_20, "40": LEN_40}


def _det(x0: float, y0: float) -> dict:
    uv = [[x0, y0], [x0 + 100, y0], [x0 + 100, y0 + 50], [x0, y0 + 50],
          [x0 + 5, y0 + 5], [x0 + 95, y0 + 5], [x0 + 95, y0 + 45], [x0 + 5, y0 + 45]]
    return {
        "cls": "container",
        "conf": 0.9,
        "bbox_xyxy": [x0 - 1, y0 - 1, x0 + 101, y0 + 51],
        "uv": uv,
        "kpt_conf": [0.9] * 8,
        "visible": [True] * 7 + [False],
        "sizes": ["20", "40"],
        "type_hint": None,
    }


def _world(length: float, x_offset: float) -> list[list[float]]:
    x0, x1 = x_offset, x_offset + length
    return [[x0, 0, 0], [x1, 0, 0], [x1, 2.44, 0], [x0, 2.44, 0],
            [x0, 0, 2.59], [x1, 0, 2.59], [x1, 2.44, 2.59], [x0, 2.44, 2.59]]


# Two detections whose boxes overlap: det-1's corner mean lies inside det-0's
# detection box. Without hints the backend guesses det-0 = 40 ft, det-1 = 20 ft.
DETS = {"image": "img.png", "size": [3840, 2160], "detections": [_det(100, 100), _det(150, 110)]}
GUESSES = ["40", "20"]


def _anchor(det: dict) -> tuple[float, float]:
    pts = [p for p, v in zip(det["uv"], det["visible"]) if v]
    return sum(p[0] for p in pts) / len(pts), sum(p[1] for p in pts) / len(pts)


class FakeBackend:
    """Stands in for `uv run pipeline/run.py` in the pose backend directory."""

    def __init__(self, apply_hints: bool = True, drop_last: bool = False):
        self.calls: list[list[str]] = []
        self.types: list[dict] | None = None
        self.apply_hints = apply_hints
        self.drop_last = drop_last

    def __call__(self, cmd, cwd=None, **kwargs):
        self.calls.append(list(cmd))
        out = Path(cmd[cmd.index("--out") + 1]) / Path(cmd[3]).stem
        out.mkdir(parents=True, exist_ok=True)
        if "--detections" not in cmd:  # pose: detection only
            assert not any(a.startswith("--cam") for a in cmd)
            (out / "detections.json").write_text(json.dumps(DETS))
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        dets = json.loads(Path(cmd[cmd.index("--detections") + 1]).read_text())
        self.types = json.loads(Path(cmd[cmd.index("--types") + 1]).read_text())
        if self.drop_last:
            dets["detections"] = dets["detections"][:-1]
        sizes = list(GUESSES)
        for i, det in enumerate(dets["detections"]):
            ax, ay = _anchor(det)
            for hint in self.types:
                x1, y1, x2, y2 = hint["bbox"]
                if self.apply_hints and x1 <= ax <= x2 and y1 <= ay <= y2:
                    det["type_hint"] = hint["type"]
                    det["sizes"] = [hint["type"]]
                    sizes[i] = hint["type"]
                    break
        boxes = {
            "image": "img.png",
            "method": "upright-tier",
            "camera": {"r_cw": [[1, 0, 0], [0, 1, 0], [0, 0, 1]], "cam": [0, 0, 10],
                       "K": [[1, 0, 0], [0, 1, 0], [0, 0, 1]], "image_size": [3840, 2160]},
            "boxes": [
                {"cls": "container", "size": size, "type_hint": d["type_hint"],
                 "uv": d["uv"], "visible": d["visible"],
                 "world": _world(LENGTH_BY_SIZE[size], 20.0 * i)}
                for i, (d, size) in enumerate(zip(dets["detections"], sizes))
            ],
        }
        (out / "detections.json").write_text(json.dumps(dets))
        (out / "boxes.json").write_text(json.dumps(boxes))
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")


def _identified(*entries: tuple[str, str | None, float | None]) -> IdentifiedILUs:
    return IdentifiedILUs(
        image_path="img.png",
        results=[
            IdentifiedILU(
                ilu_id=box_id,
                ilu_type="container",
                size_type=IdSizeType(code=code, length_m=length) if code else None,
            )
            for box_id, code, length in entries
        ],
    )


@pytest.fixture
def run_env(tmp_path, monkeypatch):
    """A store with load_image + the 2D pose stage (fake backend) done."""
    backend = tmp_path / "backend"
    (backend / "pnp").mkdir(parents=True)
    (backend / "pnp" / "config.py").write_text("BOX_SIZES = {}\n")
    image = tmp_path / "img.png"
    image.write_bytes(b"not really a png")
    monkeypatch.setattr(pose_mod.shutil, "which", lambda name: "uv")
    fake = FakeBackend()
    monkeypatch.setattr(pose_mod.subprocess, "run", fake)

    store = ArtifactStore(tmp_path / "runs", "r")
    ref = ImageRef(
        path=str(image),
        camera=CameraModel(
            intrinsics=CameraIntrinsics(fx=5000, fy=5000, cx=1920, cy=1080, width=3840, height=2160),
            extrinsics=CameraExtrinsics(position_m=(1.0, 2.0, 3.0), rotation_euler_deg=(40.0, 0.0, 90.0)),
        ),
    )
    store.write_model("load_image", "image_ref", ref)
    pose_cfg = {"backend_dir": str(backend), "_base_dir": str(tmp_path)}
    PoseBackendStage().run(StageContext(
        store=store, stage_name="pose", cfg=pose_cfg,
        inputs={"image": store.path_for("load_image", "image_ref")},
    ))
    lift_cfg = {**pose_cfg, "method": "upright-tier", "min_corners": 2}
    return store, lift_cfg, fake


def _run_lift(store, cfg, identified=None):
    inputs = {
        "image": store.path_for("load_image", "image_ref"),
        "pose_boxes": store.path_for("pose", "pose_boxes"),
        "detections": store.path_for("pose", "detections"),
    }
    if identified is not None:
        store.write_model("identify", "ilu_ids", identified)
        inputs["ilu_ids"] = store.path_for("identify", "ilu_ids")
    LiftStage().run(StageContext(store=store, stage_name="lift", cfg=cfg, inputs=inputs))
    return (
        store.read_model("lift", "pose_boxes", PoseBoxes),
        store.read_model("lift", "lift_notes", LiftNotes),
    )


def test_pose_size_for_length():
    assert pose_size_for_length(LEN_20) == "20"
    assert pose_size_for_length(LEN_40) == "40"
    assert pose_size_for_length(12.19) == "40"
    assert pose_size_for_length(LEN_45) is None  # 45 ft L5G1
    assert pose_size_for_length(9.125) is None  # 30 ft
    assert pose_size_for_length(None) is None


def test_plan_hints_for_20_40_codes_only():
    boxes = make_poseboxes([
        make_box("b0", 0, 0, 100, 50, size_class="unknown"),
        make_box("b1", 200, 0, 300, 50, size_class="unknown"),
        make_box("b2", 400, 0, 500, 50, size_class="unknown"),
        make_box("b3", 600, 0, 700, 50, size_class="unknown"),
        make_box("b4", 800, 0, 900, 50, size_class="trailer"),
        make_box("b5", 1000, 0, 1100, 50, size_class="unknown"),
    ])
    identified = _identified(
        ("b0", "22G1", LEN_20),
        ("b1", "45G1", LEN_40),
        ("b2", "L5G1", LEN_45),  # 45 ft -> skipped
        ("b3", None, None),  # no size type -> no note
        ("b4", "22G1", LEN_20),  # trailer -> skipped
    )  # b5 has no identify result at all
    hints, notes = plan_hints(boxes, identified)
    assert {i: h["type"] for i, h in hints.items()} == {0: "20", 1: "40"}
    x1, y1, x2, y2 = hints[0]["bbox"]
    assert x1 < 50 < x2 and y1 < 25 < y2  # around b0's corner mean, tiny
    assert x2 - x1 < 10
    by_id = {n.box_id: n for n in notes}
    assert set(by_id) == {"b0", "b1", "b2", "b4"}
    assert by_id["b0"].action == "used" and by_id["b1"].action == "used"
    assert by_id["b2"].action == "skipped" and by_id["b2"].code_size is None
    assert by_id["b4"].action == "skipped" and "trailer" in by_id["b4"].reason
    assert plan_hints(boxes, None) == ({}, [])


def test_pose_is_2d_only(run_env):
    store, _, fake = run_env
    cmd = fake.calls[0]
    assert "--weights" in cmd
    for flag in ("--method", "--min-corners", "--f=", "--cx=", "--cam=", "--rot="):
        assert not any(a.startswith(flag) for a in cmd), flag
    boxes = store.read_model("pose", "pose_boxes", PoseBoxes)
    assert [b.box_id for b in boxes.boxes] == ["det-0", "det-1"]
    assert all(b.size_class == "unknown" and b.center_m is None for b in boxes.boxes)
    assert all(b.method == "yolo" for b in boxes.boxes)
    assert boxes.boxes[0].bbox_px == pytest.approx((99, 99, 201, 151))
    assert json.loads(store.path_for("pose", "detections").read_text()) == DETS


def test_lift_without_codes_uses_the_guess(run_env):
    store, cfg, fake = run_env
    boxes, notes = _run_lift(store, cfg)
    assert len(fake.calls) == 2  # pose + one lift call
    assert fake.types == []
    assert [b.box_id for b in boxes.boxes] == ["det-0", "det-1"]
    assert [b.size_class for b in boxes.boxes] == GUESSES
    assert all(b.size_source == "pose" for b in boxes.boxes)
    assert all(b.center_m is not None for b in boxes.boxes)
    assert notes.n_hints == 0 and notes.notes == []


def test_lift_command(run_env):
    store, cfg, fake = run_env
    _run_lift(store, cfg, _identified(("det-0", "22G1", LEN_20)))
    cmd = fake.calls[-1]
    assert cmd[:3] == ["uv", "run", "pipeline/run.py"]
    assert cmd[cmd.index("--detections") + 1] == str(store.path_for("pose", "detections"))
    assert cmd[cmd.index("--types") + 1] == str(store.stage_dir("lift") / "raw" / "types.json")
    assert cmd[cmd.index("--out") + 1] == str(store.stage_dir("lift") / "raw")
    assert cmd[cmd.index("--method") + 1] == "upright-tier"
    assert cmd[cmd.index("--min-corners") + 1] == "2"
    assert "--cam=1.0,2.0,3.0" in cmd and "--rot=40.0,0.0,90.0" in cmd
    assert "--f=5000.0,5000.0" in cmd and "--cx=1920.0" in cmd and "--cy=1080.0" in cmd
    assert "--weights" not in cmd
    assert "--box-sizes" not in cmd  # backend default (ISO) unless configured


def test_lift_box_sizes_passed_through(run_env):
    store, cfg, fake = run_env
    _run_lift(store, {**cfg, "box_sizes": "v2"}, _identified(("det-0", "22G1", LEN_20)))
    cmd = fake.calls[-1]
    assert cmd[cmd.index("--box-sizes") + 1] == "v2"


def test_contradicting_code_sizes_the_box(run_env):
    store, cfg, fake = run_env
    boxes, notes = _run_lift(store, cfg, _identified(("det-0", "22G1", LEN_20)))
    assert [h["type"] for h in fake.types] == ["20"]
    first, second = boxes.boxes
    assert [b.box_id for b in boxes.boxes] == ["det-0", "det-1"]
    assert first.size_class == "20" and first.size_source == "type_code"
    assert first.center_m == pytest.approx((LEN_20 / 2, 1.22, 1.295))
    assert second.size_class == "20" and second.size_source == "pose"  # the guess
    assert notes.n_hints == 1
    assert notes.notes[0].action == "used" and notes.notes[0].code_size == "20"
    # The hint must not leak to det-1, whose corner mean lies inside det-0's box.
    raw = json.loads((store.stage_dir("lift") / "raw" / "img" / "detections.json").read_text())
    assert [d["type_hint"] for d in raw["detections"]] == ["20", None]


def test_45ft_and_missing_codes_keep_the_guess(run_env):
    store, cfg, fake = run_env
    boxes, notes = _run_lift(
        store, cfg, _identified(("det-0", "L5G1", LEN_45), ("det-1", None, None))
    )
    assert fake.types == []
    assert [b.size_class for b in boxes.boxes] == GUESSES
    assert all(b.size_source == "pose" for b in boxes.boxes)
    assert [(n.box_id, n.action) for n in notes.notes] == [("det-0", "skipped")]


def test_use_type_codes_false_is_guess_only(run_env):
    store, cfg, fake = run_env
    boxes, notes = _run_lift(
        store, {**cfg, "use_type_codes": False}, _identified(("det-0", "22G1", LEN_20))
    )
    assert fake.types == []
    assert [b.size_class for b in boxes.boxes] == GUESSES
    assert all(b.size_source == "pose" for b in boxes.boxes)
    assert notes.use_type_codes is False and notes.n_hints == 0
    assert notes.notes[0].action == "skipped"
    assert notes.notes[0].code_size == "20"
    assert "use_type_codes" in notes.notes[0].reason


def test_hint_not_applied_is_recorded(run_env, monkeypatch):
    store, cfg, _ = run_env
    monkeypatch.setattr(pose_mod.subprocess, "run", FakeBackend(apply_hints=False))
    boxes, notes = _run_lift(store, cfg, _identified(("det-0", "22G1", LEN_20)))
    assert boxes.boxes[0].size_class == "40" and boxes.boxes[0].size_source == "pose"
    assert notes.notes[0].action == "not_applied"


def test_detection_count_mismatch_raises(run_env, monkeypatch):
    store, cfg, _ = run_env
    monkeypatch.setattr(pose_mod.subprocess, "run", FakeBackend(drop_last=True))
    with pytest.raises(RuntimeError, match="detection order"):
        _run_lift(store, cfg)


def test_load_pose_raw_reads_lift_output(run_env):
    store, cfg, _ = run_env
    _run_lift(store, cfg, _identified(("det-0", "22G1", LEN_20)))
    world, camera = load_pose_raw(store.run_dir)
    assert camera is not None
    assert world["det-0"][:, 0].max() == pytest.approx(LEN_20)
    assert world["det-1"][:, 0].max() == pytest.approx(20.0 + LEN_20)


def test_backend_source_files_are_cache_inputs(run_env):
    _, cfg, _ = run_env
    files = backend_source_files(cfg)
    assert list(files) == ["src:pnp/config.py"]
    assert PoseBackendStage().cache_files(cfg)["src:pnp/config.py"] == files["src:pnp/config.py"]
    assert LiftStage().cache_files(cfg) == files


def test_passthrough_lift_keeps_boxes_and_writes_notes(tmp_path):
    store = ArtifactStore(tmp_path / "runs", "r")
    boxes = make_poseboxes([
        make_box("box-A", 0, 0, 100, 50, size_class="40"),
        make_box("box-B", 200, 0, 300, 50, size_class="40"),
    ])
    store.write_model("poseboxes", "pose_boxes", boxes)
    store.write_model(
        "identify", "ilu_ids", _identified(("box-A", "45G1", LEN_40), ("box-B", "22G1", LEN_20))
    )
    PassthroughLiftStage().run(StageContext(
        store=store, stage_name="lift", cfg={},
        inputs={"pose_boxes": store.path_for("poseboxes", "pose_boxes"),
                "ilu_ids": store.path_for("identify", "ilu_ids")},
    ))
    assert store.read_model("lift", "pose_boxes", PoseBoxes) == boxes
    notes = store.read_model("lift", "lift_notes", LiftNotes)
    assert [(n.box_id, n.action) for n in notes.notes] == [
        ("box-A", "agrees"), ("box-B", "not_applied")
    ]
