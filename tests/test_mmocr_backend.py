import importlib.util
import json
import os
import sys
import types
from pathlib import Path

import pytest

from orchestrator.stage import StageContext
from orchestrator.stages.mmocr_backend import MmocrBackendStage, text_spots_from_runner
from orchestrator.store import ArtifactStore
from schemas.image import ImageRef
from schemas.vision import TextSpots

REPO_ROOT = Path(__file__).resolve().parents[1]
DRONE_IMAGE = (
    REPO_ROOT
    / ".."
    / "ilu-pose-estimation"
    / "datasets"
    / "synthetic-data-generation"
    / "v3_drone_0"
    / "rgb.jpg"
)

CANNED_RUNNER = {
    "image": "img.png",
    "spots": [
        {
            "quad": [[0.0, 0.0], [100.0, 0.0], [100.0, 20.0], [0.0, 20.0]],
            "text": "BMOU2372713",
            "det_score": 0.9,
            "rec_score": 0.95,
            "score": 0.855,
        },
        {
            "quad": [[0.0, 50.0], [60.0, 50.0], [60.0, 70.0], [0.0, 70.0]],
            "text": "COSCO",
            "det_score": 0.8,
            "rec_score": 0.9,
            "score": 0.72,
        },
    ],
}


def test_runner_output_translation():
    result = text_spots_from_runner(CANNED_RUNNER, "img.png")
    assert len(result.spots) == 2
    first, second = result.spots
    assert first.text == "BMOU2372713"
    assert first.text_type == "id_iso6346"
    assert first.confidence == pytest.approx(0.855)
    assert first.quad[0] == (0.0, 0.0)
    assert second.text_type == "unknown"


@pytest.mark.skipif(
    os.environ.get("RUN_BACKEND_TESTS") != "1",
    reason="needs GPU + mmocr backend (set RUN_BACKEND_TESTS=1)",
)
def test_mmocr_backend_on_drone_scene(tmp_path):
    store = ArtifactStore(tmp_path / "runs", "mmocr-test")
    store.write_model("input", "image_ref", ImageRef(path=str(DRONE_IMAGE)))
    ctx = StageContext(
        store=store,
        stage_name="textspots",
        cfg={
            "backend_dir": str(REPO_ROOT / ".." / "mmocr"),
            "_base_dir": str(REPO_ROOT),
        },
        inputs={"image": store.path_for("input", "image_ref")},
    )
    MmocrBackendStage().run(ctx)
    spots = store.read_model("textspots", "text_spots", TextSpots)
    assert len(spots.spots) > 0
    assert all(len(s.quad) == 4 for s in spots.spots)
    assert all(0.0 <= s.confidence <= 1.0 for s in spots.spots)
    assert any(s.text for s in spots.spots)


def _load_runner():
    spec = importlib.util.spec_from_file_location(
        "mmocr_runner_under_test", REPO_ROOT / "tools" / "mmocr_runner.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


CHARS_AB = [
    {"c": "A", "p": 0.9, "alts": [["4", 0.05], ["R", 0.02], ["H", 0.01]]},
    {"c": "B", "p": 0.55, "alts": [["8", 0.4]]},
]


def test_runner_build_chars():
    runner = _load_runner()
    chars = runner.build_chars(
        "AB",
        [0.9, 0.55],
        [[["4", 0.05], ["R", 0.02], ["H", 0.01], ["X", 0.001]], [["8", 0.4]]],
    )
    assert chars == CHARS_AB  # alts capped at 3
    # CTC-style recognizer: scores but no alternatives
    assert runner.build_chars("AB", [0.9, 0.55], None) == [
        {"c": "A", "p": 0.9, "alts": []},
        {"c": "B", "p": 0.55, "alts": []},
    ]
    assert runner.build_chars("AB", None, None) is None
    assert runner.build_chars("AB", [0.9], None) is None  # misaligned
    assert runner.build_chars("AB", [0.9, 0.5], [[]]) is None
    # float noise is clamped into [0, 1]
    assert runner.build_chars("A", [1.0000001], [[["4", -1e-9]]]) == [
        {"c": "A", "p": 1.0, "alts": [["4", 0.0]]}
    ]


def _fake_mmocr(monkeypatch, prediction):
    class FakeInferencer:
        def __init__(self, **kwargs):
            pass

        def __call__(self, image, batch_size=1):
            return {"predictions": [prediction]}

    apis = types.ModuleType("mmocr.apis")
    inferencers = types.ModuleType("mmocr.apis.inferencers")
    inferencers.MMOCRInferencer = FakeInferencer
    utils = types.ModuleType("mmocr.utils")
    utils.poly2bbox = lambda poly: [min(poly[0::2]), min(poly[1::2]), max(poly[0::2]), max(poly[1::2])]
    utils.bbox2poly = lambda b: [b[0], b[1], b[2], b[1], b[2], b[3], b[0], b[3]]
    monkeypatch.setitem(sys.modules, "mmocr", types.ModuleType("mmocr"))
    monkeypatch.setitem(sys.modules, "mmocr.apis", apis)
    monkeypatch.setitem(sys.modules, "mmocr.apis.inferencers", inferencers)
    monkeypatch.setitem(sys.modules, "mmocr.utils", utils)


def _run_runner(monkeypatch, tmp_path, prediction) -> dict:
    _fake_mmocr(monkeypatch, prediction)
    out = tmp_path / "ocr.json"
    runner = _load_runner()
    monkeypatch.setattr(sys, "argv", ["mmocr_runner.py", "--image", "img.png", "--out", str(out)])
    assert runner.main() == 0
    return json.loads(out.read_text())


POLYS = [[0.0, 0.0, 10.0, 0.0, 10.0, 5.0, 0.0, 5.0], [0.0, 10.0, 8.0, 10.0, 8.0, 15.0, 0.0, 15.0]]


def test_runner_writes_chars_from_inferencer(monkeypatch, tmp_path):
    data = _run_runner(
        monkeypatch,
        tmp_path,
        {
            "det_polygons": POLYS,
            "det_scores": [0.9, 0.8],
            "rec_texts": ["AB", "C"],
            "rec_scores": [0.725, 0.7],
            "rec_char_scores": [[0.9, 0.55], [0.7]],
            "rec_char_alts": [[[["4", 0.05], ["R", 0.02], ["H", 0.01]], [["8", 0.4]]], [[]]],
        },
    )
    first, second = data["spots"]
    assert first["text"] == "AB"
    assert first["chars"] == CHARS_AB
    assert second["chars"] == [{"c": "C", "p": 0.7, "alts": []}]
    spots = text_spots_from_runner(data, "img.png")
    assert [c.c for c in spots.spots[0].chars] == ["A", "B"]


def test_runner_without_char_scores(monkeypatch, tmp_path):
    """An mmocr checkout without rec_char_scores: no chars field at all."""
    data = _run_runner(
        monkeypatch,
        tmp_path,
        {
            "det_polygons": POLYS[:1],
            "det_scores": [0.9],
            "rec_texts": ["AB"],
            "rec_scores": [0.725],
        },
    )
    assert "chars" not in data["spots"][0]
    assert text_spots_from_runner(data, "img.png").spots[0].chars is None


def test_runner_output_translation_with_chars():
    data = {
        "image": "img.png",
        "spots": [
            {**CANNED_RUNNER["spots"][1], "text": "AB", "chars": CHARS_AB},
            # whitespace stripped from text: its char entries are dropped
            {
                **CANNED_RUNNER["spots"][1],
                "text": " AB ",
                "chars": [{"c": " ", "p": 0.5}, *CHARS_AB, {"c": " ", "p": 0.4}],
            },
            # chars that do not spell text are discarded
            {**CANNED_RUNNER["spots"][1], "text": "AC", "chars": CHARS_AB},
            CANNED_RUNNER["spots"][0],
        ],
    }
    result = text_spots_from_runner(data, "img.png")
    first, stripped, mismatch, plain = result.spots
    assert [(c.c, c.p) for c in first.chars] == [("A", 0.9), ("B", 0.55)]
    assert first.chars[0].alts == [("4", 0.05), ("R", 0.02), ("H", 0.01)]
    assert stripped.text == "AB"
    assert [c.c for c in stripped.chars] == ["A", "B"]
    assert mismatch.chars is None
    assert plain.chars is None
