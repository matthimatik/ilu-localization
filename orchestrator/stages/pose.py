import json
import shutil
import subprocess
from pathlib import Path

from orchestrator.stage import StageContext
from orchestrator.stages.util import load_model, resolve_path, resolve_weights
from schemas.image import ImageRef
from schemas.vision import Corner, PoseBox, PoseBoxes

DEFAULT_WEIGHTS = "models/container-corners-yolov8m-1280.pt"
DEFAULT_TIMEOUT_S = 300.0
UV_MATCH_TOL_PX = 1e-3


def match_pnp(det: dict, pnp_boxes: list[dict]) -> dict | None:
    det_uv = det["uv"]
    for box in pnp_boxes:
        box_uv = box.get("uv") or []
        if len(box_uv) != len(det_uv):
            continue
        if all(
            abs(box_uv[k][0] - det_uv[k][0]) < UV_MATCH_TOL_PX
            and abs(box_uv[k][1] - det_uv[k][1]) < UV_MATCH_TOL_PX
            for k in range(len(det_uv))
        ):
            return box
    return None


def _center_m(world: list[list[float]]) -> tuple[float, float, float] | None:
    if not world:
        return None
    n = len(world)
    return (
        float(sum(p[0] for p in world) / n),
        float(sum(p[1] for p in world) / n),
        float(sum(p[2] for p in world) / n),
    )


def pose_boxes_from_backend(
    detections: dict,
    boxes_json: dict | None,
    image_path: str,
) -> PoseBoxes:
    pnp_boxes: list[dict] = boxes_json["boxes"] if boxes_json else []
    pnp_method: str = boxes_json["method"] if boxes_json else "yolo"
    built: list[PoseBox] = []
    for index, det in enumerate(detections["detections"]):
        match = match_pnp(det, pnp_boxes)
        if det.get("type_hint") is not None:
            size_class = str(det["type_hint"])
        elif match is not None:
            size_class = str(match["size"])
        elif det["cls"] == "trailer":
            size_class = "trailer"
        else:
            size_class = "unknown"
        corners = [
            Corner(
                position_px=(
                    None
                    if not det["visible"][k]
                    else (float(det["uv"][k][0]), float(det["uv"][k][1]))
                ),
                confidence=float(det["kpt_conf"][k]),
            )
            for k in range(len(det["uv"]))
        ]
        center = _center_m(match["world"]) if match is not None else None
        bbox = det.get("bbox_xyxy")  # absent in raw output from older backend versions
        built.append(
            PoseBox(
                box_id=f"det-{index}",
                corners_px=corners,
                size_class=size_class,
                center_m=center,
                bbox_px=tuple(float(v) for v in bbox) if bbox is not None else None,
                method=pnp_method if match is not None else "yolo",
                confidence=float(det["conf"]),
            )
        )
    return PoseBoxes(image_path=image_path, boxes=built)


# Backend code the PnP output depends on (box sizes in pnp/config.py, the
# solvers, the CLI). Hashed into the cache key of `pose` and `lift`, so
# a backend change such as new container dimensions invalidates cached boxes.
BACKEND_SOURCE_GLOBS = ("pnp/*.py", "pipeline/*.py")


def backend_dir_from_cfg(cfg: dict) -> Path:
    """`backend_dir` resolved against `_base_dir` (cfg-only twin of `resolve_path`)."""
    backend = Path(cfg["backend_dir"])
    if backend.is_absolute():
        return backend
    return Path(cfg.get("_base_dir", ".")) / backend


def backend_source_files(cfg: dict) -> dict[str, Path]:
    """`src:<relative path>` -> file for every backend source file in `BACKEND_SOURCE_GLOBS`."""
    backend = backend_dir_from_cfg(cfg)
    files: dict[str, Path] = {}
    for pattern in BACKEND_SOURCE_GLOBS:
        for path in sorted(backend.glob(pattern)):
            if path.is_file():
                files[f"src:{path.relative_to(backend).as_posix()}"] = path
    return files


def resolve_image(ctx: StageContext, image_ref: ImageRef) -> Path:
    image_path = Path(image_ref.path)
    if not image_path.is_absolute():
        image_path = Path(ctx.cfg["_base_dir"]) / image_path
    if not image_path.exists():
        raise FileNotFoundError(f"image not found: {image_path}")
    return image_path


def backend_dir_checked(ctx: StageContext) -> Path:
    backend_dir = resolve_path(ctx, "backend_dir")
    if not backend_dir.is_dir():
        raise FileNotFoundError(f"pose backend not found: {backend_dir}")
    return backend_dir


def pnp_args(cfg: dict, image_ref: ImageRef) -> list[str]:
    """PnP method, minimum corners and camera arguments of `pipeline/run.py`.

    Used by `lift` (the 3D solve); `pose` runs the backend without them,
    which is detection only.
    """
    args: list[str] = []
    if "method" in cfg:
        args += ["--method", str(cfg["method"])]
    if "min_corners" in cfg:
        args += ["--min-corners", str(cfg["min_corners"])]
    camera = image_ref.camera
    if camera is not None and camera.extrinsics is not None:
        pos = camera.extrinsics.position_m
        rot = camera.extrinsics.rotation_euler_deg
        args += [
            f"--cam={pos[0]},{pos[1]},{pos[2]}",
            f"--rot={rot[0]},{rot[1]},{rot[2]}",
        ]
    if camera is not None:
        intr = camera.intrinsics
        args += [f"--f={intr.fx},{intr.fy}", f"--cx={intr.cx}", f"--cy={intr.cy}"]
    return args


def read_backend_output(raw_dir: Path, stem: str) -> tuple[dict, dict | None]:
    """`(detections.json, boxes.json or None)` the backend wrote under `raw_dir/stem`."""
    det_path = raw_dir / stem / "detections.json"
    box_path = raw_dir / stem / "boxes.json"
    if not det_path.exists():
        raise RuntimeError(f"pose backend wrote no detections.json at {det_path}")
    detections = json.loads(det_path.read_text())
    boxes_json = json.loads(box_path.read_text()) if box_path.exists() else None
    return detections, boxes_json


def run_backend(cmd: list[str], cwd: Path, timeout_s: float) -> None:
    if shutil.which("uv") is None:
        raise RuntimeError("`uv` not found on PATH; needed to run the pose backend")
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(cwd),
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(
            f"pose backend timed out after {timeout_s:.0f}s"
        ) from exc
    if proc.returncode != 0:
        tail = "\n".join((proc.stdout + "\n" + proc.stderr).strip().splitlines()[-15:])
        raise RuntimeError(
            f"pose backend failed (exit {proc.returncode}):\n{tail}"
        )


class PoseBackendStage:
    """2D pose: corner keypoints, detection box and class per detection.

    Runs the backend without camera arguments (detection only, no PnP), so
    containers come out with `size_class` "unknown" and no `center_m`; `lift`
    solves the 3D boxes after identify, with the size from the ISO type code.
    """

    name = "pose"

    def cache_files(self, cfg: dict) -> dict[str, Path]:
        # The output depends on the checkpoint content, not just its path:
        # hashing it invalidates cached detections after a retrain. The
        # backend's code is hashed for the same reason.
        return {
            "weights": resolve_weights(cfg, DEFAULT_WEIGHTS),
            **backend_source_files(cfg),
        }

    def run(self, ctx: StageContext) -> None:
        image_ref = load_model(ctx, "image", ImageRef)
        backend_dir = backend_dir_checked(ctx)
        image_path = resolve_image(ctx, image_ref)
        weights = resolve_weights(ctx.cfg, DEFAULT_WEIGHTS)

        raw_dir = ctx.store.stage_dir(ctx.stage_name) / "raw"
        cmd = [
            "uv",
            "run",
            "pipeline/run.py",
            str(image_path),
            "--out",
            str(raw_dir),
            "--weights",
            str(weights),
        ]
        for flag, key in (
            ("--conf", "conf"),
            ("--kpt-conf", "kpt_conf"),
            ("--imgsz", "imgsz"),
        ):
            if key in ctx.cfg:
                cmd += [flag, str(ctx.cfg[key])]

        run_backend(cmd, backend_dir, float(ctx.cfg.get("timeout_s", DEFAULT_TIMEOUT_S)))

        detections, _ = read_backend_output(raw_dir, image_path.stem)
        result = pose_boxes_from_backend(detections, None, image_ref.path)
        ctx.store.write_model(ctx.stage_name, "pose_boxes", result)
        # Top-level copy of the raw detections for `lift` (`--detections`);
        # unlike raw/ it survives the stage cache.
        ctx.store.path_for(ctx.stage_name, "detections").write_text(
            json.dumps(detections, indent=1)
        )
