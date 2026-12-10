from schemas.identification import IdentifiedILU, IdentifiedILUs, IdSizeType
from schemas.vision import (
    CharProb,
    Corner,
    Embedding,
    Embeddings,
    Instance,
    Instances,
    PoseBox,
    PoseBoxes,
    TextSpot,
    TextSpots,
)


def make_spot(
    text: str = "BMOU2372713",
    text_type: str = "id_iso6346",
    confidence: float = 0.9,
    center: tuple[float, float] = (100.0, 100.0),
    size: float = 40.0,
    chars: list[CharProb] | None = None,
) -> TextSpot:
    x, y = center
    s = size / 2
    return TextSpot(
        quad=[
            (x - s, y - s),
            (x + s, y - s),
            (x + s, y + s),
            (x - s, y + s),
        ],
        text=text,
        text_type=text_type,
        confidence=confidence,
        chars=chars,
    )


def confident_chars(text: str, p: float = 0.999) -> list[CharProb]:
    """Per-character probabilities that pass identification's verification gate."""
    return [CharProb(c=c, p=p, alts=[]) for c in text]


def make_box(
    box_id: str = "box-A",
    x0: float = 0.0,
    y0: float = 0.0,
    x1: float = 200.0,
    y1: float = 200.0,
    size_class: str = "40",
    confidence: float = 0.9,
    occlude_last: bool = False,
) -> PoseBox:
    corners = [
        (x0, y0),
        (x1, y0),
        (x1, y1),
        (x0, y1),
        (x0 + 1, y0 + 1),
        (x1 - 1, y0 + 1),
        (x1 - 1, y1 - 1),
        (x0 + 1, y1 - 1),
    ]
    built = [
        Corner(position_px=None if occlude_last and i == 7 else c, confidence=confidence)
        for i, c in enumerate(corners)
    ]
    return PoseBox(
        box_id=box_id, corners_px=built, size_class=size_class, confidence=confidence
    )


def make_box_from_points(
    points: list[tuple[float, float] | None],
    box_id: str = "box-A",
    size_class: str = "40",
    confidence: float = 0.9,
) -> PoseBox:
    """Pose box with explicit corner pixels (None = not visible)."""
    return PoseBox(
        box_id=box_id,
        corners_px=[Corner(position_px=p, confidence=confidence) for p in points],
        size_class=size_class,
        confidence=confidence,
    )


def make_instance(
    polygon: list[tuple[float, float]],
    instance_id: str = "seg-0",
    label: str = "container",
    confidence: float = 0.9,
) -> Instance:
    xs = [p[0] for p in polygon]
    ys = [p[1] for p in polygon]
    return Instance(
        instance_id=instance_id,
        label=label,
        confidence=confidence,
        bbox_px=(min(xs), min(ys), max(xs), max(ys)),
        polygon_px=polygon,
    )


def make_instances(instances: list[Instance], image_path: str = "img.png") -> Instances:
    return Instances(image_path=image_path, instances=instances)


def rect(x0: float, y0: float, x1: float, y1: float) -> list[tuple[float, float]]:
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]


def make_textspots(spots: list[TextSpot], image_path: str = "img.png") -> TextSpots:
    return TextSpots(image_path=image_path, spots=spots)


def make_poseboxes(boxes: list[PoseBox], image_path: str = "img.png") -> PoseBoxes:
    return PoseBoxes(image_path=image_path, boxes=boxes)


def make_embeddings(pairs: list[tuple[str, list[float]]]) -> Embeddings:
    return Embeddings(
        embeddings=[Embedding(crop_id=cid, vector=vec) for cid, vec in pairs]
    )


def make_identified(
    ilu_id: str = "box-A",
    ilu_type: str = "container",
    id_code: str | None = "BMOU2372713",
    id_scheme: str = "iso6346",
    id_valid: bool = True,
    id_confidence: float = 0.95,
    method: str = "code",
    size_type_code: str | None = None,
    id_status: str = "verified",
    suggested_code: str | None = None,
) -> IdentifiedILU:
    size_type = IdSizeType(code=size_type_code) if size_type_code else None
    return IdentifiedILU(
        ilu_id=ilu_id,
        ilu_type=ilu_type,
        id_code=id_code,
        id_scheme=id_scheme,
        id_valid=id_valid,
        id_confidence=id_confidence,
        method=method,
        size_type=size_type,
        id_status=id_status,
        suggested_code=suggested_code,
    )


def make_identified_ilus(entries: list[IdentifiedILU]) -> IdentifiedILUs:
    return IdentifiedILUs(image_path="img.png", results=entries)
