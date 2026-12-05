from typing import Literal

from pydantic import BaseModel, Field

from schemas.image import SCHEMA_VERSION

Point2D = tuple[float, float]


class CharProb(BaseModel):
    """Recognizer confidence for one character of ``TextSpot.text``.

    Shared format with ``../mmocr`` and ``../ilu-identification``: ``c`` is
    the character as recognized (any case), ``p`` its softmax probability at
    that decoding step, ``alts`` up to 3 next most likely characters as
    ``(char, prob)``, best first, special tokens excluded.
    """

    c: str
    p: float = Field(ge=0.0, le=1.0)
    alts: list[tuple[str, float]] = Field(default_factory=list)


class TextSpot(BaseModel):
    quad: list[Point2D]
    text: str
    text_type: str
    confidence: float = Field(ge=0.0, le=1.0)
    # One entry per character of ``text`` (``"".join(c.c) == text``). None:
    # no character information (fixtures, older mmocr, other recognizers).
    chars: list[CharProb] | None = None


class TextSpots(BaseModel):
    schema_version: str = SCHEMA_VERSION
    image_path: str
    spots: list[TextSpot]


class Corner(BaseModel):
    position_px: Point2D | None
    confidence: float = Field(ge=0.0, le=1.0)


class PoseBox(BaseModel):
    box_id: str
    corners_px: list[Corner]
    size_class: str
    center_m: tuple[float, float, float] | None = None
    # Detection box of the pose model (x1, y1, x2, y2). It is trained to the
    # object's visible segmentation extent, so it stays meaningful when only
    # one or two corners are visible (e.g. a container cut by the image edge).
    bbox_px: tuple[float, float, float, float] | None = None
    method: str = "unknown"
    confidence: float = Field(ge=0.0, le=1.0, default=1.0)
    # Where size_class and the 3D box come from: the pose backend's own
    # 20/40 ft guess, or the ISO size/type code read by identify (`lift`).
    size_source: Literal["pose", "type_code"] = "pose"


class PoseBoxes(BaseModel):
    schema_version: str = SCHEMA_VERSION
    image_path: str
    boxes: list[PoseBox]


class LiftNote(BaseModel):
    """What `lift` did with the size/type code of one pose box."""

    box_id: str
    type_code: str
    length_m: float | None = None
    # size_class of the input box (2D pose: "unknown" for containers).
    pose_size: str
    # Pose size the code maps to ("20" / "40"); None: not a 20/40 ft length.
    code_size: str | None = None
    # used: PnP solved with the code's size; agrees: the input box already had
    # that size (passthrough); skipped / not_applied: the size was guessed.
    action: Literal["used", "agrees", "skipped", "not_applied"]
    reason: str = ""


class LiftNotes(BaseModel):
    schema_version: str = SCHEMA_VERSION
    image_path: str
    use_type_codes: bool = True
    n_hints: int = 0
    notes: list[LiftNote] = Field(default_factory=list)


class Embedding(BaseModel):
    crop_id: str
    vector: list[float]
    source: str = "unknown"


class Embeddings(BaseModel):
    schema_version: str = SCHEMA_VERSION
    embeddings: list[Embedding]


class Instance(BaseModel):
    instance_id: str
    label: str
    confidence: float = Field(ge=0.0, le=1.0)
    bbox_px: tuple[float, float, float, float]
    polygon_px: list[Point2D]


class Instances(BaseModel):
    schema_version: str = SCHEMA_VERSION
    image_path: str
    instances: list[Instance]
