from pydantic import BaseModel

from schemas.image import SCHEMA_VERSION


class IdSizeType(BaseModel):
    """Slim mirror of ilu-identification's decoded size/type."""

    code: str
    length_m: float | None = None
    height_m: float | None = None
    body_kind: str = "other"
    high_cube: bool = False


class IdentifiedILU(BaseModel):
    """Slim mirror of ilu-identification's ``IdentificationResult``.

    ``id_code`` is set only for an accepted code; ``id_status`` says why:
    verified (read as-is, check digit ok), corroborated (a repair confirmed by
    an independent read), unchecked (registration number, no checksum),
    conflict (independent reads disagree), suggested (nothing accepted;
    ``suggested_code`` is the top suggestion, for review only) or unread.
    """

    ilu_id: str
    ilu_type: str
    id_code: str | None = None
    id_scheme: str = "none"
    id_status: str = "unread"
    id_valid: bool = False
    id_confidence: float = 0.0
    #: Winning candidate's source (direct | combined | repaired) and repair note.
    id_source: str | None = None
    id_edits: str | None = None
    #: Top repair suggestion when nothing was accepted. Never an identification.
    suggested_code: str | None = None
    method: str = "unknown"
    size_type: IdSizeType | None = None
    warnings: list[str] = []


class IdentifiedILUs(BaseModel):
    schema_version: str = SCHEMA_VERSION
    image_path: str = ""
    results: list[IdentifiedILU]
