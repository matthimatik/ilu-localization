from core.association import associate
from orchestrator.stage import StageContext
from orchestrator.stages.util import load_model
from schemas.vision import Embeddings, Instances, PoseBoxes, TextSpots


class AssociateStage:
    name = "associate"

    def run(self, ctx: StageContext) -> None:
        if "instances" not in ctx.inputs:
            raise ValueError(
                "associate needs the `instances` input (instance-segmentation "
                "masks, e.g. `instanceseg/instances`); they link text spots to pose boxes"
            )
        text_spots = load_model(ctx, "text_spots", TextSpots)
        pose_boxes = load_model(ctx, "pose_boxes", PoseBoxes)
        instances = load_model(ctx, "instances", Instances)
        embeddings = load_model(ctx, "embeddings", Embeddings)
        result = associate(
            text_spots,
            pose_boxes,
            instances,
            embeddings,
            margin_px=float(ctx.cfg.get("margin_px", 0.0)),
            min_instance_iou=float(ctx.cfg.get("min_instance_iou", 0.3)),
        )
        ctx.store.write_model(ctx.stage_name, "associations", result)
