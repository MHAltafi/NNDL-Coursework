import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from torchvision.models.detection import FasterRCNN
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.rpn import AnchorGenerator, RPNHead, RegionProposalNetwork
from torchvision.ops import MultiScaleRoIAlign, box_iou, clip_boxes_to_image, remove_small_boxes, roi_pool


@torch.no_grad()
def soft_nms(boxes, scores, max_keep, iou_thresh=0.3, score_thresh=0.001):
    active = torch.where(scores >= score_thresh)[0]
    scores = scores.clone()
    kept_ids = []
    kept_scores = []
    while active.numel() > 0 and len(kept_ids) < max_keep:
        best = active[scores[active].argmax()].reshape(1)
        kept_ids.append(best)
        kept_scores.append(scores[best])
        active = active[active != best]
        if active.numel() == 0:
            break
        iou = box_iou(boxes[best], boxes[active])[0]
        decay = torch.where(iou > iou_thresh, 1.0 - iou, 1.0)
        scores[active] *= decay
        active = active[scores[active] >= score_thresh]
    if not kept_ids:
        return boxes[:0], scores[:0]
    return boxes[torch.cat(kept_ids)], torch.cat(kept_scores)


class SoftNMSRPN(RegionProposalNetwork):
    def filter_proposals(self, proposals, objectness, image_shapes, num_anchors_per_level):
        scores = objectness.detach().reshape(proposals.shape[0], -1).sigmoid()
        final_boxes = []
        final_scores = []
        for boxes, image_scores, shape in zip(proposals, scores, image_shapes):
            count = min(self.pre_nms_top_n(), image_scores.numel())
            ids = image_scores.topk(count).indices
            boxes = clip_boxes_to_image(boxes[ids], shape)
            image_scores = image_scores[ids]
            ids = remove_small_boxes(boxes, self.min_size)
            boxes, image_scores = soft_nms(
                boxes[ids],
                image_scores[ids],
                max_keep=self.post_nms_top_n(),
                iou_thresh=self.nms_thresh,
                score_thresh=self.score_thresh,
            )
            final_boxes.append(boxes)
            final_scores.append(image_scores)
        return final_boxes, final_scores


class CARoIPool(MultiScaleRoIAlign):
    def __init__(self, feature_stride=16, side=14):
        super().__init__(featmap_names=["0"], output_size=side, sampling_ratio=2)
        self.side = side
        self.spatial_scale = 1.0 / feature_stride

    @staticmethod
    def _linear_kernel(scale, reference):
        size = 2 * scale - scale % 2
        positions = torch.arange(size, dtype=reference.dtype, device=reference.device)
        return 1 - (positions - (size - 1) / 2).abs() / scale

    def forward(self, features, boxes, image_shapes):
        fmap = features["0"]
        channels = fmap.shape[1]
        rois = torch.cat(
            [torch.cat((item.new_full((len(item), 1), index), item), dim=1)
             for index, item in enumerate(boxes)],
            dim=0,
        )
        if rois.shape[0] == 0:
            return fmap.new_empty((0, channels, self.side, self.side))
        xy = (rois[:, 1:] * self.spatial_scale + 0.5).floor().long()
        wh = (xy[:, 2:] - xy[:, :2] + 1).clamp(min=1, max=self.side)
        outputs = []
        indices = []
        for width, height in wh.unique(dim=0).tolist():
            ids = torch.where((wh[:, 0] == width) & (wh[:, 1] == height))[0]
            pooled = roi_pool(fmap, rois[ids], (height, width), self.spatial_scale)
            if height < self.side or width < self.side:
                height_scale = (self.side + height - 1) // height
                width_scale = (self.side + width - 1) // width
                height_kernel = self._linear_kernel(height_scale, pooled)
                width_kernel = self._linear_kernel(width_scale, pooled)
                kernel = torch.outer(height_kernel, width_kernel)
                weight = kernel[None, None].expand(channels, 1, -1, -1).contiguous()
                pooled = F.conv_transpose2d(
                    pooled,
                    weight,
                    stride=(height_scale, width_scale),
                    padding=(height_scale // 2, width_scale // 2),
                    groups=channels,
                )
                pooled = F.adaptive_max_pool2d(pooled, (self.side, self.side))
            outputs.append(pooled)
            indices.append(ids)
        return torch.cat(outputs, dim=0)[torch.cat(indices).argsort()]


class DepthwiseSeparableConv(nn.Sequential):
    def __init__(self, in_channels, out_channels, stride):
        super().__init__(
            nn.Conv2d(in_channels, in_channels, 3, stride, 1, groups=in_channels, bias=False),
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )


def freeze_backbone_bn(backbone):
    for module in backbone.modules():
        if isinstance(module, nn.BatchNorm2d):
            module.eval()
            module.requires_grad_(False)


def build_model(config: dict):
    model_config = config["model"]
    weights = torchvision.models.MobileNet_V2_Weights.DEFAULT
    base = torchvision.models.mobilenet_v2(weights=weights).features[:14]
    backbone = nn.Sequential(
        base,
        nn.Conv2d(96, model_config["backbone_out_channels"], 1, bias=False),
        nn.ReLU(inplace=True),
    )
    backbone.out_channels = model_config["backbone_out_channels"]
    anchor_generator = AnchorGenerator(
        sizes=(tuple(model_config["anchor_sizes"]),),
        aspect_ratios=(tuple(model_config["anchor_aspect_ratios"]),),
    )
    box_head = nn.Sequential(
        DepthwiseSeparableConv(512, 1024, 2),
        DepthwiseSeparableConv(1024, 1024, 1),
        nn.AvgPool2d(7),
        nn.Flatten(start_dim=1),
    )
    model = FasterRCNN(
        backbone=backbone,
        num_classes=None,
        rpn_anchor_generator=anchor_generator,
        box_roi_pool=CARoIPool(model_config["feature_stride"], model_config["roi_side"]),
        box_head=box_head,
        box_predictor=FastRCNNPredictor(1024, model_config["num_classes"]),
        box_batch_size_per_image=model_config["box_batch_size_per_image"],
        box_score_thresh=model_config["box_score_thresh"],
        min_size=model_config["min_size"],
        max_size=model_config["max_size"],
    )
    model.rpn = SoftNMSRPN(
        anchor_generator=anchor_generator,
        head=RPNHead(backbone.out_channels, anchor_generator.num_anchors_per_location()[0]),
        fg_iou_thresh=model_config["rpn_fg_iou_thresh"],
        bg_iou_thresh=model_config["rpn_bg_iou_thresh"],
        batch_size_per_image=model_config["rpn_batch_size_per_image"],
        positive_fraction=model_config["rpn_positive_fraction"],
        pre_nms_top_n={"training": model_config["rpn_pre_nms_top_n_train"], "testing": model_config["rpn_pre_nms_top_n_test"]},
        post_nms_top_n={"training": model_config["rpn_post_nms_top_n_train"], "testing": model_config["rpn_post_nms_top_n_test"]},
        nms_thresh=model_config["rpn_nms_thresh"],
        score_thresh=model_config["rpn_score_thresh"],
    )
    freeze_backbone_bn(model.backbone)
    return model
