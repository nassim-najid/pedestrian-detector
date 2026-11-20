"""Cycle d'entraînement / évaluation du tutoriel TorchVision.

Copié depuis ``pytorch/vision@v0.20.1:references/detection/engine.py``.
``train_one_epoch`` est identique au tutoriel. ``evaluate`` conserve la même
signature mais calcule l'AP@IoU=0.50 localement : la version COCO du tutoriel
nécessite ``pycocotools`` (installation délicate sous Windows) et son
``CocoEvaluator`` attend des clés ``image_id`` Python alors que les tenseurs
peuvent être retournés par les données. L'évaluation ci-dessous travaille
directement sur des tenseurs et reste utilisable par la tâche C.
"""

import math
import sys
import time

import torch
import torchvision.models.detection.mask_rcnn  # noqa: F401
from torchvision.ops import box_iou

import utils


def train_one_epoch(model, optimizer, data_loader, device, epoch, print_freq, scaler=None):
    model.train()
    metric_logger = utils.MetricLogger(delimiter="  ")
    metric_logger.add_meter("lr", utils.SmoothedValue(window_size=1, fmt="{value:.6f}"))
    header = f"Epoch: [{epoch}]"

    lr_scheduler = None
    if epoch == 0:
        warmup_factor = 1.0 / 1000
        warmup_iters = min(1000, len(data_loader) - 1)

        lr_scheduler = torch.optim.lr_scheduler.LinearLR(
            optimizer, start_factor=warmup_factor, total_iters=warmup_iters
        )

    for images, targets in metric_logger.log_every(data_loader, print_freq, header):
        images = list(image.to(device) for image in images)
        targets = [{k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in t.items()} for t in targets]
        with torch.cuda.amp.autocast(enabled=scaler is not None):
            loss_dict = model(images, targets)
            losses = sum(loss for loss in loss_dict.values())

        # reduce losses over all GPUs for logging purposes
        loss_dict_reduced = utils.reduce_dict(loss_dict)
        losses_reduced = sum(loss for loss in loss_dict_reduced.values())

        loss_value = losses_reduced.item()

        if not math.isfinite(loss_value):
            print(f"Loss is {loss_value}, stopping training")
            print(loss_dict_reduced)
            sys.exit(1)

        optimizer.zero_grad()
        if scaler is not None:
            scaler.scale(losses).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            losses.backward()
            optimizer.step()

        if lr_scheduler is not None:
            lr_scheduler.step()

        metric_logger.update(loss=losses_reduced, **loss_dict_reduced)
        metric_logger.update(lr=optimizer.param_groups[0]["lr"])

    return metric_logger


def _ap50_for_image(gt_boxes, gt_labels, pred_boxes, pred_scores, pred_labels):
    """AP@0.50 (interpolation 11 points, style PASCAL VOC) pour une image."""
    keep_gt = gt_labels == 1
    gt_boxes = gt_boxes[keep_gt]
    if len(gt_boxes) == 0:
        return 0.0

    keep_pred = pred_labels == 1
    boxes = pred_boxes[keep_pred]
    order = pred_scores[keep_pred].argsort(descending=True)
    boxes = boxes[order]

    matched = torch.zeros(len(gt_boxes), dtype=torch.bool)
    tp = torch.zeros(len(boxes))
    fp = torch.zeros(len(boxes))
    for i, box in enumerate(boxes):
        if len(gt_boxes) == 0:
            break
        ious = box_iou(box.unsqueeze(0), gt_boxes).squeeze(0)
        best_iou, best_gt = ious.max(dim=0)
        if best_iou >= 0.5 and not matched[best_gt]:
            tp[i] = 1.0
            matched[best_gt] = True
        else:
            fp[i] = 1.0

    cum_tp = tp.cumsum(0)
    cum_fp = fp.cumsum(0)
    precision = cum_tp / (cum_tp + cum_fp).clamp(min=1e-6)
    recall = cum_tp / len(gt_boxes)

    ap = 0.0
    for threshold in torch.linspace(0, 1, 11):
        above = recall >= threshold
        ap += precision[above].max().item() if above.any() else 0.0
    return ap / 11.0


@torch.inference_mode()
def evaluate(model, data_loader, device):
    """Évalue le modèle sur ``data_loader`` et retourne ``{"ap50": float}``."""
    n_threads = torch.get_num_threads()
    # Le tutoriel force 1 thread à cause de paste_masks_in_image; inutile ici
    # (détection de boîtes seulement) et très lent sur CPU.
    if device.type == "cuda":
        torch.set_num_threads(1)
    cpu_device = torch.device("cpu")
    model.eval()
    metric_logger = utils.MetricLogger(delimiter="  ")
    header = "Test:"

    aps = []
    for images, targets in metric_logger.log_every(data_loader, 100, header):
        images = list(img.to(device) for img in images)

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        model_time = time.time()
        outputs = model(images)
        model_time = time.time() - model_time

        outputs = [{k: v.detach().to(cpu_device) for k, v in out.items()} for out in outputs]
        for target, output in zip(targets, outputs):
            aps.append(
                _ap50_for_image(
                    target["boxes"].detach().cpu().float(),
                    target["labels"].detach().cpu(),
                    output["boxes"],
                    output["scores"],
                    output["labels"],
                )
            )
        metric_logger.update(model_time=model_time)

    metric_logger.synchronize_between_processes()
    print("Averaged stats:", metric_logger)
    ap50 = float(sum(aps) / len(aps)) if aps else 0.0
    print(f"AP@IoU=0.50: {ap50:.4f}")
    torch.set_num_threads(n_threads)
    return {"ap50": ap50}
