"""Métriques de détection : IoU, precision, recall et AP@IoU=0.50.

L'AP est calculée image par image avec l'interpolation 11 points du PASCAL VOC,
exactement comme ``references/detection/engine.py`` utilisé à la tâche B. Les
boîtes sont au format ``[xmin, ymin, xmax, ymax]`` et doivent être exprimées
dans le même repère que les prédictions (ici : image redimensionnée 800/1333).
"""

from __future__ import annotations

import numpy as np

Boxes = np.ndarray | list[list[float]] | list[float]


def _as_boxes(boxes: Boxes) -> np.ndarray:
    array = np.asarray(boxes, dtype=float)
    if array.size == 0:
        return np.empty((0, 4), dtype=float)
    return array.reshape(-1, 4)


def iou(box_a: Boxes, box_b: Boxes) -> float:
    """IoU entre deux boîtes ``[x1, y1, x2, y2]``."""
    return float(box_iou(_as_boxes(box_a), _as_boxes(box_b))[0, 0])


def box_iou(boxes_a: Boxes, boxes_b: Boxes) -> np.ndarray:
    """Matrice IoU vectorisée, forme ``(len(a), len(b))``."""
    a = _as_boxes(boxes_a)
    b = _as_boxes(boxes_b)
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), dtype=float)

    inter_x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    inter_y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    inter_x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    inter_y2 = np.minimum(a[:, None, 3], b[None, :, 3])

    inter_w = np.clip(inter_x2 - inter_x1, 0.0, None)
    inter_h = np.clip(inter_y2 - inter_y1, 0.0, None)
    intersection = inter_w * inter_h

    area_a = np.clip(a[:, 2] - a[:, 0], 0.0, None) * np.clip(a[:, 3] - a[:, 1], 0.0, None)
    area_b = np.clip(b[:, 2] - b[:, 0], 0.0, None) * np.clip(b[:, 3] - b[:, 1], 0.0, None)
    union = area_a[:, None] + area_b[None, :] - intersection
    return intersection / np.maximum(union, 1e-6)


def match_detections(
    gt_boxes: Boxes,
    pred_boxes: Boxes,
    pred_scores: Boxes,
    iou_threshold: float = 0.5,
) -> dict[str, np.ndarray]:
    """Appariement glouton par score, identique à ``engine._ap50_for_image``.

    Retourne les tableaux indexés dans l'ordre original des prédictions :
    ``tp``, ``fp``, ``best_iou``, ``matched_gt`` (index ou -1) et ``missed_gt``.
    """
    gt = _as_boxes(gt_boxes)
    preds = _as_boxes(pred_boxes)
    scores = np.asarray(pred_scores, dtype=float).reshape(-1)

    n_pred = len(preds)
    n_gt = len(gt)
    tp = np.zeros(n_pred, dtype=bool)
    fp = np.zeros(n_pred, dtype=bool)
    best_iou = np.zeros(n_pred, dtype=float)
    matched_gt = np.full(n_pred, -1, dtype=int)
    matched = np.zeros(n_gt, dtype=bool)

    order = np.argsort(-scores, kind="mergesort")
    for idx in order:
        if n_gt == 0:
            break
        ious = box_iou(preds[idx], gt)[0]
        best = int(np.argmax(ious))
        best_iou[idx] = float(ious[best])
        if ious[best] >= iou_threshold and not matched[best]:
            tp[idx] = True
            matched[best] = True
            matched_gt[idx] = best
        else:
            fp[idx] = True

    return {
        "tp": tp,
        "fp": fp,
        "best_iou": best_iou,
        "matched_gt": matched_gt,
        "missed_gt": ~matched,
        "order": order,
    }


def precision_recall(
    tp: np.ndarray, fp: np.ndarray, scores: np.ndarray, num_gt: int
) -> tuple[np.ndarray, np.ndarray]:
    """Courbe precision/recall cumulative après tri par score décroissant."""
    tp = np.asarray(tp, dtype=float)
    fp = np.asarray(fp, dtype=float)
    scores = np.asarray(scores, dtype=float)
    order = np.argsort(-scores, kind="mergesort")

    cum_tp = np.cumsum(tp[order])
    cum_fp = np.cumsum(fp[order])
    precision = cum_tp / np.maximum(cum_tp + cum_fp, 1e-6)
    recall = cum_tp / max(num_gt, 1)
    return precision, recall


def average_precision(precision: np.ndarray, recall: np.ndarray, num_points: int = 11) -> float:
    """AP avec interpolation ``num_points`` points (11 par défaut, style VOC)."""
    precision = np.asarray(precision, dtype=float)
    recall = np.asarray(recall, dtype=float)
    if len(precision) == 0:
        return 0.0
    total = 0.0
    for threshold in np.linspace(0.0, 1.0, num_points):
        above = recall >= threshold
        total += float(np.max(precision[above])) if above.any() else 0.0
    return total / num_points


def evaluate_records(
    records: list[dict],
    gt_by_image: dict[str, Boxes],
    iou_threshold: float = 0.5,
    score_threshold: float = 0.0,
) -> dict:
    """Évalue des prédictions brutes sur un split.

    ``records`` : liste de ``{"image", "boxes", "scores", "labels"}`` (voir
    ``outputs/predictions_test.json``). ``gt_by_image`` associe chaque nom
    d'image à ses boîtes vérité-terrain dans le même repère.
    """
    predictions = {record["image"]: record for record in records}
    per_image: list[dict] = []
    all_scores: list[float] = []
    all_tp: list[bool] = []
    all_fp: list[bool] = []
    errors: dict[str, list[dict]] = {"false_positives": [], "missed": []}

    total_gt = 0
    total_tp = 0
    total_fp = 0
    aps: list[float] = []

    for image, gt_boxes in gt_by_image.items():
        gt = _as_boxes(gt_boxes)
        record = predictions.get(image, {})
        boxes = _as_boxes(record.get("boxes", []))
        scores = np.asarray(record.get("scores", []), dtype=float).reshape(-1)
        labels = np.asarray(record.get("labels", []), dtype=int).reshape(-1)

        keep = (labels == 1) & (scores >= score_threshold)
        boxes = boxes[keep]
        scores = scores[keep]

        result = match_detections(gt, boxes, scores, iou_threshold=iou_threshold)
        tp = result["tp"]
        fp = result["fp"]

        total_gt += len(gt)
        total_tp += int(tp.sum())
        total_fp += int(fp.sum())
        all_scores.extend(scores.tolist())
        all_tp.extend(tp.tolist())
        all_fp.extend(fp.tolist())

        precision, recall = precision_recall(tp, fp, scores, len(gt))
        ap = average_precision(precision, recall)
        if len(gt) > 0:
            aps.append(ap)

        for i in np.flatnonzero(fp):
            errors["false_positives"].append(
                {
                    "image": image,
                    "box": boxes[i].tolist(),
                    "score": float(scores[i]),
                    "best_iou": float(result["best_iou"][i]),
                }
            )
        for idx in np.flatnonzero(result["missed_gt"]):
            errors["missed"].append(
                {"image": image, "box": gt[idx].tolist()}
            )

        per_image.append(
            {
                "image": image,
                "num_gt": len(gt),
                "num_detections": len(boxes),
                "tp": int(tp.sum()),
                "fp": int(fp.sum()),
                "fn": int(result["missed_gt"].sum()),
                "ap50": ap,
            }
        )

    curve_precision, curve_recall = precision_recall(
        np.asarray(all_tp), np.asarray(all_fp), np.asarray(all_scores), total_gt
    )
    curve_recall = np.concatenate(([0.0], curve_recall))
    curve_precision = np.concatenate(([1.0], curve_precision))

    return {
        "num_images": len(gt_by_image),
        "num_gt": total_gt,
        "num_detections": len(all_scores),
        "tp": total_tp,
        "fp": total_fp,
        "fn": total_gt - total_tp,
        "precision": total_tp / max(total_tp + total_fp, 1),
        "recall": total_tp / max(total_gt, 1),
        "ap50": float(np.mean(aps)) if aps else 0.0,
        "pr_curve": {
            "recall": curve_recall.tolist(),
            "precision": curve_precision.tolist(),
        },
        "per_image": per_image,
        "errors": errors,
    }
