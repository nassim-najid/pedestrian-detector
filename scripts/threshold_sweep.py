"""Étude du seuil de confiance (extension optionnelle du sujet 02).

L'AP@0.50 résume la qualité du détecteur sur tous les seuils, mais une
démonstration utilise en pratique un seuil de confiance. Ce script mesure
comment la précision, le rappel, les faux positifs et les piétons manqués
évoluent quand le seuil change, puis retient un seuil sur la **validation**
(jamais sur le test).

Il ne dépend pas de PyTorch : les prédictions sauvegardées et les masques
Penn-Fudan suffisent (``numpy`` + ``matplotlib``).

Génère :

* ``outputs/threshold_sweep.json`` : courbes chiffrées sur le test (modèle de
  départ et modèle entraîné) et sur la validation (modèle entraîné), plus le
  seuil retenu ;
* ``outputs/threshold_sweep.png`` : figure correspondante.

Exécution : ``.venv\\Scripts\\python.exe scripts/threshold_sweep.py``.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.annotations import DATA_DIR, load_splits, mask_boxes  # noqa: E402
from src.geometry import resize_scale  # noqa: E402
from src.metrics import match_detections  # noqa: E402

OUTPUT_DIR = ROOT / "outputs"
SPLIT_PATH = ROOT / "data" / "splits.json"
FINE_TEST_PATH = OUTPUT_DIR / "predictions_test.json"
BASE_TEST_PATH = OUTPUT_DIR / "baseline_predictions_test.json"
FINE_VAL_PATH = OUTPUT_DIR / "predictions_val.json"
SWEEP_PATH = OUTPUT_DIR / "threshold_sweep.json"
FIGURE_PATH = OUTPUT_DIR / "threshold_sweep.png"

IOU_THRESHOLD = 0.5
THRESHOLDS = tuple(round(0.05 * index, 2) for index in range(20))

COLORS = {"fine_tuned": "#dc2626", "baseline": "#2563eb"}
LABELS = {"fine_tuned": "Modèle entraîné", "baseline": "Modèle de départ (COCO)"}


def load_predictions(path: Path) -> dict[str, dict]:
    records = json.loads(path.read_text(encoding="utf-8"))
    return {record["image"]: record for record in records}


def ground_truth(names: list[str]) -> dict[str, np.ndarray]:
    """Boîtes des piétons annotés dans le repère 800/1333 des prédictions."""
    truth: dict[str, np.ndarray] = {}
    for name in names:
        with Image.open(DATA_DIR / "PNGImages" / name) as image:
            scale = resize_scale(*image.size)
        truth[name] = np.asarray(mask_boxes(name), dtype=float) * scale
    return truth


def sweep(
    records_by_image: dict[str, dict],
    gt_by_image: dict[str, np.ndarray],
    thresholds: tuple[float, ...] = THRESHOLDS,
    iou_threshold: float = IOU_THRESHOLD,
) -> list[dict]:
    """Précision, rappel, F1 et comptes TP/FP/FN pour chaque seuil de confiance."""
    rows: list[dict] = []
    for threshold in thresholds:
        total_gt = total_tp = total_fp = 0
        for name, gt in gt_by_image.items():
            record = records_by_image.get(name, {})
            boxes = np.asarray(record.get("boxes", []), dtype=float).reshape(-1, 4)
            scores = np.asarray(record.get("scores", []), dtype=float).reshape(-1)
            labels = np.asarray(record.get("labels", []), dtype=int).reshape(-1)
            keep = scores >= threshold
            if labels.size:
                keep &= labels == 1
            result = match_detections(
                gt, boxes[keep], scores[keep], iou_threshold=iou_threshold
            )
            total_gt += len(gt)
            total_tp += int(result["tp"].sum())
            total_fp += int(result["fp"].sum())

        precision = total_tp / max(total_tp + total_fp, 1)
        recall = total_tp / max(total_gt, 1)
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        rows.append(
            {
                "threshold": threshold,
                "tp": total_tp,
                "fp": total_fp,
                "fn": total_gt - total_tp,
                "precision": precision,
                "recall": recall,
                "f1": f1,
            }
        )
    return rows


def best_f1_threshold(rows: list[dict]) -> dict:
    """Meilleur F1 ; à F1 égal, on préfère le seuil le plus haut (moins de FP)."""
    return max(rows, key=lambda row: (round(row["f1"], 6), row["threshold"]))


def plot(test: dict[str, list[dict]], selected: float, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    for key in ("fine_tuned", "baseline"):
        rows = test[key]
        thresholds = [row["threshold"] for row in rows]
        ax.plot(
            thresholds,
            [row["precision"] for row in rows],
            color=COLORS[key],
            linewidth=2,
            label=f"Précision — {LABELS[key]}",
        )
        ax.plot(
            thresholds,
            [row["recall"] for row in rows],
            color=COLORS[key],
            linewidth=2,
            linestyle="--",
            label=f"Rappel — {LABELS[key]}",
        )
    ax.axvline(
        selected,
        color="#475569",
        linestyle=":",
        linewidth=1.8,
        label=f"Seuil retenu (validation) = {selected:.2f}",
    )
    ax.set_xlabel("Seuil de confiance")
    ax.set_ylabel("Score")
    ax.set_xlim(0.0, float(THRESHOLDS[-1]))
    ax.set_ylim(0.0, 1.02)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    splits = load_splits(SPLIT_PATH)
    test_names = splits["test"]
    val_names = splits["val"]

    test_truth = ground_truth(test_names)
    val_truth = ground_truth(val_names)

    fine_test = load_predictions(FINE_TEST_PATH)
    baseline_test = load_predictions(BASE_TEST_PATH)
    fine_val = load_predictions(FINE_VAL_PATH)

    print(
        f"Test : {len(test_names)} images, "
        f"{sum(len(boxes) for boxes in test_truth.values())} piétons · "
        f"Validation : {len(val_names)} images, "
        f"{sum(len(boxes) for boxes in val_truth.values())} piétons"
    )

    test_rows = {
        "baseline": sweep(baseline_test, test_truth),
        "fine_tuned": sweep(fine_test, test_truth),
    }
    val_rows = sweep(fine_val, val_truth)
    selected = best_f1_threshold(val_rows)

    summary = {
        "iou_threshold": IOU_THRESHOLD,
        "thresholds": list(THRESHOLDS),
        "test": {
            "split": "test",
            "num_images": len(test_names),
            "num_ground_truth": int(sum(len(boxes) for boxes in test_truth.values())),
            "baseline": test_rows["baseline"],
            "fine_tuned": test_rows["fine_tuned"],
        },
        "validation": {
            "split": "val",
            "num_images": len(val_names),
            "num_ground_truth": int(sum(len(boxes) for boxes in val_truth.values())),
            "fine_tuned": val_rows,
            "best_f1_threshold": selected["threshold"],
            "best_f1": selected["f1"],
        },
        "recommended_threshold": selected["threshold"],
    }
    SWEEP_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    plot(test_rows, selected["threshold"], FIGURE_PATH)

    print("\n seuil |  précision |  rappel |   F1 |  FP | manqués  (modèle entraîné, test)")
    for row in test_rows["fine_tuned"]:
        if round(row["threshold"] * 20) % 2 == 0:  # pas de 0,10 pour la lisibilité
            print(
                f"  {row['threshold']:.2f} |    {row['precision']:.4f} |  "
                f"{row['recall']:.4f} | {row['f1']:.4f} | {row['fp']:3d} | {row['fn']:3d}"
            )

    print(
        f"\nSeuil retenu sur la validation : {selected['threshold']:.2f} "
        f"(F1 = {selected['f1']:.4f})"
    )
    print(f"Résultats : {SWEEP_PATH}")
    print(f"Figure    : {FIGURE_PATH}")


if __name__ == "__main__":
    main()
