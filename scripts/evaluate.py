r"""Évaluation finale : baseline COCO vs modèle fine-tuné.

Génère, à partir de ``data/splits.json`` et des prédictions sauvegardées :

* ``outputs/baseline_predictions_test.json`` : prédictions du Faster R-CNN COCO
  brut (sans fine-tuning), classe ``person`` uniquement ;
* ``outputs/metrics.json`` : IoU@0.50, precision, recall et AP@0.50 des deux
  modèles sur le même test set ;
* ``outputs/pr_curve.png`` : courbes Precision–Recall comparées ;
* ``outputs/error_analysis.json`` et ``outputs/error_gallery.png`` : faux
  positifs et détections manquées du modèle fine-tuné.

Exécution : ``.venv\Scripts\python.exe scripts/evaluate.py`` depuis la racine.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402
from PIL import Image  # noqa: E402
from torchvision.models.detection import fasterrcnn_resnet50_fpn  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.annotations import load_splits  # noqa: E402
from src.metrics import evaluate_records  # noqa: E402
from src.pennfudan import DATA_DIR, PennFudanDataset, get_transform, resize_scale  # noqa: E402

OUTPUT_DIR = ROOT / "outputs"
FINE_TUNED_PATH = OUTPUT_DIR / "predictions_test.json"
BASELINE_PATH = OUTPUT_DIR / "baseline_predictions_test.json"


def load_predictions(path: Path) -> list[dict]:
    return json.loads(path.read_text(encoding="utf-8"))


def ground_truth(names: list[str]) -> dict[str, np.ndarray]:
    """Boîtes des piétons annotés dans le repère 800/1333 des prédictions."""
    dataset = PennFudanDataset(DATA_DIR, names=names, transforms=get_transform(train=False))
    return {
        dataset.image_name(idx): dataset[idx][1]["boxes"].numpy()
        for idx in range(len(dataset))
    }


def predict_baseline(names: list[str], device: torch.device) -> list[dict]:
    """Inférence du modèle COCO pré-entraîné, sans aucun fine-tuning."""
    model = fasterrcnn_resnet50_fpn(weights="DEFAULT").to(device).eval()
    dataset = PennFudanDataset(DATA_DIR, names=names, transforms=get_transform(train=False))
    records: list[dict] = []

    with torch.inference_mode():
        for idx in range(len(dataset)):
            image, _ = dataset[idx]
            output = model([image.to(device)])[0]
            keep = output["labels"] == 1  # classe COCO « person »
            records.append(
                {
                    "image": dataset.image_name(idx),
                    "boxes": output["boxes"][keep].detach().cpu().tolist(),
                    "scores": output["scores"][keep].detach().cpu().tolist(),
                    "labels": output["labels"][keep].detach().cpu().tolist(),
                }
            )
            if (idx + 1) % 5 == 0:
                print(f"  baseline : {idx + 1}/{len(dataset)} images")
    return records


def plot_pr_curve(results: dict[str, dict], path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.5, 5))
    for label, color in (("baseline", "tab:blue"), ("fine_tuned", "tab:red")):
        curve = results[label]["pr_curve"]
        ax.plot(
            curve["recall"],
            curve["precision"],
            color=color,
            linewidth=2,
            label=f"{label} (AP50={results[label]['ap50']:.4f})",
        )
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.05)
    ax.grid(alpha=0.3)
    ax.legend(loc="lower left")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _draw_cases(cases: list[tuple[str, dict]], path: Path) -> None:
    if not cases:
        return
    n_cols = 3
    # Une ligne par groupe de trois cas : évite une rangée vide quand il y a
    # moins de six erreurs (par exemple 0 détection manquée).
    n_rows = (len(cases) + n_cols - 1) // n_cols
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(13, 4 * n_rows), squeeze=False)
    for ax, (kind, item) in zip(axes.flat, cases):
        name = item["image"]
        image = Image.open(DATA_DIR / "PNGImages" / name).convert("RGB")
        scale = resize_scale(*image.size)

        ax.imshow(image)
        box = np.asarray(item["box"], dtype=float) / scale
        x1, y1, x2, y2 = box
        color = "red" if kind == "FP" else "magenta"
        ax.add_patch(
            Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, edgecolor=color, linewidth=2)
        )
        score = f" s={item['score']:.2f}" if "score" in item else ""
        ax.set_title(f"{kind} — {name}{score}", fontsize=8)
        ax.axis("off")

    for ax in axes.flat[len(cases) :]:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_error_gallery(analysis: dict, path: Path) -> None:
    """Galerie : jusqu'à 3 faux positifs et 3 détections manquées du modèle final."""
    errors = analysis["fine_tuned"]
    cases = [("FP", item) for item in errors["false_positives"][:3]]
    cases += [("MISS", item) for item in errors["missed"][:3]]
    if cases:
        _draw_cases(cases, path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--force-baseline",
        action="store_true",
        help="recalcule outputs/baseline_predictions_test.json même s'il existe",
    )
    args = parser.parse_args()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    names = load_splits()["test"]
    gt = ground_truth(names)
    print(f"Test set : {len(names)} images, {sum(len(b) for b in gt.values())} piétons")

    if BASELINE_PATH.exists() and not args.force_baseline:
        baseline_records = load_predictions(BASELINE_PATH)
        print(f"Baseline chargé depuis {BASELINE_PATH}")
    else:
        print("Inférence baseline COCO (pretrained, sans fine-tuning)...")
        baseline_records = predict_baseline(names, device)
        BASELINE_PATH.write_text(json.dumps(baseline_records, indent=2), encoding="utf-8")
        print(f"Baseline sauvegardé : {BASELINE_PATH}")

    fine_tuned_records = load_predictions(FINE_TUNED_PATH)
    results = {
        "baseline": evaluate_records(baseline_records, gt),
        "fine_tuned": evaluate_records(fine_tuned_records, gt),
    }

    for label, metrics in results.items():
        print(
            f"{label:>10} : AP50={metrics['ap50']:.4f} | "
            f"precision={metrics['precision']:.4f} | recall={metrics['recall']:.4f} | "
            f"TP={metrics['tp']} FP={metrics['fp']} FN={metrics['fn']}"
        )

    summary = {
        "split": "test",
        "iou_threshold": 0.5,
        "score_threshold": 0.0,
        "num_images": results["fine_tuned"]["num_images"],
        "num_ground_truth": results["fine_tuned"]["num_gt"],
        "baseline": {k: results["baseline"][k] for k in ("tp", "fp", "fn", "precision", "recall", "ap50")},
        "fine_tuned": {k: results["fine_tuned"][k] for k in ("tp", "fp", "fn", "precision", "recall", "ap50")},
        "delta_ap50": results["fine_tuned"]["ap50"] - results["baseline"]["ap50"],
        "per_image": {
            "baseline": results["baseline"]["per_image"],
            "fine_tuned": results["fine_tuned"]["per_image"],
        },
    }
    metrics_path = OUTPUT_DIR / "metrics.json"
    metrics_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Métriques sauvegardées : {metrics_path}")

    plot_pr_curve(results, OUTPUT_DIR / "pr_curve.png")

    analysis_path = OUTPUT_DIR / "error_analysis.json"
    analysis_path.write_text(
        json.dumps(
            {
                "split": "test",
                "iou_threshold": 0.5,
                "baseline": results["baseline"]["errors"],
                "fine_tuned": results["fine_tuned"]["errors"],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    plot_error_gallery(
        {
            "fine_tuned": {
                "false_positives": results["fine_tuned"]["errors"]["false_positives"],
                "missed": results["fine_tuned"]["errors"]["missed"],
            }
        },
        OUTPUT_DIR / "error_gallery.png",
    )
    print(f"Analyse des erreurs : {analysis_path}")


if __name__ == "__main__":
    main()
