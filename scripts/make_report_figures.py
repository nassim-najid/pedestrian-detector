"""Génère les figures 4 à 7 du rapport à partir des sorties du projet.

Les figures sont reconstruites uniquement depuis les artefacts conservés dans
``outputs/`` (``metrics.json``, prédictions de test) et depuis les annotations
du jeu : chaque figure du rapport est donc reproductible sans réentraîner le
modèle.

Sorties :

* ``outputs/fig4_metrics.png`` : précision, rappel, F1 et AP@0.50 des deux
  modèles ;
* ``outputs/fig5_fp_per_image.png`` : faux positifs par image, neuf images du
  tableau 4 ;
* ``outputs/fig6_qualitative.png`` : deux images de test, piétons annotés et
  boîtes des deux modèles au seuil 0,90 ;
* ``outputs/fig7_gallery.png`` : galerie de six images de test avec les boîtes
  du modèle entraîné au seuil 0,90.

Exécution : ``.venv\\Scripts\\python.exe scripts/make_report_figures.py`` depuis
la racine.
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
from matplotlib.patches import Rectangle  # noqa: E402
from PIL import Image  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.annotations import DATA_DIR, mask_boxes  # noqa: E402
from src.geometry import resize_scale  # noqa: E402

OUTPUT_DIR = ROOT / "outputs"
METRICS_PATH = OUTPUT_DIR / "metrics.json"
FINE_TUNED_PATH = OUTPUT_DIR / "predictions_test.json"
BASELINE_PATH = OUTPUT_DIR / "baseline_predictions_test.json"

SCORE_THRESHOLD = 0.90
COLOR_GT = "green"
COLOR_BASELINE = "#8fa9ce"
COLOR_FINE_TUNED = "#1f3864"
COLOR_BOX_BASELINE = "blue"
COLOR_BOX_FINE_TUNED = "red"

# Images du tableau 4, dans l'ordre du rapport.
TABLE4_IMAGES = [
    "PennPed00056.png",
    "FudanPed00042.png",
    "PennPed00010.png",
    "FudanPed00057.png",
    "FudanPed00060.png",
    "PennPed00044.png",
    "PennPed00034.png",
    "PennPed00068.png",
    "PennPed00067.png",
]

# Figure 6 : les deux scènes les plus chargées.
QUALITATIVE_IMAGES = ["PennPed00010.png", "FudanPed00057.png"]

# Figure 7 : galerie de six images de test.
GALLERY_IMAGES = [
    "PennPed00056.png",
    "FudanPed00042.png",
    "PennPed00010.png",
    "FudanPed00057.png",
    "FudanPed00060.png",
    "PennPed00067.png",
]


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def by_image(records: list[dict]) -> dict[str, dict]:
    return {record["image"]: record for record in records}


def f1_score(entry: dict) -> float:
    precision, recall = entry["precision"], entry["recall"]
    return 2 * precision * recall / max(precision + recall, 1e-9)


def _clean(ax) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def plot_metrics(metrics: dict, path: Path) -> None:
    """Figure 4 : précision, rappel, F1 et AP@0.50 des deux modèles."""
    labels = ["Précision", "Rappel", "F1", "AP@0.50"]
    baseline = metrics["baseline"]
    fine_tuned = metrics["fine_tuned"]
    values = {
        "Départ (COCO)": [
            baseline["precision"],
            baseline["recall"],
            f1_score(baseline),
            baseline["ap50"],
        ],
        "Entraîné": [
            fine_tuned["precision"],
            fine_tuned["recall"],
            f1_score(fine_tuned),
            fine_tuned["ap50"],
        ],
    }

    x = np.arange(len(labels))
    width = 0.34
    fig, ax = plt.subplots(figsize=(12.8, 6))
    for offset, name, color in (
        (-width / 2, "Départ (COCO)", COLOR_BASELINE),
        (width / 2, "Entraîné", COLOR_FINE_TUNED),
    ):
        bars = ax.bar(x + offset, values[name], width, label=name, color=color)
        for bar, value in zip(bars, values[name]):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                value + 0.01,
                f"{value:.2f}",
                ha="center",
                va="bottom",
                fontsize=12,
            )

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=13)
    ax.set_ylim(0, 1.15)
    ax.set_yticks(np.linspace(0, 1, 6))
    ax.set_ylabel("Valeur entre 0 et 1", fontsize=13)
    ax.set_title(
        "Métriques du benchmark (test, IoU = 0.50, seuil 0.0)", fontsize=16, pad=28
    )
    ax.legend(loc="upper center", ncol=2, frameon=False, fontsize=13)
    _clean(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)


def plot_fp_per_image(metrics: dict, path: Path) -> None:
    """Figure 5 : faux positifs par image pour les neuf images du tableau 4."""
    baseline = by_image(metrics["per_image"]["baseline"])
    fine_tuned = by_image(metrics["per_image"]["fine_tuned"])

    names = [name.replace(".png", "") for name in TABLE4_IMAGES]
    fp_baseline = [baseline[name]["fp"] for name in TABLE4_IMAGES]
    fp_fine_tuned = [fine_tuned[name]["fp"] for name in TABLE4_IMAGES]

    x = np.arange(len(names))
    width = 0.4
    fig, ax = plt.subplots(figsize=(13.2, 6.2))
    ax.bar(x - width / 2, fp_baseline, width, label="Départ (COCO)", color=COLOR_BASELINE)
    ax.bar(x + width / 2, fp_fine_tuned, width, label="Entraîné", color=COLOR_FINE_TUNED)
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=30, ha="right", fontsize=12)
    ax.set_ylabel("Faux positifs", fontsize=13)
    ax.set_title("Faux positifs par image (test, seuil 0.05)", fontsize=16)
    ax.legend(loc="upper right", ncol=2, frameon=False, fontsize=13)
    _clean(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)


def _draw_boxes(ax, boxes, scale, color, scores=None, linewidth=2.0) -> None:
    for index, box in enumerate(np.asarray(boxes, dtype=float).reshape(-1, 4) / scale):
        x1, y1, x2, y2 = box
        ax.add_patch(
            Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, edgecolor=color, linewidth=linewidth)
        )
        if scores is not None:
            ax.text(
                x1 + 2,
                max(y1 - 4, 0),
                f"{scores[index]:.2f}",
                color=color,
                fontsize=10,
                va="bottom",
                bbox=dict(facecolor="white", alpha=0.7, pad=0.6, edgecolor="none"),
            )


def _filter(record: dict, threshold: float) -> tuple[list[list[float]], list[float]]:
    boxes, scores = [], []
    for box, score, label in zip(record["boxes"], record["scores"], record["labels"]):
        if label != 1 or score < threshold:
            continue
        boxes.append(box)
        scores.append(score)
    return boxes, scores


def _load_image(name: str) -> tuple[Image.Image, float]:
    image = Image.open(DATA_DIR / "PNGImages" / name).convert("RGB")
    return image, resize_scale(*image.size)


def plot_qualitative(path: Path) -> None:
    """Figure 6 : deux images, piétons annotés puis boîtes des deux modèles à 0,90."""
    fine_tuned = by_image(load_json(FINE_TUNED_PATH))
    baseline = by_image(load_json(BASELINE_PATH))

    fig, axes = plt.subplots(len(QUALITATIVE_IMAGES), 2, figsize=(13, 11.8), squeeze=False)
    for row, name in enumerate(QUALITATIVE_IMAGES):
        image, scale = _load_image(name)
        stem = name.replace(".png", "")
        for col, (record, color, label) in enumerate(
            (
                (fine_tuned[name], COLOR_BOX_FINE_TUNED, "entraîné"),
                (baseline[name], COLOR_BOX_BASELINE, "départ"),
            )
        ):
            ax = axes[row][col]
            ax.imshow(image)
            _draw_boxes(ax, mask_boxes(name), 1.0, COLOR_GT)
            boxes, scores = _filter(record, SCORE_THRESHOLD)
            _draw_boxes(ax, boxes, scale, color, scores)
            mean_score = float(np.mean(scores)) if scores else 0.0
            ax.set_title(
                f"{stem} — {mean_score:.2f} : {len(boxes)} boîtes à 0.90 ({label})",
                fontsize=11,
            )
            ax.axis("off")

    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)


def plot_gallery(path: Path) -> None:
    """Figure 7 : six images de test, boîtes du modèle entraîné au seuil 0,90."""
    fine_tuned = by_image(load_json(FINE_TUNED_PATH))

    n_cols = 3
    n_rows = (len(GALLERY_IMAGES) + n_cols - 1) // n_cols
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(14.6, 10.4), squeeze=False)
    for ax, name in zip(axes.flat, GALLERY_IMAGES):
        image, scale = _load_image(name)
        ax.imshow(image)
        _draw_boxes(ax, mask_boxes(name), 1.0, COLOR_GT)
        boxes, scores = _filter(fine_tuned[name], SCORE_THRESHOLD)
        _draw_boxes(ax, boxes, scale, COLOR_BOX_FINE_TUNED, scores)
        stem = name.replace(".png", "")
        ax.set_title(f"{stem} — {len(boxes)} boîtes", fontsize=11)
        ax.axis("off")

    for ax in axes.flat[len(GALLERY_IMAGES) :]:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()

    output_dir: Path = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    metrics = load_json(METRICS_PATH)
    targets = [
        ("fig4_metrics.png", lambda p: plot_metrics(metrics, p)),
        ("fig5_fp_per_image.png", lambda p: plot_fp_per_image(metrics, p)),
        ("fig6_qualitative.png", plot_qualitative),
        ("fig7_gallery.png", plot_gallery),
    ]
    for name, plot in targets:
        path = output_dir / name
        plot(path)
        print(f"Figure écrite : {path}")


if __name__ == "__main__":
    main()
