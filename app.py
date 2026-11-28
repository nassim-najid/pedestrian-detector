"""Démo Streamlit — détection de piétons sur Penn-Fudan (partie C).

Lance avec ::

    .venv\Scripts\python.exe -m streamlit run app.py

L'application affiche une image de test, les boîtes vérité-terrain (vert),
celles du modèle fine-tuné (rouge) et celles du baseline COCO (bleu), avec les
scores et les métriques calculées par ``scripts/evaluate.py``.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import streamlit as st
from PIL import Image, ImageDraw

from src.annotations import DATA_DIR, mask_boxes
from src.pennfudan import resize_scale

ROOT = Path(__file__).resolve().parent
SPLIT_PATH = ROOT / "data" / "splits.json"
PREDICTIONS_PATH = ROOT / "outputs" / "predictions_test.json"
BASELINE_PATH = ROOT / "outputs" / "baseline_predictions_test.json"
METRICS_PATH = ROOT / "outputs" / "metrics.json"
PR_CURVE_PATH = ROOT / "outputs" / "pr_curve.png"


@st.cache_data(show_spinner=False)
def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def by_image(records: list[dict]) -> dict[str, dict]:
    return {record["image"]: record for record in records}


def overlay_boxes(
    image: Image.Image,
    boxes: list[list[float]],
    scores: list[float] | None,
    color: str,
    prefix: str,
    scale: float = 1.0,
) -> Image.Image:
    """Dessine des boîtes ; ``scale`` convertit le repère 800/1333 en original."""
    draw = ImageDraw.Draw(image)
    for idx, box in enumerate(boxes):
        x1, y1, x2, y2 = np.asarray(box, dtype=float) / scale
        draw.rectangle([x1, y1, x2, y2], outline=color, width=3)
        text = prefix
        if scores is not None and idx < len(scores):
            text += f" {scores[idx]:.2f}"
        draw.text((float(x1), max(0.0, float(y1) - 14)), text, fill=color)
    return image


def main() -> None:
    st.set_page_config(page_title="Pedestrian Detector — Penn-Fudan", layout="wide")
    st.title("Détection de piétons — Penn-Fudan")
    st.caption(
        "Faster R-CNN ResNet-50 FPN fine-tuné vs baseline COCO, évalué sur le split test."
    )

    if not SPLIT_PATH.exists() or not DATA_DIR.exists():
        st.error(
            "Données introuvables. Lancez d'abord `python scripts/download_data.py` "
            "depuis la racine du dépôt."
        )
        st.stop()
    if not PREDICTIONS_PATH.exists():
        st.error("Prédictions introuvables : exécutez d'abord l'entraînement (tâche B).")
        st.stop()

    test_names = load_json(SPLIT_PATH)["test"]
    predictions = by_image(load_json(PREDICTIONS_PATH))
    baseline = by_image(load_json(BASELINE_PATH)) if BASELINE_PATH.exists() else {}

    st.sidebar.header("Réglages")
    name = st.sidebar.selectbox("Image de test", test_names)
    threshold = st.sidebar.slider("Seuil de score", 0.0, 1.0, 0.5, 0.05)
    show_gt = st.sidebar.checkbox("Vérité-terrain (vert)", value=True)
    show_fine = st.sidebar.checkbox("Modèle fine-tuné (rouge)", value=True)
    show_baseline = st.sidebar.checkbox("Baseline COCO (bleu)", value=True)

    original = Image.open(DATA_DIR / "PNGImages" / name).convert("RGB")
    scale = resize_scale(*original.size)
    annotated = original.copy()

    if show_gt:
        gt_boxes = mask_boxes(name)
        overlay_boxes(annotated, gt_boxes, None, "green", "GT")

    if show_fine and name in predictions:
        record = predictions[name]
        boxes = record["boxes"]
        scores = record["scores"]
        keep = [score >= threshold for score in scores]
        overlay_boxes(
            annotated,
            [box for box, ok in zip(boxes, keep) if ok],
            [score for score, ok in zip(scores, keep) if ok],
            "red",
            "FT",
            scale,
        )

    if show_baseline and name in baseline:
        record = baseline[name]
        boxes = record["boxes"]
        scores = record["scores"]
        keep = [score >= threshold for score in scores]
        overlay_boxes(
            annotated,
            [box for box, ok in zip(boxes, keep) if ok],
            [score for score, ok in zip(scores, keep) if ok],
            "blue",
            "COCO",
            scale,
        )

    col_image, col_info = st.columns([2, 1])

    with col_image:
        st.subheader(f"{name}  ({original.width}×{original.height})")
        st.image(annotated, use_container_width=True)
        st.caption("Vert : vérité-terrain · Rouge : fine-tuné · Bleu : baseline COCO")

    with col_info:
        st.subheader("Métriques sur le test set")
        if METRICS_PATH.exists():
            metrics = load_json(METRICS_PATH)
            rows = []
            for key, label in (("baseline", "Baseline COCO"), ("fine_tuned", "Fine-tuné")):
                values = metrics[key]
                rows.append(
                    {
                        "Modèle": label,
                        "AP@0.50": round(values["ap50"], 4),
                        "Precision": round(values["precision"], 4),
                        "Recall": round(values["recall"], 4),
                        "TP": values["tp"],
                        "FP": values["fp"],
                        "FN": values["fn"],
                    }
                )
            st.dataframe(rows, hide_index=True, use_container_width=True)
            st.metric(
                "Gain AP@0.50 (fine-tuné − baseline)",
                f"{metrics['delta_ap50']:+.4f}",
            )
        else:
            st.info("Lancez `python scripts/evaluate.py` pour générer les métriques.")

        if PR_CURVE_PATH.exists():
            st.subheader("Courbe Precision–Recall")
            st.image(str(PR_CURVE_PATH), use_container_width=True)

        st.subheader("Détections sur cette image")
        st.markdown(
            f"- Vérité-terrain : **{len(mask_boxes(name))}** piétons\n"
            f"- Fine-tuné (score ≥ {threshold:.2f}) : "
            f"**{sum(s >= threshold for s in predictions.get(name, {}).get('scores', []))}**\n"
            f"- Baseline COCO (score ≥ {threshold:.2f}) : "
            f"**{sum(s >= threshold for s in baseline.get(name, {}).get('scores', []))}**"
        )


if __name__ == "__main__":
    main()
