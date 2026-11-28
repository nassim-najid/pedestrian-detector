"""Démo Streamlit — détection de piétons sur Penn-Fudan (partie C).

Lance avec ::

    .venv\Scripts\python.exe -m streamlit run app.py

Interface guidée en quatre onglets : explorer une image, comparer les modèles,
analyser les erreurs et comprendre les métriques/couleurs.
"""

from __future__ import annotations

import html
import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageDraw

from src.annotations import DATA_DIR, mask_boxes
from src.pennfudan import resize_scale

ROOT = Path(__file__).resolve().parent
SPLIT_PATH = ROOT / "data" / "splits.json"
PREDICTIONS_PATH = ROOT / "outputs" / "predictions_test.json"
BASELINE_PATH = ROOT / "outputs" / "baseline_predictions_test.json"
METRICS_PATH = ROOT / "outputs" / "metrics.json"
ERRORS_PATH = ROOT / "outputs" / "error_analysis.json"
PR_CURVE_PATH = ROOT / "outputs" / "pr_curve.png"
ERROR_GALLERY_PATH = ROOT / "outputs" / "error_gallery.png"

COLORS = {
    "gt": "#16a34a",   # vert
    "fine": "#dc2626", # rouge
    "base": "#2563eb", # bleu
}

CSS = """
<style>
  /* Thème clair forcé : Streamlit peut détecter le mode sombre du système et
     laisser un texte clair invisible sur notre fond clair. */
  .stApp,
  [data-testid="stAppViewContainer"],
  [data-testid="stAppViewContainer"] *,
  section[data-testid="stSidebar"],
  section[data-testid="stSidebar"] * {
    color: #0f172a !important;
  }
  .stApp {
    background: linear-gradient(180deg, #f8fafc 0%, #eef2ff 100%);
  }
  .hero, .hero * { color: #ffffff !important; }
  .hero {
    padding: 22px 28px;
    border-radius: 20px;
    background: linear-gradient(135deg, #1e3a8a 0%, #2563eb 55%, #38bdf8 100%);
    box-shadow: 0 12px 28px rgba(37, 99, 235, 0.22);
    margin-bottom: 18px;
  }
  .hero h1 { margin: 0 0 6px 0; font-size: 2rem !important; }
  .hero p { margin: 0; opacity: 0.92; }
  .card {
    background: white;
    border: 1px solid #e2e8f0;
    border-radius: 16px;
    padding: 16px;
    box-shadow: 0 6px 18px rgba(15, 23, 42, 0.06);
    margin-bottom: 12px;
  }
  .card-title { font-weight: 700; color: #0f172a !important; margin-bottom: 10px; }
  .legend-row {
    display: flex; align-items: center; gap: 10px;
    padding: 7px 0; border-bottom: 1px dashed #e2e8f0;
  }
  .legend-row:last-child { border-bottom: none; }
  .swatch { width: 16px; height: 16px; border-radius: 5px; flex: none; }
  .badge, .badge * {
    display: inline-block; color: #ffffff !important; font-weight: 700; font-size: 0.8rem;
    padding: 2px 9px; border-radius: 999px; margin-left: auto;
  }
  .muted { color: #475569 !important; font-size: 0.88rem; }
  .metric-label { color: #64748b !important; font-size: 0.85rem; font-weight: 600; }
  .metric-value { color: var(--accent) !important; font-size: 2rem; font-weight: 800; line-height: 1.1; }
  .metric-hint { color: #64748b !important; font-size: 0.8rem; margin-top: 6px; }
  .tip {
    background: #eff6ff; border-left: 4px solid #3b82f6;
    border-radius: 10px; padding: 10px 14px; color: #1e3a8a !important; font-size: 0.9rem;
  }
  section[data-testid="stSidebar"] { background: #ffffff; }
</style>
"""


@st.cache_data(show_spinner=False)
def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def by_image(records: list[dict]) -> dict[str, dict]:
    return {record["image"]: record for record in records}


def badge(text: str, color: str) -> str:
    return f'<span class="badge" style="background:{color}">{html.escape(text)}</span>'


def legend_row(color: str, title: str, description: str, count: int | None = None) -> str:
    count_html = badge(str(count), color) if count is not None else ""
    return (
        '<div class="legend-row">'
        f'<span class="swatch" style="background:{color}"></span>'
        f'<span><b>{html.escape(title)}</b> — {html.escape(description)}</span>'
        f'{count_html}'
        "</div>"
    )


def kpi_card(label: str, value: str, hint: str, color: str) -> str:
    return (
        f'<div class="card" style="--accent:{color};border-top:4px solid {color}">'
        f'<div class="metric-label">{html.escape(label)}</div>'
        f'<div class="metric-value">{html.escape(value)}</div>'
        f'<div class="metric-hint">{html.escape(hint)}</div>'
        "</div>"
    )


def overlay_boxes(
    image: Image.Image,
    boxes: list[list[float]],
    scores: list[float] | None,
    color: str,
    prefix: str,
    scale: float = 1.0,
) -> Image.Image:
    """Dessine des boîtes ; ``scale`` ramène le repère 800/1333 à l'image source."""
    draw = ImageDraw.Draw(image)
    for idx, box in enumerate(boxes):
        x1, y1, x2, y2 = np.asarray(box, dtype=float) / scale
        draw.rectangle([x1, y1, x2, y2], outline=color, width=3)
        text = prefix
        if scores is not None and idx < len(scores):
            text += f" {scores[idx]:.2f}"
        draw.text((float(x1), max(0.0, float(y1) - 15)), text, fill=color)
    return image


def detections_table(record: dict, threshold: float) -> pd.DataFrame:
    boxes = record.get("boxes", [])
    scores = record.get("scores", [])
    rows = [
        {
            "Score": round(score, 3),
            "Boîte (x1, y1, x2, y2)": ", ".join(str(int(round(v))) for v in box),
        }
        for box, score in zip(boxes, scores)
        if score >= threshold
    ]
    return pd.DataFrame(rows).sort_values("Score", ascending=False) if rows else pd.DataFrame()


def render_explorer(
    name: str,
    original: Image.Image,
    scale: float,
    gt_boxes: list[list[float]],
    fine_record: dict,
    base_record: dict,
    threshold: float,
    show_gt: bool,
    show_fine: bool,
    show_base: bool,
    show_original: bool,
) -> None:
    annotated = original.copy()

    if show_gt:
        overlay_boxes(annotated, gt_boxes, None, COLORS["gt"], "GT")
    if show_fine:
        overlay_boxes(
            annotated,
            fine_record.get("boxes", []),
            fine_record.get("scores", []),
            COLORS["fine"],
            "FT",
            scale,
        )
    if show_base:
        overlay_boxes(
            annotated,
            base_record.get("boxes", []),
            base_record.get("scores", []),
            COLORS["base"],
            "COCO",
            scale,
        )

    fine_scores = [s for s in fine_record.get("scores", []) if s >= threshold]
    base_scores = [s for s in base_record.get("scores", []) if s >= threshold]

    if show_original:
        col_original, col_annotated, right = st.columns([1, 1, 1.15])
        with col_original:
            st.subheader("Image brute")
            st.image(original, use_container_width=True)
        with col_annotated:
            st.subheader("Image annotée")
            st.image(annotated, use_container_width=True)
    else:
        col_annotated, right = st.columns([2, 1.15])
        with col_annotated:
            st.subheader("Image annotée")
            st.image(annotated, use_container_width=True)

    with right:
        st.markdown('<div class="card"><div class="card-title">Légende</div>', unsafe_allow_html=True)
        st.markdown(
            legend_row(COLORS["gt"], "Vert", "piéton annoté (vérité-terrain)", len(gt_boxes))
            + legend_row(
                COLORS["fine"], "Rouge", "détection du modèle fine-tuné", len(fine_scores)
            )
            + legend_row(
                COLORS["base"], "Bleu", "détection du baseline COCO", len(base_scores)
            ),
            unsafe_allow_html=True,
        )
        st.markdown(
            f'<div class="muted">Seuil actuel : <b>{threshold:.2f}</b> — '
            "seules les détections au-dessus sont affichées.</div></div>",
            unsafe_allow_html=True,
        )

        st.markdown('<div class="card"><div class="card-title">Détails des boîtes</div>', unsafe_allow_html=True)
        with st.expander("🟥 Modèle fine-tuné", expanded=False):
            table = detections_table(fine_record, threshold)
            st.dataframe(table, hide_index=True, use_container_width=True) if not table.empty else st.caption("Aucune détection au-dessus du seuil.")
        with st.expander("🟦 Baseline COCO", expanded=False):
            table = detections_table(base_record, threshold)
            st.dataframe(table, hide_index=True, use_container_width=True) if not table.empty else st.caption("Aucune détection au-dessus du seuil.")
        st.markdown("</div>", unsafe_allow_html=True)

        st.markdown(
            '<div class="tip">💡 Le score est la confiance du détecteur. '
            "Montez le seuil pour n’afficher que les détections les plus sûres.</div>",
            unsafe_allow_html=True,
        )


def render_compare(metrics: dict) -> None:
    baseline = metrics["baseline"]
    fine = metrics["fine_tuned"]

    cols = st.columns(3)
    with cols[0]:
        st.markdown(
            kpi_card(
                "AP@0.50 — modèle final",
                f"{fine['ap50']:.4f}",
                f"baseline : {baseline['ap50']:.4f}  |  gain : {metrics['delta_ap50']:+.4f}",
                COLORS["fine"],
            ),
            unsafe_allow_html=True,
        )
    with cols[1]:
        st.markdown(
            kpi_card(
                "Precision",
                f"{fine['precision']:.4f}",
                f"baseline : {baseline['precision']:.4f}",
                "#7c3aed",
            ),
            unsafe_allow_html=True,
        )
    with cols[2]:
        st.markdown(
            kpi_card(
                "Recall",
                f"{fine['recall']:.4f}",
                f"baseline : {baseline['recall']:.4f}",
                COLORS["gt"],
            ),
            unsafe_allow_html=True,
        )

    table = pd.DataFrame(
        [
            {
                "Modèle": "Baseline COCO",
                "AP@0.50": round(baseline["ap50"], 4),
                "Precision": round(baseline["precision"], 4),
                "Recall": round(baseline["recall"], 4),
                "TP": baseline["tp"],
                "FP": baseline["fp"],
                "FN": baseline["fn"],
            },
            {
                "Modèle": "Fine-tuné",
                "AP@0.50": round(fine["ap50"], 4),
                "Precision": round(fine["precision"], 4),
                "Recall": round(fine["recall"], 4),
                "TP": fine["tp"],
                "FP": fine["fp"],
                "FN": fine["fn"],
            },
        ]
    )
    st.subheader("Tableau comparatif")
    st.dataframe(table, hide_index=True, use_container_width=True)

    chart_data = table.set_index("Modèle")[["AP@0.50", "Precision", "Recall"]].T
    st.subheader("Vue d’ensemble")
    st.bar_chart(chart_data, height=280)

    if PR_CURVE_PATH.exists():
        st.subheader("Courbe Precision–Recall")
        st.image(str(PR_CURVE_PATH), use_container_width=True)
        st.caption(
            "Une courbe qui reste haute à droite signifie que le détecteur trouve "
            "les piétons (recall) sans trop se tromper (precision)."
        )


def render_errors(errors: dict) -> None:
    base_fp = len(errors["baseline"]["false_positives"])
    fine_fp = len(errors["fine_tuned"]["false_positives"])
    missed = len(errors["fine_tuned"]["missed"])

    cols = st.columns(3)
    with cols[0]:
        st.markdown(
            kpi_card("Faux positifs — baseline", str(base_fp), "boîtes sans piéton correspondant", COLORS["base"]),
            unsafe_allow_html=True,
        )
    with cols[1]:
        st.markdown(
            kpi_card("Faux positifs — final", str(fine_fp), "baisse grâce au fine-tuning", COLORS["fine"]),
            unsafe_allow_html=True,
        )
    with cols[2]:
        st.markdown(
            kpi_card("Détections manquées", str(missed), "piétons non trouvés", COLORS["gt"]),
            unsafe_allow_html=True,
        )

    st.markdown(
        '<div class="tip">Un <b>faux positif</b> est une boîte dessinée alors qu’il '
        "n’y a pas de piéton (ou une boîte en double). Une <b>détection manquée</b> "
        "est un piéton annoté que le modèle n’a pas trouvé.</div>",
        unsafe_allow_html=True,
    )

    if ERROR_GALLERY_PATH.exists():
        st.subheader("Galerie d’exemples")
        st.image(str(ERROR_GALLERY_PATH), use_container_width=True)
        st.caption("Rouge = faux positif · Magenta = détection manquée")

    fps = errors["fine_tuned"]["false_positives"]
    if fps:
        st.subheader("Les faux positifs les plus confiants")
        rows = sorted(fps, key=lambda item: item["score"], reverse=True)[:8]
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Image": item["image"],
                        "Score": round(item["score"], 3),
                        "Meilleur IoU": round(item["best_iou"], 3),
                    }
                    for item in rows
                ]
            ),
            hide_index=True,
            use_container_width=True,
        )


def render_help() -> None:
    st.subheader("Que representent les couleurs ?")
    st.markdown(
        '<div class="card">'
        + legend_row(COLORS["gt"], "Vert", "vérité-terrain : les piétons réellement présents")
        + legend_row(COLORS["fine"], "Rouge", "prédictions du modèle entraîné sur Penn-Fudan")
        + legend_row(COLORS["base"], "Bleu", "prédictions du modèle COCO d’origine")
        + "</div>",
        unsafe_allow_html=True,
    )

    st.subheader("Les métriques en une phrase")
    st.markdown(
        """
        - **IoU** : quotient *intersection / union* entre deux boîtes. On considère qu’une détection est correcte à partir de **0,50**.
        - **Precision** : sur toutes les boîtes prédites, la part qui correspond vraiment à un piéton.
        - **Recall** : sur tous les piétons annotés, la part que le modèle a réussi à trouver.
        - **AP@0.50** : synthèse de la courbe Precision–Recall (interpolation 11 points), moyennée image par image.
        """
    )

    st.subheader("Comment utiliser l’interface")
    st.markdown(
        """
        1. Choisissez une **image de test** dans la barre latérale.
        2. Réglez le **seuil de confiance** : plus il est haut, moins il y a de boîtes, mais elles sont plus sûres.
        3. Activez/désactivez les **couleurs** pour comparer terrain, modèle final et baseline.
        4. Ouvrez l’onglet **Comparer** pour les chiffres, ou **Erreurs** pour voir où le modèle se trompe.
        """
    )

    st.markdown(
        '<div class="tip">Le projet suit le protocole : données figées (seed 42) → '
        "entraînement → prédictions brutes → évaluation sur le même test set.</div>",
        unsafe_allow_html=True,
    )


def main() -> None:
    st.set_page_config(
        page_title="Pedestrian Detector — Penn-Fudan",
        page_icon="🚶",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.markdown(CSS, unsafe_allow_html=True)

    st.markdown(
        """
        <div class="hero">
          <h1>🚶 Détection de piétons — Penn-Fudan</h1>
          <p>Un détecteur fine-tuné face au modèle COCO d’origine : explorez les images, comparez les scores et comprenez les erreurs.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if not SPLIT_PATH.exists() or not DATA_DIR.exists():
        st.error(
            "Données introuvables. Lancez d’abord `python scripts/download_data.py` "
            "depuis la racine du dépôt."
        )
        st.stop()
    if not PREDICTIONS_PATH.exists():
        st.error("Prédictions introuvables : exécutez d’abord l’entraînement (tâche B).")
        st.stop()

    test_names = load_json(SPLIT_PATH)["test"]
    fine_by_image = by_image(load_json(PREDICTIONS_PATH))
    base_by_image = by_image(load_json(BASELINE_PATH)) if BASELINE_PATH.exists() else {}
    metrics = load_json(METRICS_PATH) if METRICS_PATH.exists() else None
    errors = load_json(ERRORS_PATH) if ERRORS_PATH.exists() else None

    st.sidebar.markdown("## 🎛️ Réglages")
    name = st.sidebar.selectbox(
        "🖼️ Image de test",
        test_names,
        help="Parcourez les 25 images du split test.",
    )
    threshold = st.sidebar.slider(
        "🎚️ Seuil de confiance",
        0.0, 1.0, 0.5, 0.05,
        help="Plus le seuil est élevé, moins il y a de boîtes affichées.",
    )
    st.sidebar.markdown("### 🎨 Couleurs affichées")
    show_gt = st.sidebar.checkbox("🟩 Vérité-terrain", value=True)
    show_fine = st.sidebar.checkbox("🟥 Modèle fine-tuné", value=True)
    show_base = st.sidebar.checkbox("🟦 Baseline COCO", value=True)
    st.sidebar.markdown("### 👀 Affichage")
    show_original = st.sidebar.checkbox("Image originale à côté", value=False)
    st.sidebar.markdown("---")
    st.sidebar.caption(
        "Astuce : commencez par le seuil 0,50, puis augmentez-le pour ne garder "
        "que les détections les plus confiantes."
    )

    tab_explore, tab_compare, tab_errors, tab_help = st.tabs(
        ["🔍 Explorer", "📊 Comparer", "⚠️ Erreurs", "ℹ️ Comprendre"]
    )

    with tab_explore:
        original = Image.open(DATA_DIR / "PNGImages" / name).convert("RGB")
        render_explorer(
            name=name,
            original=original,
            scale=resize_scale(*original.size),
            gt_boxes=mask_boxes(name),
            fine_record=fine_by_image.get(name, {}),
            base_record=base_by_image.get(name, {}),
            threshold=threshold,
            show_gt=show_gt,
            show_fine=show_fine,
            show_base=show_base,
            show_original=show_original,
        )

    with tab_compare:
        if metrics:
            render_compare(metrics)
        else:
            st.info("Lancez `python scripts/evaluate.py` pour générer les métriques.")

    with tab_errors:
        if errors:
            render_errors(errors)
        else:
            st.info("Lancez `python scripts/evaluate.py` pour générer l’analyse des erreurs.")

    with tab_help:
        render_help()


if __name__ == "__main__":
    main()
