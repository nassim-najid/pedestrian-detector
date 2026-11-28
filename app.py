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
from urllib.parse import quote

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
  .card-title {
    font-weight: 700; color: #0f172a !important; margin-bottom: 10px;
    display: flex; align-items: center; gap: 8px;
  }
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
  .metric-label {
    color: #64748b !important; font-size: 0.85rem; font-weight: 600;
    display: flex; align-items: center; gap: 7px;
  }
  .metric-value { color: var(--accent) !important; font-size: 2rem; font-weight: 800; line-height: 1.1; }
  .metric-hint { color: #64748b !important; font-size: 0.8rem; margin-top: 6px; }
  .tip {
    background: #eff6ff; border-left: 4px solid #3b82f6;
    border-radius: 10px; padding: 10px 14px; color: #1e3a8a !important; font-size: 0.9rem;
    display: flex; align-items: flex-start; gap: 9px;
  }
  .tip svg { flex: none; margin-top: 1px; }
  .section-title {
    display: flex; align-items: center; gap: 9px;
    font-weight: 700; font-size: 1.08rem; color: #0f172a !important;
    margin: 10px 0 8px;
  }
  .section-title svg { flex: none; }
  .sidebar-label {
    display: flex; align-items: center; gap: 8px;
    font-weight: 650; color: #0f172a !important; margin: 4px 0 2px;
  }
  .sidebar-label svg { flex: none; }
  section[data-testid="stSidebar"] { background: #ffffff; }
</style>
"""

# Icônes vectorielles locales (style Feather) — aucunes dépendances réseau.
ICON_PATHS = {
    "walk": '<circle cx="13" cy="4" r="2"/><path d="m10 21 2-5-2-3-3 2"/><path d="m15 14 2 7"/><path d="M12 10l4-2 3 3"/><path d="m8 16-3 5"/>',
    "search": '<circle cx="11" cy="11" r="8"/><path d="m21 21-4.3-4.3"/>',
    "chart": '<path d="M3 3v18h18"/><path d="M7 16v-5"/><path d="M12 16V8"/><path d="M17 16v-3"/>',
    "alert": '<path d="M10.3 3.9 1.8 18a2 2 0 0 0 1.7 3h17a2 2 0 0 0 1.7-3L13.7 3.9a2 2 0 0 0-3.4 0Z"/><path d="M12 9v4"/><path d="M12 17h.01"/>',
    "info": '<circle cx="12" cy="12" r="10"/><path d="M12 16v-4"/><path d="M12 8h.01"/>',
    "sliders": '<path d="M4 21v-7"/><path d="M4 10V3"/><path d="M12 21v-9"/><path d="M12 8V3"/><path d="M20 21v-5"/><path d="M20 12V3"/><path d="M1 14h6"/><path d="M9 8h6"/><path d="M17 16h6"/>',
    "image": '<rect x="3" y="3" width="18" height="18" rx="2"/><circle cx="9" cy="9" r="2"/><path d="m21 15-5-5L5 21"/>',
    "layers": '<path d="m12 2 9 5-9 5-9-5 9-5Z"/><path d="m3 12 9 5 9-5"/><path d="m3 17 9 5 9-5"/>',
    "eye": '<path d="M2 12s3.6-7 10-7 10 7 10 7-3.6 7-10 7-10-7-10-7Z"/><circle cx="12" cy="12" r="3"/>',
    "zoom": '<circle cx="11" cy="11" r="7"/><path d="m20 20-3.5-3.5"/><path d="M11 8v6"/><path d="M8 11h6"/>',
    "move": '<path d="M12 2v20"/><path d="M2 12h20"/><path d="m8 6 4-4 4 4"/><path d="m8 18 4 4 4-4"/><path d="m6 8-4 4 4 4"/><path d="m18 8 4 4-4 4"/>',
    "target": '<circle cx="12" cy="12" r="10"/><circle cx="12" cy="12" r="6"/><circle cx="12" cy="12" r="2"/>',
    "check": '<path d="M20 6 9 17l-5-5"/>',
    "sparkles": '<path d="m12 3-1.4 4.6L6 9l4.6 1.4L12 15l1.4-4.6L18 9l-4.6-1.4L12 3Z"/><path d="M19 15v4"/><path d="M17 17h4"/>',
}

TAB_ICONS = ("search", "chart", "alert", "info")


def icon(name: str, size: int = 18) -> str:
    """SVG en ligne, la couleur suit le texte environnant (``currentColor``)."""
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" '
        'viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" '
        f'stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">{ICON_PATHS[name]}</svg>'
    )


def tab_icons_css() -> str:
    """Ajoute une icône vectorielle devant chaque onglet Streamlit."""
    rules = []
    for index, name in enumerate(TAB_ICONS):
        svg = (
            "<svg xmlns='http://www.w3.org/2000/svg' width='16' height='16' "
            "viewBox='0 0 24 24' fill='none' stroke='%230f172a' stroke-width='2' "
            f"stroke-linecap='round' stroke-linejoin='round'>{ICON_PATHS[name]}</svg>"
        )
        uri = "data:image/svg+xml," + quote(svg)
        rules.append(
            f'[data-testid="stTab"][data-key="{index}"]::before {{'
            'content:"";display:inline-block;width:16px;height:16px;'
            'margin-right:8px;vertical-align:-3px;'
            f'background-image:url("{uri}");background-size:contain;'
            'background-repeat:no-repeat;}'
        )
    return "\n".join(rules)


def section_title(text: str, name: str) -> str:
    return f'<div class="section-title">{icon(name)} {html.escape(text)}</div>'


def sidebar_label(text: str, name: str) -> str:
    return f'<div class="sidebar-label">{icon(name, 16)} {html.escape(text)}</div>'


@st.cache_data(show_spinner=False)
def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def by_image(records: list[dict]) -> dict[str, dict]:
    return {record["image"]: record for record in records}


def badge(text: str, color: str) -> str:
    return f'<span class="badge" style="background:{color}">{html.escape(text)}</span>'


def legend_row(
    color: str, title: str, description: str, count: int | None = None, name: str = "check"
) -> str:
    count_html = badge(str(count), color) if count is not None else ""
    return (
        '<div class="legend-row">'
        f'<span class="swatch" style="background:{color}"></span>'
        f'{icon(name, 16)}'
        f'<span><b>{html.escape(title)}</b> — {html.escape(description)}</span>'
        f'{count_html}'
        "</div>"
    )


def kpi_card(label: str, value: str, hint: str, color: str, name: str = "target") -> str:
    return (
        f'<div class="card" style="--accent:{color};border-top:4px solid {color}">'
        f'<div class="metric-label">{icon(name, 15)} {html.escape(label)}</div>'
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


def zoom_crop(image: Image.Image, zoom: float, pan_x: float, pan_y: float) -> Image.Image:
    """Recadre l'image pour un zoom 1× à 4× ; ``pan_x``/``pan_y`` sont en %."""
    if zoom <= 1.0:
        return image
    width, height = image.size
    crop_w = max(1, int(width / zoom))
    crop_h = max(1, int(height / zoom))
    left = int(pan_x / 100 * (width - crop_w))
    top = int(pan_y / 100 * (height - crop_h))
    return image.crop((left, top, left + crop_w, top + crop_h))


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
    zoom: float,
    pan_x: float,
    pan_y: float,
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

    view_original = zoom_crop(original, zoom, pan_x, pan_y)
    view_annotated = zoom_crop(annotated, zoom, pan_x, pan_y)
    zoom_note = f" · zoom {zoom:.1f}×" if zoom > 1.0 else ""

    if show_original:
        col_original, col_annotated, right = st.columns([1, 1, 1.15])
        with col_original:
            st.markdown(section_title("Image brute", "image"), unsafe_allow_html=True)
            st.image(view_original, use_container_width=True)
        with col_annotated:
            st.markdown(section_title(f"Image annotée{zoom_note}", "eye"), unsafe_allow_html=True)
            st.image(view_annotated, use_container_width=True)
    else:
        col_annotated, right = st.columns([2, 1.15])
        with col_annotated:
            st.markdown(section_title(f"Image annotée{zoom_note}", "eye"), unsafe_allow_html=True)
            st.image(view_annotated, use_container_width=True)

    if zoom > 1.0:
        st.caption("Utilisez les curseurs de déplacement dans la barre latérale pour explorer l’image.")

    with right:
        st.markdown(f'<div class="card"><div class="card-title">{icon("layers", 16)} Légende</div>', unsafe_allow_html=True)
        st.markdown(
            legend_row(
                COLORS["gt"], "Vert", "piéton annoté (vérité-terrain)", len(gt_boxes), "check"
            )
            + legend_row(
                COLORS["fine"], "Rouge", "détection du modèle fine-tuné", len(fine_scores), "target"
            )
            + legend_row(
                COLORS["base"], "Bleu", "détection du baseline COCO", len(base_scores), "layers"
            ),
            unsafe_allow_html=True,
        )
        st.markdown(
            f'<div class="muted">Seuil actuel : <b>{threshold:.2f}</b> — '
            "seules les détections au-dessus sont affichées.</div></div>",
            unsafe_allow_html=True,
        )

        st.markdown(f'<div class="card"><div class="card-title">{icon("target", 16)} Détails des boîtes</div>', unsafe_allow_html=True)
        with st.expander("Modèle fine-tuné", expanded=False):
            st.markdown(section_title("Modèle fine-tuné", "target"), unsafe_allow_html=True)
            table = detections_table(fine_record, threshold)
            st.dataframe(table, hide_index=True, use_container_width=True) if not table.empty else st.caption("Aucune détection au-dessus du seuil.")
        with st.expander("Baseline COCO", expanded=False):
            st.markdown(section_title("Baseline COCO", "layers"), unsafe_allow_html=True)
            table = detections_table(base_record, threshold)
            st.dataframe(table, hide_index=True, use_container_width=True) if not table.empty else st.caption("Aucune détection au-dessus du seuil.")
        st.markdown("</div>", unsafe_allow_html=True)

        st.markdown(
            f'<div class="tip">{icon("sparkles", 17)}<span>Le score est la confiance du détecteur. '
            "Montez le seuil pour n’afficher que les détections les plus sûres.</span></div>",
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
                "target",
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
                "check",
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
                "eye",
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
    st.markdown(section_title("Tableau comparatif", "layers"), unsafe_allow_html=True)
    st.dataframe(table, hide_index=True, use_container_width=True)

    chart_data = table.set_index("Modèle")[["AP@0.50", "Precision", "Recall"]].T
    st.markdown(section_title("Vue d’ensemble", "chart"), unsafe_allow_html=True)
    st.bar_chart(chart_data, height=280)

    if PR_CURVE_PATH.exists():
        st.markdown(section_title("Courbe Precision–Recall", "chart"), unsafe_allow_html=True)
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
            kpi_card("Faux positifs — baseline", str(base_fp), "boîtes sans piéton correspondant", COLORS["base"], "alert"),
            unsafe_allow_html=True,
        )
    with cols[1]:
        st.markdown(
            kpi_card("Faux positifs — final", str(fine_fp), "baisse grâce au fine-tuning", COLORS["fine"], "alert"),
            unsafe_allow_html=True,
        )
    with cols[2]:
        st.markdown(
            kpi_card("Détections manquées", str(missed), "piétons non trouvés", COLORS["gt"], "eye"),
            unsafe_allow_html=True,
        )

    st.markdown(
        f'<div class="tip">{icon("info", 17)}<span>Un <b>faux positif</b> est une boîte dessinée alors qu’il '
        "n’y a pas de piéton (ou une boîte en double). Une <b>détection manquée</b> "
        "est un piéton annoté que le modèle n’a pas trouvé.</span></div>",
        unsafe_allow_html=True,
    )

    if ERROR_GALLERY_PATH.exists():
        st.markdown(section_title("Galerie d’exemples", "image"), unsafe_allow_html=True)
        st.image(str(ERROR_GALLERY_PATH), use_container_width=True)
        st.caption("Rouge = faux positif · Magenta = détection manquée")

    fps = errors["fine_tuned"]["false_positives"]
    if fps:
        st.markdown(section_title("Les faux positifs les plus confiants", "alert"), unsafe_allow_html=True)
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
    st.markdown(section_title("Que representent les couleurs ?", "layers"), unsafe_allow_html=True)
    st.markdown(
        '<div class="card">'
        + legend_row(
            COLORS["gt"], "Vert", "vérité-terrain : les piétons réellement présents", name="check"
        )
        + legend_row(
            COLORS["fine"], "Rouge", "prédictions du modèle entraîné sur Penn-Fudan", name="target"
        )
        + legend_row(
            COLORS["base"], "Bleu", "prédictions du modèle COCO d’origine", name="layers"
        )
        + "</div>",
        unsafe_allow_html=True,
    )

    st.markdown(section_title("Les métriques en une phrase", "info"), unsafe_allow_html=True)
    st.markdown(
        """
        - **IoU** : quotient *intersection / union* entre deux boîtes. On considère qu’une détection est correcte à partir de **0,50**.
        - **Precision** : sur toutes les boîtes prédites, la part qui correspond vraiment à un piéton.
        - **Recall** : sur tous les piétons annotés, la part que le modèle a réussi à trouver.
        - **AP@0.50** : synthèse de la courbe Precision–Recall (interpolation 11 points), moyennée image par image.
        """
    )

    st.markdown(section_title("Comment utiliser l’interface", "sliders"), unsafe_allow_html=True)
    st.markdown(
        """
        1. Choisissez une **image de test** dans la barre latérale.
        2. Réglez le **seuil de confiance** : plus il est haut, moins il y a de boîtes, mais elles sont plus sûres.
        3. Activez/désactivez les **couleurs** pour comparer terrain, modèle final et baseline.
        4. Utilisez le **zoom** et les curseurs de déplacement pour inspecter les détails d’une boîte.
        5. Ouvrez l’onglet **Comparer** pour les chiffres, ou **Erreurs** pour voir où le modèle se trompe.
        """
    )

    st.markdown(
        f'<div class="tip">{icon("sparkles", 17)}<span>Le projet suit le protocole : données figées (seed 42) → '
        "entraînement → prédictions brutes → évaluation sur le même test set.</span></div>",
        unsafe_allow_html=True,
    )


def main() -> None:
    st.set_page_config(
        page_title="Pedestrian Detector — Penn-Fudan",
        page_icon=":material/directions_walk:",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.markdown(CSS, unsafe_allow_html=True)
    st.markdown(f"<style>{tab_icons_css()}</style>", unsafe_allow_html=True)

    st.markdown(
        f"""
        <div class="hero">
          <h1>{icon('walk', 30)} Détection de piétons — Penn-Fudan</h1>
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

    st.sidebar.markdown(section_title("Réglages", "sliders"), unsafe_allow_html=True)

    st.sidebar.markdown(sidebar_label("Image de test", "image"), unsafe_allow_html=True)
    name = st.sidebar.selectbox(
        "Image de test",
        test_names,
        label_visibility="collapsed",
        help="Parcourez les 25 images du split test.",
    )

    st.sidebar.markdown(sidebar_label("Seuil de confiance", "sliders"), unsafe_allow_html=True)
    threshold = st.sidebar.slider(
        "Seuil de confiance",
        0.0, 1.0, 0.5, 0.05,
        label_visibility="collapsed",
        help="Plus le seuil est élevé, moins il y a de boîtes affichées.",
    )

    st.sidebar.markdown(section_title("Couleurs affichées", "layers"), unsafe_allow_html=True)
    st.sidebar.markdown(sidebar_label("Vérité-terrain", "check"), unsafe_allow_html=True)
    show_gt = st.sidebar.checkbox("Vérité-terrain", value=True, label_visibility="collapsed")
    st.sidebar.markdown(sidebar_label("Modèle fine-tuné", "target"), unsafe_allow_html=True)
    show_fine = st.sidebar.checkbox("Modèle fine-tuné", value=True, label_visibility="collapsed")
    st.sidebar.markdown(sidebar_label("Baseline COCO", "layers"), unsafe_allow_html=True)
    show_base = st.sidebar.checkbox("Baseline COCO", value=True, label_visibility="collapsed")

    st.sidebar.markdown(section_title("Affichage", "eye"), unsafe_allow_html=True)
    st.sidebar.markdown(sidebar_label("Zoom", "zoom"), unsafe_allow_html=True)
    zoom = st.sidebar.slider(
        "Zoom",
        1.0, 4.0, 1.0, 0.25,
        label_visibility="collapsed",
        help="Agrandit l’image ; revenez à 1× pour voir l’image complète.",
    )
    pan_x = 50.0
    pan_y = 50.0
    if zoom > 1.0:
        st.sidebar.markdown(sidebar_label("Déplacement horizontal", "move"), unsafe_allow_html=True)
        pan_x = st.sidebar.slider(
            "Déplacement horizontal", 0, 100, 50, label_visibility="collapsed"
        )
        st.sidebar.markdown(sidebar_label("Déplacement vertical", "move"), unsafe_allow_html=True)
        pan_y = st.sidebar.slider(
            "Déplacement vertical", 0, 100, 50, label_visibility="collapsed"
        )

    st.sidebar.markdown(sidebar_label("Image originale à côté", "image"), unsafe_allow_html=True)
    show_original = st.sidebar.checkbox(
        "Image originale à côté", value=False, label_visibility="collapsed"
    )
    st.sidebar.markdown("---")
    st.sidebar.caption(
        "Astuce : commencez par le seuil 0,50, puis augmentez-le pour ne garder "
        "que les détections les plus confiantes."
    )

    tab_explore, tab_compare, tab_errors, tab_help = st.tabs(
        ["Explorer", "Comparer", "Erreurs", "Comprendre"]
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
            zoom=zoom,
            pan_x=pan_x,
            pan_y=pan_y,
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
