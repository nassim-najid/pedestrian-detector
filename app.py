r"""Démo Streamlit — détection de piétons sur Penn-Fudan (partie C).

Lance avec ::

    .venv\Scripts\python.exe -m streamlit run app.py

Interface guidée en trois onglets : explorer une image, comparer les modèles
et analyser les erreurs.
"""

from __future__ import annotations

import base64
import html
import json
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageDraw

from src.annotations import DATA_DIR, mask_boxes
from src.geometry import resize_scale
from src.metrics import match_detections

ROOT = Path(__file__).resolve().parent
SPLIT_PATH = ROOT / "data" / "splits.json"
PREDICTIONS_PATH = ROOT / "outputs" / "predictions_test.json"
BASELINE_PATH = ROOT / "outputs" / "baseline_predictions_test.json"
METRICS_PATH = ROOT / "outputs" / "metrics.json"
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
    padding: 18px 26px;
    border-radius: 20px;
    background: linear-gradient(135deg, #1e3a8a 0%, #2563eb 55%, #38bdf8 100%);
    box-shadow: 0 12px 28px rgba(37, 99, 235, 0.22);
    margin-bottom: 18px;
  }
  .hero h1 { margin: 0; font-size: 2rem !important; }
  .hero [data-testid="stHeaderActionElements"] { display: none !important; }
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
  .legend-bar {
    display: flex; flex-wrap: wrap; justify-content: center; align-items: center;
    gap: 10px 26px; background: #ffffff; border: 1px solid #e2e8f0;
    border-radius: 16px; padding: 14px 20px; margin: 14px auto 8px;
    box-shadow: 0 6px 18px rgba(15, 23, 42, 0.06);
  }
  .legend-item { display: flex; align-items: center; gap: 9px; }
  .swatch { width: 16px; height: 16px; border-radius: 5px; flex: none; }
  .muted { color: #475569 !important; font-size: 0.88rem; }
  .metric-label {
    color: #64748b !important; font-size: 0.85rem; font-weight: 600;
    display: flex; align-items: center; gap: 7px;
  }
  .metric-value { color: var(--accent) !important; font-size: 2rem; font-weight: 800; line-height: 1.1; }
  .metric-hint { color: #64748b !important; font-size: 0.8rem; margin-top: 6px; }
  .error-grid {
    display: grid; grid-template-columns: 2.2fr 1fr; gap: 16px;
    align-items: stretch; margin-bottom: 14px;
  }
  .stat-card {
    background: #ffffff; border: 1px solid #e2e8f0; border-radius: 18px;
    padding: 18px 22px; box-shadow: 0 6px 18px rgba(15, 23, 42, 0.06);
  }
  .stat-card-title {
    display: flex; align-items: center; gap: 8px;
    font-weight: 700; color: #0f172a !important; margin-bottom: 14px;
  }
  .stat-card-title svg { flex: none; }
  .fp-row { display: flex; align-items: stretch; flex-wrap: wrap; }
  .fp-col { flex: 1 1 90px; text-align: center; padding: 4px 10px; }
  .fp-model {
    display: flex; align-items: center; justify-content: center; gap: 7px;
    color: #475569 !important; font-weight: 650; font-size: 0.88rem;
  }
  .fp-value { font-size: 2.6rem; font-weight: 800; line-height: 1.1; margin: 6px 0 2px; }
  .fp-caption { color: #64748b !important; font-size: 0.83rem; }
  .fp-bar {
    height: 7px; border-radius: 999px; background: #eef2f7;
    margin: 10px auto 0; max-width: 150px; overflow: hidden;
  }
  .fp-bar span { display: block; height: 100%; border-radius: 999px; }
  .fp-improvement {
    flex: 0 0 120px; display: flex; flex-direction: column; justify-content: center;
    align-items: center; padding: 4px 12px; text-align: center;
    border-left: 1px dashed #e2e8f0; border-right: 1px dashed #e2e8f0;
  }
  .fp-delta { font-size: 1.8rem; font-weight: 800; color: #16a34a !important; line-height: 1.1; }
  .missed-card { display: flex; flex-direction: column; }
  .missed-body {
    flex: 1; display: flex; flex-direction: column;
    align-items: center; justify-content: center; text-align: center;
    padding-bottom: 8px;
  }
  @media (max-width: 780px) {
    .error-grid { grid-template-columns: 1fr; }
    .fp-improvement {
      flex: 1 1 100%; border-left: none; border-right: none;
      border-top: 1px dashed #e2e8f0; border-bottom: 1px dashed #e2e8f0;
      padding: 14px 18px;
    }
  }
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
  /* Sélecteur d'images épuré : pas d'en-tête ni de barre d'outils. */
  .st-key-image_picker_shell {
    height: 235px;
    flex: none !important;
    overflow: hidden;
  }
  .st-key-image_picker_shell [data-testid="stDataFrame"] {
    margin-top: -93px;
  }
  .st-key-image_picker_shell [data-testid="stElementToolbar"] {
    display: none !important;
  }
  /* Tableaux statiques : en-têtes alignés au choix, sans barre d'actions. */
  .table-card {
    background: #ffffff; border: 1px solid #e2e8f0; border-radius: 16px;
    overflow: hidden; margin-bottom: 6px;
    box-shadow: 0 6px 18px rgba(15, 23, 42, 0.06);
  }
  .table-card table { width: 100%; border-collapse: collapse; font-size: 0.92rem; }
  .table-card th,
  .table-card td { padding: 11px 16px; border-bottom: 1px solid #eef2f7; }
  .table-card thead th {
    background: #f8fafc; font-weight: 700; color: #0f172a !important;
  }
  .table-card tbody tr:last-child td { border-bottom: none; }
  .table-card tbody tr:hover td { background: #f8fafc; }
  .table-card .align-left { text-align: left; }
  .table-card .align-center { text-align: center; }
  /* Pas de bandeau vide au-dessus du titre et de la première section latérale. */
  [data-testid="stMainBlockContainer"] { padding-top: 0.75rem; }
  /* Barre latérale repliée : libérer la place du bandeau blanc de la flèche. */
  .stApp:has(section[data-testid="stSidebar"][data-collapsed="true"])
    [data-testid="stMainBlockContainer"] {
    padding-top: 4.25rem;
  }
  section[data-testid="stSidebar"] [data-testid="stSidebarHeader"] {
    height: 0; min-height: 0; margin: 0; padding: 0; overflow: visible;
  }
  section[data-testid="stSidebar"] [data-testid="stLogoSpacer"] { display: none; }
  section[data-testid="stSidebar"] [data-testid="stSidebarCollapseButton"] {
    position: absolute; top: 8px; right: 10px; z-index: 10;
  }
  /* Tout tient dans la barre latérale : pas de barre de défilement visible. */
  section[data-testid="stSidebar"] [data-testid="stSidebarUserContent"] {
    padding-bottom: 1rem;
  }
  section[data-testid="stSidebar"] [data-testid="stSidebarContent"] {
    scrollbar-width: none;
  }
  section[data-testid="stSidebar"] [data-testid="stSidebarContent"]::-webkit-scrollbar {
    display: none;
  }
  /* Graphique du seuil : pas de barre d'outils au survol. */
  .st-key-threshold_curve [data-testid="stElementToolbar"] {
    display: none !important;
  }
  section[data-testid="stSidebar"] { background: #ffffff; }
</style>
"""

# Icônes vectorielles locales (style Feather) — aucunes dépendances réseau.
ICON_PATHS = {
    "search": '<circle cx="11" cy="11" r="8"/><path d="m21 21-4.3-4.3"/>',
    "chart": '<path d="M3 3v18h18"/><path d="M7 16v-5"/><path d="M12 16V8"/><path d="M17 16v-3"/>',
    "alert": '<path d="M10.3 3.9 1.8 18a2 2 0 0 0 1.7 3h17a2 2 0 0 0 1.7-3L13.7 3.9a2 2 0 0 0-3.4 0Z"/><path d="M12 9v4"/><path d="M12 17h.01"/>',
    "sliders": '<path d="M4 21v-7"/><path d="M4 10V3"/><path d="M12 21v-9"/><path d="M12 8V3"/><path d="M20 21v-5"/><path d="M20 12V3"/><path d="M1 14h6"/><path d="M9 8h6"/><path d="M17 16h6"/>',
    "image": '<rect x="3" y="3" width="18" height="18" rx="2"/><circle cx="9" cy="9" r="2"/><path d="m21 15-5-5L5 21"/>',
    "layers": '<path d="m12 2 9 5-9 5-9-5 9-5Z"/><path d="m3 12 9 5 9-5"/><path d="m3 17 9 5 9-5"/>',
    "target": '<circle cx="12" cy="12" r="10"/><circle cx="12" cy="12" r="6"/><circle cx="12" cy="12" r="2"/>',
    "check": '<path d="M20 6 9 17l-5-5"/>',
    "scan": '<path d="M3 7V5a2 2 0 0 1 2-2h2"/><path d="M17 3h2a2 2 0 0 1 2 2v2"/><path d="M21 17v2a2 2 0 0 1-2 2h-2"/><path d="M7 21H5a2 2 0 0 1-2-2v-2"/><path d="M9 12h6"/>',
}


def icon(name: str, size: int = 18) -> str:
    """SVG en ligne, la couleur suit le texte environnant (``currentColor``)."""
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" '
        'viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" '
        f'stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">{ICON_PATHS[name]}</svg>'
    )


def section_title(text: str, name: str) -> str:
    return f'<div class="section-title">{icon(name)} {html.escape(text)}</div>'


def html_table(
    headers: list[str],
    rows: list[list[str]],
    header_align: list[str],
    body_align: list[str],
) -> str:
    """Tableau HTML statique avec un alignement explicite par colonne."""
    head = "".join(
        f'<th class="align-{align}">{html.escape(label)}</th>'
        for label, align in zip(headers, header_align)
    )
    body = "".join(
        "<tr>"
        + "".join(
            f'<td class="align-{align}">{html.escape(value)}</td>'
            for value, align in zip(row, body_align)
        )
        + "</tr>"
        for row in rows
    )
    return (
        '<div class="table-card"><table>'
        f"<thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>"
    )


@st.cache_data(show_spinner=False)
def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


@st.cache_data(show_spinner=False)
def image_thumbnails(names: tuple[str, ...]) -> dict[str, str]:
    """Vignettes en data URL : le sélecteur montre les images, pas seulement leur nom."""
    thumbnails: dict[str, str] = {}
    for name in names:
        image = Image.open(DATA_DIR / "PNGImages" / name).convert("RGB")
        image.thumbnail((160, 120))
        buffer = BytesIO()
        image.save(buffer, format="JPEG", quality=70)
        encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
        thumbnails[name] = f"data:image/jpeg;base64,{encoded}"
    return thumbnails


def by_image(records: list[dict]) -> dict[str, dict]:
    return {record["image"]: record for record in records}


@st.cache_data(show_spinner=False)
def ground_truth_boxes(names: tuple[str, ...]) -> dict[str, list[list[float]]]:
    """Boîtes des piétons annotés ramenées dans le repère 800/1333 des prédictions."""
    truth: dict[str, list[list[float]]] = {}
    for name in names:
        with Image.open(DATA_DIR / "PNGImages" / name) as image:
            scale = resize_scale(*image.size)
        truth[name] = (np.asarray(mask_boxes(name), dtype=float) * scale).tolist()
    return truth


def metrics_at_threshold(
    records: dict[str, dict],
    gt_by_image: dict[str, list[list[float]]],
    threshold: float,
    iou_threshold: float = 0.5,
) -> dict[str, float | int]:
    """Recalcule TP/FP/FN, précision et rappel au seuil de confiance courant."""
    total_gt = total_tp = total_fp = 0
    for name, gt in gt_by_image.items():
        record = records.get(name, {})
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
    return {
        "threshold": threshold,
        "num_gt": total_gt,
        "tp": total_tp,
        "fp": total_fp,
        "fn": total_gt - total_tp,
        "precision": total_tp / max(total_tp + total_fp, 1),
        "recall": total_tp / max(total_gt, 1),
    }


# Pas de 0,05 : assez fin pour voir le compromis sans surcharger le tableau.
SWEEP_THRESHOLDS = tuple(round(0.05 * index, 2) for index in range(20))


@st.cache_data(show_spinner=False)
def threshold_sweep(
    fine_records: dict[str, dict],
    base_records: dict[str, dict],
    gt_by_image: dict[str, list[list[float]]],
    thresholds: tuple[float, ...] = SWEEP_THRESHOLDS,
) -> pd.DataFrame:
    """Précision, rappel et erreurs des deux modèles pour chaque seuil."""
    rows = []
    for threshold in thresholds:
        row: dict[str, float | int] = {"Seuil": threshold}
        for label, records in (("entraîné", fine_records), ("départ", base_records)):
            result = metrics_at_threshold(records, gt_by_image, threshold)
            row[f"Précision ({label})"] = result["precision"]
            row[f"Rappel ({label})"] = result["recall"]
            row[f"FP ({label})"] = result["fp"]
            row[f"FN ({label})"] = result["fn"]
        rows.append(row)
    return pd.DataFrame(rows)


def legend_item(color: str, label: str) -> str:
    return (
        '<div class="legend-item">'
        f'<span class="swatch" style="background:{color}"></span>'
        f"<b>{html.escape(label)}</b>"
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


def above_threshold(record: dict, threshold: float) -> tuple[list[list[float]], list[float]]:
    """Ne garde que les boîtes dont le score atteint le seuil."""
    pairs = [
        (box, score)
        for box, score in zip(record.get("boxes", []), record.get("scores", []))
        if score >= threshold
    ]
    return [box for box, _ in pairs], [score for _, score in pairs]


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
    fine_boxes, fine_scores = above_threshold(fine_record, threshold)
    base_boxes, base_scores = above_threshold(base_record, threshold)

    if show_gt:
        overlay_boxes(annotated, gt_boxes, None, COLORS["gt"], "annoté")
    if show_fine:
        overlay_boxes(
            annotated,
            fine_boxes,
            fine_scores,
            COLORS["fine"],
            "entraîné",
            scale,
        )
    if show_base:
        overlay_boxes(
            annotated,
            base_boxes,
            base_scores,
            COLORS["base"],
            "départ",
            scale,
        )

    if show_original:
        col_original, col_annotated = st.columns(2)
        with col_original:
            st.markdown(section_title("Image d’origine", "image"), unsafe_allow_html=True)
            st.image(original, width="stretch")
        with col_annotated:
            st.markdown(section_title("Détections", "scan"), unsafe_allow_html=True)
            st.image(annotated, width="stretch")
    else:
        _, col_annotated, _ = st.columns([1, 2, 1])
        with col_annotated:
            st.markdown(section_title("Détections", "scan"), unsafe_allow_html=True)
            st.image(annotated, width="stretch")

    st.markdown(
        '<div class="legend-bar">'
        + legend_item(COLORS["gt"], "Piétons annotés")
        + legend_item(COLORS["fine"], "Modèle entraîné")
        + legend_item(COLORS["base"], "Modèle de départ")
        + "</div>",
        unsafe_allow_html=True,
    )
    st.markdown(
        f'<div class="muted" style="margin-bottom:10px;">'
        f"Seuil actuel : <b>{threshold:.2f}</b></div>",
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="tip"><span>Le score est la confiance du détecteur. '
        "Montez le seuil pour n’afficher que les détections les plus sûres.</span></div>",
        unsafe_allow_html=True,
    )


def render_compare(
    metrics: dict,
    live: dict,
    threshold: float,
    sweep: pd.DataFrame,
) -> None:
    baseline = metrics["baseline"]
    fine = metrics["fine_tuned"]
    base_live = live["baseline"]
    fine_live = live["fine_tuned"]

    cols = st.columns(3)
    with cols[0]:
        st.markdown(
            kpi_card(
                "AP@0.50 (score global)",
                f"{fine['ap50']:.4f}",
                f"tous seuils confondus · départ : {baseline['ap50']:.4f}",
                COLORS["fine"],
                "target",
            ),
            unsafe_allow_html=True,
        )
    with cols[1]:
        st.markdown(
            kpi_card(
                "Précision",
                f"{fine_live['precision']:.4f}",
                f"modèle de départ : {base_live['precision']:.4f}",
                "#7c3aed",
                "check",
            ),
            unsafe_allow_html=True,
        )
    with cols[2]:
        st.markdown(
            kpi_card(
                "Rappel",
                f"{fine_live['recall']:.4f}",
                f"modèle de départ : {base_live['recall']:.4f}",
                COLORS["gt"],
                "scan",
            ),
            unsafe_allow_html=True,
        )

    table = pd.DataFrame(
        [
            {
                "Modèle": "Modèle de départ (COCO)",
                "AP@0.50": round(baseline["ap50"], 4),
                "Précision": round(base_live["precision"], 4),
                "Rappel": round(base_live["recall"], 4),
            },
            {
                "Modèle": "Modèle entraîné",
                "AP@0.50": round(fine["ap50"], 4),
                "Précision": round(fine_live["precision"], 4),
                "Rappel": round(fine_live["recall"], 4),
            },
        ]
    )
    st.markdown(section_title("Tableau comparatif", "layers"), unsafe_allow_html=True)
    compare_rows = [
        [
            row["Modèle"],
            f'{row["AP@0.50"]:.4f}',
            f'{row["Précision"]:.4f}',
            f'{row["Rappel"]:.4f}',
        ]
        for _, row in table.iterrows()
    ]
    st.markdown(
        html_table(
            ["Modèle", "AP@0.50", "Précision", "Rappel"],
            compare_rows,
            ["left", "center", "center", "center"],
            ["left", "center", "center", "center"],
        ),
        unsafe_allow_html=True,
    )

    st.caption(
        f"Précision et rappel recalculés au seuil de confiance {threshold:.2f} · "
        "AP@0.50 : moyenne par image (interpolation 11 points) sur toutes les détections."
    )

    chart_data = table.set_index("Modèle")[["AP@0.50", "Précision", "Rappel"]].T
    st.markdown(section_title("Vue d’ensemble", "chart"), unsafe_allow_html=True)
    st.bar_chart(chart_data, height=280)

    if PR_CURVE_PATH.exists():
        st.markdown(section_title("Courbe précision–rappel", "chart"), unsafe_allow_html=True)
        st.image(str(PR_CURVE_PATH), width=700)

    st.markdown(
        section_title("Effet du seuil de confiance", "sliders"),
        unsafe_allow_html=True,
    )
    curve = sweep.set_index("Seuil")[
        [
            "Précision (entraîné)",
            "Rappel (entraîné)",
            "Précision (départ)",
            "Rappel (départ)",
        ]
    ]
    with st.container(key="threshold_curve"):
        st.line_chart(curve, height=300)

    key_rows = [0.0, 0.25, 0.5, 0.75, 0.9]
    key_table = sweep[sweep["Seuil"].isin(key_rows)][
        [
            "Seuil",
            "Précision (entraîné)",
            "Rappel (entraîné)",
            "FP (entraîné)",
            "FN (entraîné)",
            "FP (départ)",
        ]
    ]
    with st.container(key="threshold_table"):
        threshold_headers = [
            "Seuil",
            "Précision",
            "Rappel",
            "Faux positifs",
            "Piétons manqués",
            "Faux positifs (départ)",
        ]
        threshold_rows = [
            [
                f'{row["Seuil"]:.2f}',
                f'{row["Précision (entraîné)"]:.4f}',
                f'{row["Rappel (entraîné)"]:.4f}',
                f'{int(row["FP (entraîné)"])}',
                f'{int(row["FN (entraîné)"])}',
                f'{int(row["FP (départ)"])}',
            ]
            for _, row in key_table.iterrows()
        ]
        st.markdown(
            html_table(
                threshold_headers,
                threshold_rows,
                ["center"] * len(threshold_headers),
                ["center"] * len(threshold_headers),
            ),
            unsafe_allow_html=True,
        )


def render_errors(live: dict, threshold: float) -> None:
    base_fp = int(live["baseline"]["fp"])
    fine_fp = int(live["fine_tuned"]["fp"])
    missed = int(live["fine_tuned"]["fn"])
    reduction = base_fp - fine_fp
    reduction_pct = (reduction / base_fp * 100) if base_fp else 0.0
    max_fp = max(base_fp, fine_fp, 1)

    st.markdown(section_title("Chiffres clés", "chart"), unsafe_allow_html=True)
    missed_caption = (
        "piétons annotés non trouvés"
        if missed
        else "aucun piéton manqué sur les images de test"
    )
    st.markdown(
        '<div class="error-grid">'
        '<div class="stat-card">'
        f'<div class="stat-card-title">{icon("alert", 16)} Faux positifs</div>'
        '<div class="fp-row">'
        '<div class="fp-col">'
        f'<div class="fp-model">{icon("layers", 15)} Départ</div>'
        f'<div class="fp-value" style="color:{COLORS["base"]}">{base_fp}</div>'
        f'<div class="fp-bar"><span style="width:{base_fp / max_fp * 100:.0f}%;'
        f'background:{COLORS["base"]}"></span></div>'
        "</div>"
        '<div class="fp-improvement">'
        f'<div class="fp-delta">−{reduction}</div>'
        f'<div class="fp-caption">en moins<br><b>−{reduction_pct:.0f} %</b></div>'
        "</div>"
        '<div class="fp-col">'
        f'<div class="fp-model">{icon("target", 15)} Entraîné</div>'
        f'<div class="fp-value" style="color:{COLORS["fine"]}">{fine_fp}</div>'
        f'<div class="fp-bar"><span style="width:{fine_fp / max_fp * 100:.0f}%;'
        f'background:{COLORS["fine"]}"></span></div>'
        "</div>"
        "</div>"
        "</div>"
        '<div class="stat-card missed-card">'
        f'<div class="stat-card-title">{icon("search", 16)} Détections manquées</div>'
        '<div class="missed-body">'
        f'<div class="fp-value" style="color:{COLORS["gt"]}">{missed}</div>'
        f'<div class="fp-caption">{missed_caption}</div>'
        "</div>"
        "</div>"
        "</div>",
        unsafe_allow_html=True,
    )
    st.caption(
        f"Faux positifs et détections manquées recalculés au seuil de confiance "
        f"{threshold:.2f}."
    )

    if ERROR_GALLERY_PATH.exists():
        st.markdown(section_title("Exemples", "image"), unsafe_allow_html=True)
        st.image(str(ERROR_GALLERY_PATH), width="stretch")
        st.caption("Rouge = faux positif")


def main() -> None:
    st.set_page_config(
        page_title="Pedestrian Detector — Penn-Fudan",
        page_icon=":material/directions_walk:",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.markdown(CSS, unsafe_allow_html=True)

    st.markdown(
        """
        <div class="hero">
          <h1>Détection de piétons — Penn-Fudan</h1>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if not SPLIT_PATH.exists() or not DATA_DIR.exists():
        st.error("Les images de test ne sont pas disponibles.")
        st.stop()
    if not PREDICTIONS_PATH.exists():
        st.error("Les résultats du modèle ne sont pas disponibles.")
        st.stop()

    test_names = load_json(SPLIT_PATH)["test"]
    fine_by_image = by_image(load_json(PREDICTIONS_PATH))
    base_by_image = by_image(load_json(BASELINE_PATH)) if BASELINE_PATH.exists() else {}
    metrics = load_json(METRICS_PATH) if METRICS_PATH.exists() else None

    st.sidebar.markdown(section_title("Image de test", "image"), unsafe_allow_html=True)
    st.sidebar.caption(
        f"{len(test_names)} images du split test — non vues à l’entraînement."
    )

    names = tuple(test_names)
    thumbnails = image_thumbnails(names)
    picker = pd.DataFrame(
        {
            "Aperçu": [thumbnails[n] for n in names],
            "Image": [
                n.removesuffix(".png")
                .replace("FudanPed", "Fudan ")
                .replace("PennPed", "Penn ")
                for n in names
            ],
        }
    )
    with st.sidebar.container(key="image_picker_shell"):
        event = st.dataframe(
            picker,
            hide_index=True,
            height=328,
            row_height=58,
            column_config={
                "Aperçu": st.column_config.ImageColumn("", width=76),
                "Image": st.column_config.TextColumn(""),
            },
            on_select="rerun",
            selection_mode="single-row-required",
            selection_default={"selection": {"rows": [0]}},
            key="image_picker",
        )
    selected_rows = getattr(event.selection, "rows", []) or [0]
    name = names[selected_rows[0]]

    st.sidebar.markdown(section_title("Réglages", "sliders"), unsafe_allow_html=True)
    threshold = st.sidebar.slider(
        ":material/tune: Seuil de confiance",
        0.0, 1.0, 0.5, 0.05,
    )

    st.sidebar.markdown(section_title("Affichage", "image"), unsafe_allow_html=True)
    show_gt = st.sidebar.checkbox(":material/check_circle: Piétons annotés", value=True)
    show_fine = st.sidebar.checkbox(":material/track_changes: Modèle entraîné", value=True)
    show_base = st.sidebar.checkbox(":material/layers: Modèle de départ (COCO)", value=True)
    show_original = st.sidebar.checkbox(":material/compare: Afficher l’image d’origine", value=False)

    tab_explore, tab_compare, tab_errors = st.tabs(
        ["Explorer", "Comparer", "Erreurs"]
    )

    truth = ground_truth_boxes(names)
    live = {
        "baseline": metrics_at_threshold(base_by_image, truth, threshold),
        "fine_tuned": metrics_at_threshold(fine_by_image, truth, threshold),
    }
    sweep = threshold_sweep(fine_by_image, base_by_image, truth)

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
            render_compare(metrics, live, threshold, sweep)
        else:
            st.info("Les résultats ne sont pas encore disponibles.")

    with tab_errors:
        if metrics:
            render_errors(live, threshold)
        else:
            st.info("L’analyse des erreurs n’est pas encore disponible.")


if __name__ == "__main__":
    main()
