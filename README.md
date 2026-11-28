# Pedestrian Detection — Penn-Fudan (Projet 02)

Détection de piétons dans des images **Penn-Fudan** par fine-tuning d'un détecteur **Faster R-CNN pré-entraîné** (projet de vision par ordinateur, UIC S9).

## Objectif

Adapter un détecteur entraîné sur COCO à la classe `person` sur un petit jeu de données d'images de piétons, puis évaluer les résultats avec **precision**, **recall** et **AP@IoU=0.50**, en comparant avec un baseline et en analysant les échecs.

## État d'avancement

- [x] Initialisation du dépôt privé
- [x] Préparation des données (annotations, split, visualisation)
- [x] Fine-tuning du modèle
- [x] Évaluation et analyse des erreurs
- [x] Démonstration Streamlit

## Structure

```text
data/               # dataset local (non versionné)
notebooks/          # notebooks d'exploration et de démonstration
src/                # code source (dataset, annotations, métriques)
scripts/            # scripts utilitaires (téléchargement, entraînement, évaluation)
references/detection/  # fichiers du tutoriel TorchVision
checkpoints/        # poids sauvegardés (non versionnés)
outputs/            # prédictions, métriques et figures de la partie C
app.py              # démo Streamlit
```

## Installation

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows
pip install -r requirements.txt
```

Le code est conçu pour tourner d'abord en local (CPU ou GPU), puis sur Google Colab si nécessaire. Les seeds et les chemins relatifs sont utilisés pour garantir la reproductibilité.

PyTorch et TorchVision ne sont nécessaires qu'à partir de la tâche B ; les scripts de la tâche A tournent avec `numpy`, `Pillow` et `matplotlib` uniquement.

## Partie C — Évaluation et démo

```bash
.venv\Scripts\python.exe scripts\evaluate.py       # métriques, baseline, PR, analyse d'erreurs
.venv\Scripts\python.exe -m streamlit run app.py    # interface graphique
```

Résultats sur le split test (25 images, 63 piétons, IoU = 0.50) :

| Modèle | AP@0.50 | Precision | Recall |
|---|---:|---:|---:|
| Faster R-CNN COCO (baseline) | 0.9974 | 0.2603 | 1.0000 |
| Faster R-CNN fine-tuné | **0.9990** | **0.4632** | 1.0000 |

L’interface `app.py` est guidée en quatre onglets : **Explorer** (image annotée + légende + détails des boîtes, avec zoom 1×–4× et déplacement), **Comparer** (cartes de métriques, tableau, graphique et courbe PR), **Erreurs** (faux positifs, galerie) et **Comprendre** (signification des couleurs et des métriques).

Les artéfacts sont dans `outputs/` : `metrics.json`, `pr_curve.png`, `error_analysis.json`, `error_gallery.png` et `baseline_predictions_test.json`.

## Suivi des tâches

Voir [TASKS.md](TASKS.md) pour le découpage A / B / C et l'état d'avancement.

## Crédits

- Sujet et consignes : Amine BOUSSIK — Université Internationale de Casablanca (UIC).
- Dataset : Penn-Fudan Pedestrian Detection Database (University of Pennsylvania).
- Modèle pré-entraîné : poids COCO fournis par TorchVision.
- Tutoriel de référence : *TorchVision Object Detection Fine-Tuning Tutorial*.

Tout code réutilisé sera explicitement crédité dans le rapport final.
