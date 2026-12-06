# Pedestrian Detection — Penn-Fudan

Détection de piétons dans des images **Penn-Fudan** par fine-tuning d'un détecteur **Faster R-CNN pré-entraîné**.

## Objectif

Adapter un détecteur entraîné sur COCO à la classe `person` sur un petit jeu de données d'images de piétons, puis évaluer les résultats avec **precision**, **recall** et **AP@IoU=0.50**, en comparant avec un baseline et en analysant les échecs.

## Contributeurs

- **Nassim Najid** ([nassim-najid](https://github.com/nassim-najid)) : mise en place du dépôt, préparation du jeu de données Penn-Fudan (téléchargement, lecture des annotations/masques, génération du split train/val/test).
- **Anas Bahraoui** ([Anas127](https://github.com/Anas127)) : intégration des références TorchVision, implémentation du dataset PyTorch, adaptation et entraînement du modèle Faster R-CNN, génération des prédictions.
- **anass10i** ([anass10i](https://github.com/anass10i)) : implémentation des métriques d'évaluation (IoU, precision, recall, AP@0.50), comparaison baseline/fine-tuning, analyse des erreurs et réalisation de l'interface de démonstration Streamlit.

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

PyTorch et TorchVision ne sont nécessaires que pour l'entraînement et l'évaluation ; la préparation des données fonctionne avec `numpy`, `Pillow` et `matplotlib` uniquement.

## Évaluation et démonstration

```bash
.venv\Scripts\python.exe scripts\evaluate.py       # métriques, baseline, PR, analyse d'erreurs
.venv\Scripts\python.exe -m streamlit run app.py    # interface graphique
```

Résultats sur le split test (25 images, 63 piétons, IoU = 0.50) :

| Modèle | AP@0.50 | Precision | Recall |
|---|---:|---:|---:|
| Faster R-CNN COCO (baseline) | 0.9974 | 0.2603 | 1.0000 |
| Faster R-CNN fine-tuné | **0.9990** | **0.4632** | 1.0000 |

L’interface `app.py` est guidée en quatre onglets : **Explorer** (image annotée + légende), **Comparer** (cartes de métriques, tableau, graphique et courbe PR), **Erreurs** (faux positifs, galerie) et **Comprendre** (signification des couleurs et des chiffres).

Les artéfacts sont dans `outputs/` : `metrics.json`, `pr_curve.png`, `error_analysis.json`, `error_gallery.png` et `baseline_predictions_test.json`.

## Crédits

- Dataset : Penn-Fudan Pedestrian Detection Database (University of Pennsylvania).
- Modèle pré-entraîné : poids COCO fournis par TorchVision.
- Tutoriel de référence : *TorchVision Object Detection Fine-Tuning Tutorial*.

Tout code réutilisé sera explicitement crédité dans le rapport final.
