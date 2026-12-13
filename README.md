# Pedestrian Detection — Penn-Fudan

Détection de piétons dans des images **Penn-Fudan** par fine-tuning d'un détecteur **Faster R-CNN pré-entraîné**.

## Objectif

Adapter un détecteur entraîné sur COCO à la classe `person` sur un petit jeu de données d'images de piétons, puis évaluer les résultats avec **precision**, **recall** et **AP@IoU=0.50**, en comparant avec un baseline et en analysant les échecs.

## Contributeurs

- **Nassim Najid** ([nassim-najid](https://github.com/nassim-najid)) : mise en place du dépôt, préparation du jeu de données Penn-Fudan (téléchargement, lecture des annotations/masques, génération du split train/val/test).
- **Anas Bahraoui** ([Anas127](https://github.com/Anas127)) : intégration des références TorchVision, implémentation du dataset PyTorch, adaptation et entraînement du modèle Faster R-CNN, génération des prédictions.
- **Anass Achraoui** ([anass10i](https://github.com/anass10i)) : implémentation des métriques d'évaluation (IoU, precision, recall, AP@0.50), comparaison baseline/fine-tuning, analyse des erreurs et réalisation de l'interface de démonstration Streamlit.

## Dépendances

Python **3.10+** (développé avec Python 3.13.5). La liste complète et les versions minimales sont dans [`requirements.txt`](requirements.txt) :

| Paquet | Usage |
|---|---|
| `torch`, `torchvision` | Faster R-CNN, entraînement et inférence |
| `numpy` | calculs numériques, IoU |
| `pandas` | tableaux de l'interface Streamlit |
| `Pillow` | lecture des images et des masques |
| `matplotlib` | figures et courbes |
| `streamlit` | interface de démonstration |

`jupyter` n'est utile que pour ouvrir d'éventuels notebooks.

## Installation

```bash
python -m venv .venv

# Windows
.venv\Scripts\activate
# macOS / Linux
# source .venv/bin/activate

pip install -r requirements.txt
```

Le code est conçu pour tourner d'abord en local (CPU ou GPU), puis sur Google Colab si nécessaire. Les seeds et les chemins relatifs sont utilisés pour garantir la reproductibilité.

PyTorch et TorchVision ne sont nécessaires que pour l'entraînement et l'évaluation ; la préparation des données fonctionne avec `numpy`, `Pillow` et `matplotlib` uniquement.

## Données

Le dataset Penn-Fudan n'est pas inclus (environ 53 Mo). Il se télécharge et s'extrait automatiquement :

```bash
python scripts/download_data.py
```

Le script place les images et les masques dans `data/PennFudanPed/`.

Le découpage train/val/test est ensuite régénéré de façon déterministe (`seed=42`) :

```bash
python scripts/inspect_data.py
```

Cette commande crée `data/splits.json` s'il n'existe pas déjà et une figure de contrôle dans `outputs/gt_examples.png`.

## Entraînement

Les poids entraînés ne sont pas inclus. L'entraînement est donc nécessaire pour générer les prédictions utilisées par l'évaluation et la démo :

```bash
python scripts/train.py            # GPU si disponible, sinon CPU
python scripts/train.py --resume   # reprend depuis checkpoints/last.pth
```

Le meilleur modèle est sauvegardé dans `checkpoints/fasterrcnn_pedestrian.pth`, puis les prédictions de validation et de test dans `outputs/predictions_val.json` et `outputs/predictions_test.json`.

## Évaluation et démonstration

Après l'entraînement :

```bash
python scripts/evaluate.py                    # métriques, baseline, PR, analyse d'erreurs
python scripts/make_report_figures.py         # figures 4 à 7 du rapport → outputs/fig*.png
python -m streamlit run app.py                # interface graphique
```

L'interface ne recharge pas le modèle : elle lit les prédictions et les métriques générées dans `outputs/` par les scripts ci-dessus. Elle fonctionne donc sans GPU, mais nécessite que le pipeline ait été exécuté.

Résultats sur le split test (25 images, 63 piétons, IoU = 0.50) :

| Modèle | AP@0.50 | Precision | Recall |
|---|---:|---:|---:|
| Faster R-CNN COCO (baseline) | 0.9974 | 0.2603 | 1.0000 |
| Faster R-CNN fine-tuné | **0.9990** | **0.4632** | 1.0000 |

Les scores de précision/rappel du tableau sont mesurés au seuil 0.0 (toutes les détections) ; l'AP@0.50 est un score global, indépendant du seuil.

### Extension : effet du seuil de confiance

```bash
python scripts/threshold_sweep.py   # → outputs/threshold_sweep.json + threshold_sweep.png
```

Le script balaie les seuils de 0.00 à 0.95 (pas de 0.05) sur le test pour les deux modèles, et retient un seuil sur la **validation** (meilleur F1), sans regarder le test :

| Seuil | Précision | Rappel | Faux positifs |
|---|---:|---:|---:|
| 0.00 | 0.4632 | 1.0000 | 73 |
| 0.25 | 0.7500 | 1.0000 | 21 |
| 0.50 | 0.8289 | 1.0000 | 13 |
| 0.75 | 0.8750 | 1.0000 | 9 |
| 0.90 | 0.9130 | 1.0000 | 6 |

Seuil retenu sur la validation : **0.90** (F1 = 0.9538). Sur le test il donne précision **0.9130**, rappel **1.0000** et **6 faux positifs** au lieu de 73 à 0.0, sans piéton manqué. L'onglet **Comparer** recalcule précision, rappel, faux positifs et piétons manqués au seuil choisi dans la barre latérale, et trace ces courbes ; la galerie de l'onglet **Erreurs** reste générée au seuil 0.0 et le précise.

L’interface `app.py` est guidée en trois onglets : **Explorer** (image d’origine et détections + légende), **Comparer** (cartes de métriques, tableau, graphique et courbe PR) et **Erreurs** (faux positifs, galerie).

Les artéfacts sont dans `outputs/` : `metrics.json`, `pr_curve.png`, `error_analysis.json`, `error_gallery.png`, `baseline_predictions_test.json`, `threshold_sweep.json`, `threshold_sweep.png` et les figures du rapport `fig4_metrics.png`, `fig5_fp_per_image.png`, `fig6_qualitative.png`, `fig7_gallery.png`.

## Crédits

- Dataset : Penn-Fudan Pedestrian Detection Database (University of Pennsylvania).
- Modèle pré-entraîné : poids COCO fournis par TorchVision.
- Tutoriel de référence : *TorchVision Object Detection Fine-Tuning Tutorial*.
