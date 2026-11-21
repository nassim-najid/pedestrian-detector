# Pedestrian Detection — Penn-Fudan (Projet 02)

Détection de piétons dans des images **Penn-Fudan** par fine-tuning d'un détecteur **Faster R-CNN pré-entraîné** (projet de vision par ordinateur, UIC S9).

## Objectif

Adapter un détecteur entraîné sur COCO à la classe `person` sur un petit jeu de données d'images de piétons, puis évaluer les résultats avec **precision**, **recall** et **AP@IoU=0.50**, en comparant avec un baseline et en analysant les échecs.

## État d'avancement

- [x] Initialisation du dépôt privé
- [x] Préparation des données (annotations, split, visualisation)
- [x] Fine-tuning du modèle
- [ ] Évaluation et analyse des erreurs

## Structure

```text
data/               #_dataset local (non versionné)
notebooks/          # notebooks d'exploration et de démonstration
src/                # code source (dataset, modèle, métriques)
scripts/            # scripts utilitaires (téléchargement, etc.)
references/detection/  # fichiers du tutoriel TorchVision à copier ici
checkpoints/        # poids sauvegardés (non versionnés)
outputs/            # figures et résultats (non versionnés)
```

## Installation

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows
pip install -r requirements.txt
```

Le code est conçu pour tourner d'abord en local (CPU ou GPU), puis sur Google Colab si nécessaire. Les seeds et les chemins relatifs sont utilisés pour garantir la reproductibilité.

PyTorch et TorchVision ne sont nécessaires qu'à partir de la tâche B ; les scripts de la tâche A tournent avec `numpy`, `Pillow` et `matplotlib` uniquement.

## Suivi des tâches

Voir [TASKS.md](TASKS.md) pour le découpage A / B / C et l'état d'avancement.

## Crédits

- Sujet et consignes : Amine BOUSSIK — Université Internationale de Casablanca (UIC).
- Dataset : Penn-Fudan Pedestrian Detection Database (University of Pennsylvania).
- Modèle pré-entraîné : poids COCO fournis par TorchVision.
- Tutoriel de référence : *TorchVision Object Detection Fine-Tuning Tutorial*.

Tout code réutilisé sera explicitement crédité dans le rapport final.
