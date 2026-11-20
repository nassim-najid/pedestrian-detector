# Références TorchVision — détection

Fichiers copiés depuis `pytorch/vision` (tag `v0.20.1`, aligné avec `torchvision>=0.20`) :

- `engine.py` — `references/detection/engine.py` (adaptation de `evaluate()` détaillée ci-dessous)
- `utils.py` — `references/detection/utils.py` (`collate_fn`, `MetricLogger`)
- `transforms.py` — `references/detection/transforms.py` (`Compose`, `RandomHorizontalFlip`, `PILToTensor`, `ToDtype`)
- `_utils.py` — `torchvision/models/detection/_utils.py` (le tutoriel ne fournit pas de `_utils.py` dans `references/detection/` ; c'est le module utilitaire officiel de la même version)

⚠️ `torchvision.references` n'est pas installable via `pip` : ces fichiers doivent être présents localement pour exécuter l'entraînement.

## Adaptation de `evaluate()`

La version COCO du tutoriel exige `pycocotools` (difficile à installer sous Windows) et frictionne avec les tenseurs `image_id` / prédictions numpy. `evaluate()` garde la même signature mais calcule un **AP@IoU=0.50** (interpolation 11 points, style PASCAL VOC) directement à partir des tenseurs, et retourne `{"ap50": float}`. `train_one_epoch()` est identique au tutoriel.
