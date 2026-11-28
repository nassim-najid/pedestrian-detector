# Suivi des tâches

Découpage convenu avec l'utilisateur. Chaque tâche est annoncée comme terminée dans le chat, dans ce fichier et par la clôture de l'issue GitHub correspondante.

## A — Données ✅ TERMINÉE

- [x] Téléchargement et extraction de Penn-Fudan (170 images, 423 piétons)
- [x] Lecture des annotations `.txt` PASCAL et des masques PNG (boîtes dérivées des masques, comme le tutoriel TorchVision)
- [x] Vérification croisée masques / `.txt` (écart max 6 px sur 4 coordonnées)
- [x] Split stratifié figé, seed 42 : train 119 / val 26 / test 25 (`data/splits.json`)
- [x] Figure de contrôle des boîtes vérité-terrain (`outputs/gt_examples.png`, non versionnée)

**Critère de fin atteint** : le protocole de données est reproductible et ne bougera plus.

## B — Modèle et entraînement — ✅ TERMINÉE

- [x] Copie des fichiers `references/detection/` du tutoriel TorchVision (`engine.py`, `utils.py`, `transforms.py`, `_utils.py`)
- [x] Classe `PennFudanDataset` PyTorch (images + boîtes + labels `person`)
- [x] Transforms (resize 800/1333, flip horizontal à l'entraînement, tenseur float)
- [x] Chargement de `fasterrcnn_resnet50_fpn` pré-entraîné COCO + remplacement de la tête (`num_classes = 2`)
- [x] Entraînement avec seeds fixées, gel des BatchNorm, checkpoint sauvegardé (`checkpoints/fasterrcnn_pedestrian.pth`, meilleur sur val)
- [x] Inférence sur val/test et sauvegarde des **prédictions brutes** dans `outputs/predictions_val.json` et `outputs/predictions_test.json`

**Critère de fin atteint** : checkpoint entraîné (meilleur val AP@0.50=1.0000, epoch 0) et prédictions brutes val/test générées.

## C — Évaluation et interface Streamlit ✅ TERMINÉE

- [x] Fonctions de métriques : IoU, precision, recall, **AP@0.50** (`src/metrics.py`, interpolation 11 points VOC, identique à `engine.py`)
- [x] Baseline (Faster R-CNN COCO sans fine-tuning) évaluée sur le même test set (`outputs/baseline_predictions_test.json`)
- [x] Comparaison baseline vs modèle fine-tuné + courbe Precision–Recall (`outputs/metrics.json`, `outputs/pr_curve.png`)
- [x] Analyse qualitative : faux positifs, detections manquées, galerie d'exemples (`outputs/error_analysis.json`, `outputs/error_gallery.png`)
- [x] Interface Streamlit minimale : sélection d'une image de test, affichage des boîtes prédites + scores, et des boîtes vérité-terrain (`app.py`)

**Critère de fin atteint** : sur les 25 images de test (63 piétons), le modèle fine-tuné obtient **AP@0.50 = 0.9990**, precision 0.4632, recall 1.0000, contre **0.9974 / 0.2603 / 1.0000** pour le baseline COCO brut (gain AP +0.0016). La démo Streamlit démarre et répond sur `/_stcore/health`.

## Hors périmètre A/B/C (à prévoir séparément)

Rapport PDF (≤ 15 pages) et soutenance 8–10 min / 8–12 slides : 35 pts de la rubrique. À ajouter si tu le souhaites.
