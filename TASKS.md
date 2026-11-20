# Suivi des tâches

Découpage convenu avec l'utilisateur. Chaque tâche est annoncée comme terminée dans le chat, dans ce fichier et par la clôture de l'issue GitHub correspondante.

## A — Données ✅ TERMINÉE

- [x] Téléchargement et extraction de Penn-Fudan (170 images, 423 piétons)
- [x] Lecture des annotations `.txt` PASCAL et des masques PNG (boîtes dérivées des masques, comme le tutoriel TorchVision)
- [x] Vérification croisée masques / `.txt` (écart max 6 px sur 4 coordonnées)
- [x] Split stratifié figé, seed 42 : train 119 / val 26 / test 25 (`data/splits.json`)
- [x] Figure de contrôle des boîtes vérité-terrain (`outputs/gt_examples.png`, non versionnée)

**Critère de fin atteint** : le protocole de données est reproductible et ne bougera plus.

## B — Modèle et entraînement ⏳ À FAIRE

- [ ] Copie des fichiers `references/detection/` du tutoriel TorchVision (`engine.py`, `utils.py`, `transforms.py`, `_utils.py`)
- [ ] Classe `PennFudanDataset` PyTorch (images + boîtes + labels `person`)
- [ ] Transforms (flip horizontal à l'entraînement, `ToTensor`)
- [ ] Chargement de `fasterrcnn_resnet50_fpn` pré-entraîné COCO + remplacement de la tête (`num_classes = 2`)
- [ ] Entraînement avec seeds fixées, gel des BatchNorm, checkpoint sauvegardé
- [ ] Inférence sur val/test et sauvegarde des **prédictions brutes** dans `outputs/predictions_*.json`

**Critère de fin** : un checkpoint entraîné et des prédictions brutes réutilisables par la tâche C.

## C — Évaluation et interface Streamlit ⏳ À FAIRE

- [ ] Fonctions de métriques : IoU, precision, recall, **AP@0.50**
- [ ] Baseline (Faster R-CNN COCO sans fine-tuning) évaluée sur le même test set
- [ ] Comparaison baseline vs modèle fine-tuné + courbe Precision–Recall
- [ ] Analyse qualitative : faux positifs, detections manquées, galerie d'exemples
- [ ] Interface Streamlit minimale : sélection d'une image de test, affichage des boîtes prédites + scores, et des boîtes vérité-terrain

**Critère de fin** : métriques chiffrées, analyse des échecs et démo Streamlit fonctionnelle (répond à la démonstration finale demandée).

## Hors périmètre A/B/C (à prévoir séparément)

Rapport PDF (≤ 15 pages) et soutenance 8–10 min / 8–12 slides : 35 pts de la rubrique. À ajouter si tu le souhaites.
