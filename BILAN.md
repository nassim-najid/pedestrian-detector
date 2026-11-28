# Bilan du projet — Pedestrian Detection (Penn-Fudan)

**Date** : 28 novembre 2026  
**Dépôt** : `nassim-najid/pedestrian-detector` — branche `main`, propre et synchronisée  
**Objectif** : fine-tuner un détecteur Faster R-CNN pré-entraîné sur COCO pour la classe `person` sur Penn-Fudan, évaluer la performance face à un baseline et fournir une démonstration interactive.

---

## 1. État d’avancement

| Partie | Statut | Issues GitHub |
|---|---|---|
| **A — Données** | ✅ Terminée | #1 fermée |
| **B — Modèle et entraînement** | ✅ Terminée | #2 fermée |
| **C — Évaluation et interface Streamlit** | ✅ Terminée | #3 fermée |

Les trois tâches du découpage convenu sont livrées. Le rapport PDF et la soutenance restent hors périmètre A/B/C.

---

## 2. Réalisations

### Partie A — Données
- Téléchargement et extraction de **Penn-Fudan Ped** : 170 images, 423 piétons.
- Lecture des masques PNG pour dériver les boîtes (format PASCAL VOD / `[x1, y1, x2, y2]`), avec vérification croisée des fichiers `.txt` (écart max 6 px).
- Split stratifié figé, seed 42 : **train 119 / val 26 / test 25**, enregistré dans `data/splits.json`.
- Figure de contrôle des vérités-terrain générée (non versionnée).

### Partie B — Modèle et entraînement
- Copie locale des fichiers `references/detection/` du tutoriel TorchVision (`engine.py`, `utils.py`, `transforms.py`, `_utils.py`).
- `PennFudanDataset` PyTorch : images, boîtes, labels `person`, transforms resize 800/1333 + flip à l’entraînement.
- `fasterrcnn_resnet50_fpn` pré-entraîné COCO, tête remplacée (`num_classes = 2`), BatchNorm gelées.
- Entraînement à seeds fixées, meilleur checkpoint sauvegardé : **meilleur AP@0.50 val = 1.0000 (epoch 0)**.
- Prédictions brutes val/test générées : `outputs/predictions_val.json`, `outputs/predictions_test.json`.

### Partie C — Évaluation et interface
- `src/metrics.py` : IoU, precision, recall, **AP@0.50** (interpolation 11 points, identique à `engine.py`).
- Baseline COCO brut évalué sur le même test set : `outputs/baseline_predictions_test.json`.
- Comparaison chiffrée et courbe Precision–Recall : `outputs/metrics.json`, `outputs/pr_curve.png`.
- Analyse qualitative : `outputs/error_analysis.json`, `outputs/error_gallery.png`.
- Démo Streamlit `app.py` : 4 onglets guidés, légende claire, métriques, zoom 1×–4× avec déplacement, icônes vectorielles, thème clair.

---

## 3. Résultats chiffrés (split test)

**25 images, 63 piétons annotés, IoU = 0,50.**

| Modèle | AP@0.50 | Precision | Recall | TP | FP | FN |
|---|---:|---:|---:|---:|---:|---:|
| Faster R-CNN COCO (baseline) | 0,9974 | 0,2603 | 1,0000 | 63 | 179 | 0 |
| Faster R-CNN fine-tuné | **0,9990** | **0,4632** | 1,0000 | 63 | **73** | 0 |

- Gain AP@0.50 : **+0,0016**.
- Faux positifs : **179 → 73**, soit **106 de moins (−59 %)**.
- Aucun piéton manqué dans les deux cas.
- Les métriques sont calculées sur toutes les prédictions ; l’AP@0,50 résume la courbe Precision–Recall sur tous les seuils. Le curseur de l’interface sert à explorer un point de fonctionnement.

**Lecture** : le baseline COCO est déjà très performant sur ce petit jeu de données (recall parfait). Le fine-tuning n’apporte quasiment rien en AP, mais améliore nettement la **qualité des boîtes** : moins de détections erronées, precision presque doublée.

---

## 4. Points forts

- Protocole reproductible : seed 42, split figé, aucun données modifiées entre les tâches.
- Code structuré et modulaire (`src/`, `scripts/`, `references/`), chaque tâche correspond à des artefacts identifiables.
- Évaluation indépendante du tutoriel : métriques réimplémentées localement, sans dépendance à `pycocotools`.
- Analyse des erreurs concrète, pas seulement des chiffres globaux.
- Interface soignée, lisible et intuitive : navigation par onglets, explications intégrées, zoom/pan, icônes professionnelles.
- Historique Git propre : 3 issues fermées, commit final `54b23eb`, dépôt synchronisé.

---

## 5. Limites et points d’attention

- **Jeu de données très petit** (170 images) : le risque de sur-apprentissage est réel ; le meilleur checkpoint est celui de l’epoch 0, ce qui confirme que les epochs suivantes n’ont pas amélioré la validation.
- **Baseline déjà excellent** : AP@0,50 de 0,9974 rend le gain d’AP marginal ; la démonstration de l’intérêt du fine-tuning passe surtout par la réduction des faux positifs.
- **Precision globale modérée** (0,4632) car toutes les boîtes de faible score sont comptées ; en pratique, un seuil de 0,50–0,70 donne un résultat visuel beaucoup plus propre.
- **Pas de mesure mAP COCO multi-seuils** : uniquement AP@IoU=0,50, conformément au sujet.
- **Rapport PDF et soutenance non réalisés** : 35 pts de la rubrique restent à couvrir si demandé.
- Environnement local installé via **uv + PyTorch CPU** ; sur une machine sans cet environnement, une installation est nécessaire (`pip install -r requirements.txt`).

---

## 6. Recommandations / prochaines étapes

1. **Rédiger le rapport PDF (≤ 15 pages)** et les slides de soutenance (8–10 min) en s’appuyant sur `BILAN.md`, `metrics.json` et `pr_curve.png`.
2. **Tuner le seuil de décision** (0,5–0,7) et documenter le compromis precision/recall pour la démo orale.
3. **Augmenter les données** (augmentations, plus d’images, transfert depuis d’autres datasets piétons) ou geler une plus grande partie du backbone pour stabiliser l’entraînement.
4. **Ajouter une époque « early stopping » explicite** ou réduire le nombre d’epochs, puisque le meilleur modèle est à l’epoch 0.
5. **Diversifier les exemples d’erreurs** : la galerie actuelle montre surtout des doublons et des boîtes recouvrant partiellement un piéton.

---

## 7. Reproduction rapide

```bash
# Données
python scripts/download_data.py

# Entraînement + prédictions brutes (tâche B)
python scripts/train.py

# Évaluation, baseline, figures (tâche C)
python scripts/evaluate.py

# Démo
python -m streamlit run app.py
```

Résultats générés dans `outputs/` : `predictions_val.json`, `predictions_test.json`, `baseline_predictions_test.json`, `metrics.json`, `pr_curve.png`, `error_analysis.json`, `error_gallery.png`.

---

## 8. Conclusion

Le projet est **fonctionnel de bout en bout** : données reproductibles, modèle entraîné, évaluation comparative chiffrée, analyse des erreurs et démonstration interactive. Le fine-tuning améliore principalement la **précision des détections** (moins de faux positifs) plutôt que l’AP global, déjà saturé par un baseline COCO très solide sur Penn-Fudan. Il reste à produire le rapport et la soutenance pour valoriser ces résultats.
