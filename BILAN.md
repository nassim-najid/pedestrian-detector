# Bilan du projet — Détection de piétons (Penn-Fudan)

**Date** : 28 novembre 2026
**Dépôt** : `nassim-najid/pedestrian-detector` — branche `main`, propre et synchronisée
**Objectif** : apprendre à un détecteur d'images à reconnaître les piétons sur le jeu de données Penn-Fudan, mesurer ses performances face au modèle de départ et fournir une démonstration interactive.

---

## 1. Contributeurs et rôles

- **Nassim Najid** ([nassim-najid](https://github.com/nassim-najid)) : mise en place du dépôt, préparation du jeu de données Penn-Fudan (téléchargement, extraction, lecture des annotations/masques), vérification des boîtes et génération du split figé `train/val/test`.
- **Anas Bahraoui** ([Anas127](https://github.com/Anas127)) : intégration des références TorchVision, implémentation du dataset PyTorch, adaptation du modèle Faster R-CNN pré-entraîné COCO à la classe piéton, entraînement et génération des prédictions.
- **anass10i** ([anass10i](https://github.com/anass10i)) : implémentation des métriques d'évaluation (IoU, precision, recall, AP@0.50), évaluation du baseline, comparaison baseline/fine-tuning, analyse des erreurs et réalisation de l'interface de démonstration Streamlit.

---

## 2. Réalisations

### Données
- Téléchargement et extraction de **Penn-Fudan Ped** : 170 images, 423 piétons.
- Les boîtes entourant chaque piéton sont déduites automatiquement des masques fournis avec les images, avec une vérification croisée des fichiers de référence (écart maximum 6 pixels).
- Découpage figé du jeu de données : **119 images pour l'entraînement / 26 pour la validation / 25 pour le test**, enregistré dans `data/splits.json`.
- Figure de contrôle des piétons annotés générée (non versionnée).

### Modèle et entraînement
- Reprise d'un détecteur de piétons déjà entraîné, adapté ensuite à notre jeu de données.
- Préparation des images en Python : redimensionnement et retournements pour l'entraînement.
- Le modèle de départ (Faster R-CNN pré-entraîné sur COCO) a été spécialisé sur la classe « piéton », avec une partie des couches gelées pour stabiliser l'apprentissage.
- Entraînement reproductible, meilleur modèle conservé : **meilleur score de validation = 1.0000 (dès la première passe)**.
- Résultats bruts enregistrés : `outputs/predictions_val.json`, `outputs/predictions_test.json`.

### Évaluation et interface
- Outils de mesure réécrits localement : score global, précision et rappel.
- Le modèle de départ (COCO) a été évalué sur exactement les mêmes images de test : `outputs/baseline_predictions_test.json`.
- Comparaison chiffrée et courbe précision–rappel : `outputs/metrics.json`, `outputs/pr_curve.png`.
- Analyse des erreurs : `outputs/error_analysis.json`, `outputs/error_gallery.png`.
- Étude du seuil de confiance (extension optionnelle du sujet) : balayage 0.00–0.95 pour les deux modèles, seuil retenu sur la validation, résultats dans `outputs/threshold_sweep.json` et `threshold_sweep.png`.
- Démo Streamlit `app.py` : 3 onglets guidés, légende claire, métriques, icônes vectorielles, thème clair.

---

## 3. Résultats chiffrés (images de test)

**25 images, 63 piétons annotés.**

| Modèle | Score global | Précision | Rappel | Piétons trouvés | Faux positifs | Piétons manqués |
|---|---:|---:|---:|---:|---:|---:|
| Modèle de départ (COCO) | 0.9974 | 0.2603 | 1.0000 | 63 | 179 | 0 |
| Modèle entraîné | **0.9990** | **0.4632** | 1.0000 | 63 | **73** | 0 |

- Progrès du score global : **+0.0016**.
- Faux positifs : **179 → 73**, soit **106 de moins (−59 %)**.
- Aucun piéton manqué dans les deux cas.
- Les chiffres du tableau sont calculés au seuil 0.0 (toutes les prédictions) ; le score global (AP@0.50) résume la qualité du modèle sur l'ensemble des seuils.

**Extension — effet du seuil de confiance.** Le balayage `scripts/threshold_sweep.py` mesure précision, rappel et faux positifs du modèle entraîné sur le test, pour des seuils de 0.00 à 0.95 :

| Seuil | Précision | Rappel | Faux positifs |
|---|---:|---:|---:|
| 0.00 | 0.4632 | 1.0000 | 73 |
| 0.50 | 0.8289 | 1.0000 | 13 |
| 0.70 | 0.8630 | 1.0000 | 10 |
| 0.90 | 0.9130 | 1.0000 | 6 |

Le seuil est choisi sur la **validation** (meilleur F1 = 0.9538), jamais sur le test : **0.90**. Sur le test, ce seuil donne précision **0.9130**, rappel **1.0000** et **6 faux positifs** au lieu de 73 à 0.0, sans piéton manqué. Le rappel reste à 1.0000 jusqu'à 0.90 : sur ce jeu, monter le seuil supprime des faux positifs sans perdre de piéton. C'est un réglage opérationnel, pas une amélioration du modèle — l'AP@0.50 reste le score de classement global, indépendant du seuil.

**Lecture** : le modèle de départ est déjà très performant sur ce petit jeu de données (il trouve tous les piétons). L'entraînement n'améliore presque pas le score global, mais il améliore nettement la **qualité des boîtes** : beaucoup moins de détections erronées, précision presque doublée.

---

## 4. Points forts

- Protocole reproductible : découpage figé, aucune donnée modifiée entre les étapes.
- Projet structuré et modulaire (`src/`, `scripts/`, `references/`), chaque étape correspond à des fichiers identifiables.
- Évaluation indépendante : les mesures ont été réécrites localement, sans dépendre d'un outil externe.
- Analyse des erreurs concrète, au-delà des chiffres globaux.
- Interface soignée, lisible et intuitive : navigation par onglets, explications intégrées, icônes professionnelles.
- Historique Git propre : 3 issues fermées, dépôt synchronisé.

---

## 5. Limites et points d'attention

- **Jeu de données très petit** (170 images) : le risque de sur-apprentissage est réel ; le meilleur modèle est celui de la première passe, ce qui confirme que les passes suivantes n'ont pas amélioré la validation.
- **Modèle de départ déjà excellent** : un score global de 0.9974 rend le gain marginal ; l'intérêt de l'entraînement se voit surtout sur la réduction des faux positifs.
- **Précision globale modérée** (0.4632) car toutes les boîtes de faible confiance sont comptées ; en pratique, un seuil de 0.50–0.70 donne un résultat visuel beaucoup plus propre.
- **Seuil calibré sur peu de données** : le seuil retenu (0.90) vient de 26 images de validation ; un jeu plus large rendrait ce réglage plus stable.
- Environnement local installé via **uv + PyTorch CPU** ; sur une autre machine, les dépendances doivent être installées à partir du fichier `requirements.txt`.

---

## 6. Pistes d'amélioration

1. **Consolider le seuil de décision** : 0.90 est retenu sur la validation, mais un jeu de validation plus grand rendrait ce choix plus robuste.
2. **Augmenter les données** (plus d'images, transformations variées) ou figer davantage de couches pour stabiliser l'apprentissage.
3. **Arrêter l'entraînement plus tôt** ou réduire le nombre de passes, puisque le meilleur modèle est obtenu dès la première.
4. **Diversifier les exemples d'erreurs** : la galerie actuelle montre surtout des doublons et des boîtes recouvrant partiellement un piéton.

---

## 7. Reproduction rapide

Le projet se déroule en quatre étapes simples : téléchargement des données, entraînement du modèle, évaluation comparative, puis ouverture de la démonstration interactive. Les scripts correspondants se trouvent dans le dossier `scripts/`, et la démonstration s'ouvre avec Streamlit.

Tous les résultats sont enregistrés dans le dossier `outputs/` : prédictions, métriques, courbe précision–rappel et galerie d'erreurs.

---

## 8. Conclusion

Le projet est **fonctionnel de bout en bout** : données reproductibles, modèle entraîné, évaluation comparative chiffrée, analyse des erreurs et démonstration interactive. L'entraînement améliore principalement la **qualité des détections** (moins de faux positifs) plutôt que le score global, déjà saturé par un modèle de départ très solide sur Penn-Fudan.
