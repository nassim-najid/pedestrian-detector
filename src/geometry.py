"""Utilitaires géométriques sans dépendance à PyTorch.

Ces fonctions sont partagées par l'entraînement/évaluation (via
``src.pennfudan``) et par l'interface Streamlit, qui n'a pas besoin de PyTorch.
"""


def resize_scale(width: int, height: int, min_size: int = 800, max_size: int = 1333) -> float:
    """Facteur appliqué par ``Resize`` pour passer à l'image redimensionnée.

    Utile pour ramener les boîtes prédites (exprimées dans le
    repère 800/1333) au repère de l'image originale lors de l'affichage.
    """
    scale = min_size / min(height, width)
    if max(height, width) * scale > max_size:
        scale = max_size / max(height, width)
    return scale
