"""Dataset PyTorch Penn-Fudan et transforms du tutoriel TorchVision.

Les boîtes viennent des masques PNG (comme dans le tutoriel officiel) et les
images appartiennent aux splits figés dans ``data/splits.json`` (tâche A).
"""

import sys
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as F

ROOT = Path(__file__).resolve().parent.parent
REF_DIR = ROOT / "references" / "detection"
if str(REF_DIR) not in sys.path:
    sys.path.insert(0, str(REF_DIR))

from transforms import Compose, PILToTensor, RandomHorizontalFlip, ToDtype  # noqa: E402

from src.annotations import DATA_DIR, image_names, mask_boxes  # noqa: E402

PERSON_LABEL = 1


def resize_scale(width: int, height: int, min_size: int = 800, max_size: int = 1333) -> float:
    """Facteur appliqué par ``Resize`` pour passer à l'image redimensionnée.

    Utile à la tâche C pour ramener les boîtes prédites (exprimées dans le
    repère 800/1333) au repère de l'image originale lors de l'affichage.
    """
    scale = min_size / min(height, width)
    if max(height, width) * scale > max_size:
        scale = max_size / max(height, width)
    return scale


class Resize:
    """Redimensionne en gardant le plus petit côté à ``min_size`` et le plus grand <= ``max_size``.

    C'est la mise à l'échelle utilisée par défaut par ``GeneralizedRCNNTransform``
    de Faster R-CNN ; elle est appliquée ici explicitement pour que les images
    aient déjà la bonne taille à l'entrée du modèle.
    """

    def __init__(self, min_size: int = 800, max_size: int = 1333) -> None:
        self.min_size = min_size
        self.max_size = max_size

    def __call__(self, image: Image.Image, target: dict | None = None):
        width, height = image.size
        scale = resize_scale(width, height, self.min_size, self.max_size)
        new_size = (round(height * scale), round(width * scale))
        image = F.resize(image, new_size, interpolation=InterpolationMode.BILINEAR)

        if target is not None:
            target["boxes"] = target["boxes"] * scale
            if "area" in target:
                target["area"] = target["area"] * (scale**2)
        return image, target


class PennFudanDataset(Dataset):
    """Images, boîtes et labels ``person`` d'un split de Penn-Fudan."""

    def __init__(
        self,
        root: Path = DATA_DIR,
        names: list[str] | None = None,
        transforms=None,
    ) -> None:
        self.root = Path(root)
        self.names = list(names) if names is not None else image_names(self.root)
        self.transforms = transforms

    def __len__(self) -> int:
        return len(self.names)

    def image_name(self, idx: int) -> str:
        """Nom de fichier associé à un index du dataset."""
        return self.names[idx]

    def __getitem__(self, idx: int):
        name = self.names[idx]
        image = Image.open(self.root / "PNGImages" / name).convert("RGB")
        boxes = torch.as_tensor(mask_boxes(name, self.root), dtype=torch.float32).reshape(-1, 4)
        num_objs = len(boxes)

        target = {
            "boxes": boxes,
            "labels": torch.full((num_objs,), PERSON_LABEL, dtype=torch.int64),
            "image_id": idx,
            "area": (boxes[:, 3] - boxes[:, 1]) * (boxes[:, 2] - boxes[:, 0]),
            "iscrowd": torch.zeros((num_objs,), dtype=torch.int64),
        }

        if self.transforms is not None:
            image, target = self.transforms(image, target)
        return image, target


def get_transform(train: bool):
    """Resize 800/1333, flip horizontal 0.5 à l'entraînement seulement, puis tenseur float."""
    transforms = []
    if train:
        transforms.append(RandomHorizontalFlip(0.5))
    transforms.extend(
        [
            Resize(min_size=800, max_size=1333),
            PILToTensor(),
            ToDtype(torch.float32, scale=True),
        ]
    )
    return Compose(transforms)
