"""Lecture des annotations Penn-Fudan et création du split reproductible.

Les boîtes sont dérivées des masques PNG, comme dans le tutoriel officiel
TorchVision de fine-tuning. Les fichiers .txt (format PASCAL) servent de
vérification croisée.
"""

from collections import defaultdict
import json
import random
import re
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "PennFudanPed"
SPLIT_PATH = ROOT / "data" / "splits.json"

_BBOX_PATTERN = re.compile(
    r"\(\s*(\d+)\s*,\s*(\d+)\s*\)\s*-\s*\(\s*(\d+)\s*,\s*(\d+)\s*\)"
)


def image_names(data_dir: Path = DATA_DIR) -> list[str]:
    """Noms des 170 images, triés pour garantir un ordre déterministe."""
    return sorted(p.name for p in (data_dir / "PNGImages").glob("*.png"))


def mask_boxes(name: str, data_dir: Path = DATA_DIR) -> list[list[float]]:
    """Boîtes [xmin, ymin, xmax, ymax] déduites du masque (coordonnées 0-indexées)."""
    mask_path = data_dir / "PedMasks" / name.replace(".png", "_mask.png")
    mask = np.asarray(Image.open(mask_path))
    object_ids = np.unique(mask)
    object_ids = object_ids[object_ids != 0]

    boxes = []
    for object_id in object_ids:
        ys, xs = np.where(mask == object_id)
        boxes.append(
            [float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())]
        )
    return boxes


def txt_boxes(name: str, data_dir: Path = DATA_DIR) -> list[list[float]]:
    """Boîtes lues dans le .txt PASCAL (converties en 0-indexé) — vérification."""
    txt_path = data_dir / "Annotation" / name.replace(".png", ".txt")
    text = txt_path.read_text(encoding="utf-8", errors="replace")
    boxes = []
    for match in _BBOX_PATTERN.finditer(text):
        x1, y1, x2, y2 = (int(v) for v in match.groups())
        boxes.append([float(x1 - 1), float(y1 - 1), float(x2 - 1), float(y2 - 1)])
    return boxes


def make_splits(
    seed: int = 42,
    ratios: tuple[float, float, float] = (0.70, 0.15, 0.15),
    data_dir: Path = DATA_DIR,
) -> dict[str, list[str]]:
    """Split stratifié par nombre de piétons, figé par ``seed``."""
    names = image_names(data_dir)
    counts = {name: len(mask_boxes(name, data_dir)) for name in names}

    buckets: dict[int, list[str]] = defaultdict(list)
    for name, count in counts.items():
        buckets[min(count, 3)].append(name)

    rng = random.Random(seed)
    splits: dict[str, list[str]] = {"train": [], "val": [], "test": []}
    for group in buckets.values():
        group.sort()
        rng.shuffle(group)
        n = len(group)
        n_train = round(ratios[0] * n)
        n_val = round(ratios[1] * n)
        splits["train"].extend(group[:n_train])
        splits["val"].extend(group[n_train : n_train + n_val])
        splits["test"].extend(group[n_train + n_val :])

    for names_in_split in splits.values():
        names_in_split.sort()
    return splits


def save_splits(path: Path = SPLIT_PATH, **kwargs) -> dict[str, list[str]]:
    splits = make_splits(**kwargs)
    path.write_text(json.dumps(splits, indent=2), encoding="utf-8")
    return splits


def load_splits(path: Path = SPLIT_PATH) -> dict[str, list[str]]:
    return json.loads(path.read_text(encoding="utf-8"))
