"""Inspecte Penn-Fudan, vérifie les annotations et fige le split train/val/test."""

import sys
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.annotations import (  # noqa: E402
    DATA_DIR,
    SPLIT_PATH,
    image_names,
    load_splits,
    mask_boxes,
    save_splits,
    txt_boxes,
)

OUTPUT = ROOT / "outputs" / "gt_examples.png"


def main() -> None:
    names = image_names()
    counts = [len(mask_boxes(name)) for name in names]
    sizes = []
    for name in names:
        with Image.open(DATA_DIR / "PNGImages" / name) as image:
            sizes.append(image.size)

    print("Images :", len(names))
    print("Piétons :", sum(counts))
    print("Distribution piétons/image :", dict(sorted(Counter(counts).items())))
    widths, heights = zip(*sizes)
    print("Taille min/max :", min(widths), max(widths), "x", min(heights), max(heights))

    # Vérification croisée masques vs annotations .txt
    differences = []
    for name in names:
        from_mask = mask_boxes(name)
        from_txt = txt_boxes(name)
        if len(from_mask) != len(from_txt):
            print("  !Nombre différent :", name, len(from_mask), len(from_txt))
            continue
        for box_a, box_b in zip(from_mask, from_txt):
            differences.extend(abs(a - b) for a, b in zip(box_a, box_b))
    if differences:
        print("Écart max masque/txt (pixels) :", max(differences))
        print("Écarts > 1 px :", sum(d > 1 for d in differences))

    splits = load_splits() if SPLIT_PATH.exists() else save_splits()
    for split, split_names in splits.items():
        print(f"Split {split:5s} : {len(split_names):3d} images")

    # Quelques exemples avec les boîtes des piétons annotés.
    # Figure calibrée pour être insérée à environ 11 cm de large dans le
    # rapport : les libellés gardent leur taille lisible à l'impression.
    fig, axes = plt.subplots(3, 2, figsize=(4.4, 5.15), dpi=300)
    for row, split in enumerate(("train", "val", "test")):
        for col, name in enumerate(splits[split][:2]):
            ax = axes[row, col]
            image = Image.open(DATA_DIR / "PNGImages" / name)
            ax.imshow(image)
            for x1, y1, x2, y2 in mask_boxes(name):
                ax.add_patch(
                    Rectangle(
                        (x1, y1),
                        x2 - x1,
                        y2 - y1,
                        linewidth=1.0,
                        edgecolor="lime",
                        facecolor="none",
                    )
                )
            ax.set_title(f"{split}: {name}", fontsize=7)
            ax.axis("off")
    fig.tight_layout(pad=0.3)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT, dpi=300)
    print("Figure sauvegardée :", OUTPUT)


if __name__ == "__main__":
    main()
