"""Fine-tuning Faster R-CNN (COCO -> piéton) sur Penn-Fudan, puis inférence val/test.

Exécution : ``python scripts/train.py`` depuis la racine du dépôt.
Le split ``data/splits.json`` est lu tel quel et n'est jamais modifié.
"""

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision.models.detection import fasterrcnn_resnet50_fpn
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "references" / "detection"))

from engine import evaluate, train_one_epoch  # noqa: E402
from src.annotations import load_splits  # noqa: E402
from src.pennfudan import DATA_DIR, PennFudanDataset, get_transform  # noqa: E402
import utils  # noqa: E402

SEED = 42
NUM_CLASSES = 2  # fond + piéton
BATCH_SIZE = 2
NUM_EPOCHS = 10
CHECKPOINT = ROOT / "checkpoints" / "fasterrcnn_pedestrian.pth"
LAST_CHECKPOINT = ROOT / "checkpoints" / "last.pth"
OUTPUT_DIR = ROOT / "outputs"


def seed_everything(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def freeze_batchnorm(model: nn.Module) -> None:
    """Gèle les BatchNorm : le batch de 2 rend leurs statistiques instables."""
    for module in model.modules():
        if isinstance(module, nn.BatchNorm2d):
            module.eval()
            for param in module.parameters():
                param.requires_grad_(False)

    # train_one_epoch() appelle model.train(), ce qui réactiverait les BatchNorm.
    original_train = model.train

    def train_with_frozen_bn(mode: bool = True):
        original_train(mode)
        for module in model.modules():
            if isinstance(module, nn.BatchNorm2d):
                module.eval()
        return model

    model.train = train_with_frozen_bn


def build_model() -> nn.Module:
    model = fasterrcnn_resnet50_fpn(weights="DEFAULT")
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, NUM_CLASSES)
    freeze_batchnorm(model)
    return model


def build_loaders(splits: dict[str, list[str]]):
    datasets = {
        split: PennFudanDataset(
            DATA_DIR,
            names=names,
            transforms=get_transform(train=split == "train"),
        )
        for split, names in splits.items()
    }
    loaders = {
        "train": DataLoader(
            datasets["train"],
            batch_size=BATCH_SIZE,
            shuffle=True,
            collate_fn=utils.collate_fn,
            num_workers=0,
        ),
        "val": DataLoader(
            datasets["val"],
            batch_size=1,
            shuffle=False,
            collate_fn=utils.collate_fn,
            num_workers=0,
        ),
        "test": DataLoader(
            datasets["test"],
            batch_size=1,
            shuffle=False,
            collate_fn=utils.collate_fn,
            num_workers=0,
        ),
    }
    return datasets, loaders


def predict(model: nn.Module, loader: DataLoader, dataset: PennFudanDataset, device: torch.device):
    """Prédictions brutes (boxes / scores / labels) dans l'ordre du split."""
    model.eval()
    records = []
    index = 0
    with torch.no_grad():
        for images, _targets in loader:
            outputs = model([img.to(device) for img in images])
            for output in outputs:
                records.append(
                    {
                        "image": dataset.image_name(index),
                        "boxes": output["boxes"].detach().cpu().tolist(),
                        "scores": output["scores"].detach().cpu().tolist(),
                        "labels": output["labels"].detach().cpu().tolist(),
                    }
                )
                index += 1
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--resume",
        action="store_true",
        help="reprendre depuis checkpoints/last.pth si le fichier existe",
    )
    args = parser.parse_args()

    seed_everything()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} | seed: {SEED}")

    splits = load_splits()
    datasets, loaders = build_loaders(splits)
    print(
        "Splits : "
        + ", ".join(f"{split}={len(datasets[split])}" for split in ("train", "val", "test"))
    )

    model = build_model().to(device)
    params = [param for param in model.parameters() if param.requires_grad]
    optimizer = torch.optim.SGD(params, lr=0.005, momentum=0.9, weight_decay=5e-4)
    lr_scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=3, gamma=0.1)

    start_epoch = 0
    best_ap50 = -1.0
    CHECKPOINT.parent.mkdir(parents=True, exist_ok=True)
    if args.resume and LAST_CHECKPOINT.exists():
        last = torch.load(LAST_CHECKPOINT, map_location=device, weights_only=False)
        model.load_state_dict(last["model_state_dict"])
        optimizer.load_state_dict(last["optimizer_state_dict"])
        lr_scheduler.load_state_dict(last["lr_scheduler_state_dict"])
        start_epoch = last["epoch"] + 1
        best_ap50 = last["best_ap50"]
        print(f"Reprise à l'epoch {start_epoch} (meilleur AP50={best_ap50:.4f})")

    for epoch in range(start_epoch, NUM_EPOCHS):
        train_one_epoch(model, optimizer, loaders["train"], device, epoch, print_freq=10)
        lr_scheduler.step()
        metrics = evaluate(model, loaders["val"], device)
        ap50 = metrics["ap50"] if isinstance(metrics, dict) else float(metrics)
        if ap50 > best_ap50:
            best_ap50 = ap50
            torch.save(
                {
                    "epoch": epoch,
                    "ap50": ap50,
                    "num_classes": NUM_CLASSES,
                    "seed": SEED,
                    "model_state_dict": model.state_dict(),
                },
                CHECKPOINT,
            )
            print(f"Nouveau meilleur modèle (epoch {epoch}, AP50={ap50:.4f}) : {CHECKPOINT}")

        # Point de reprise en cas d'interruption (meilleur modèle inchangé).
        torch.save(
            {
                "epoch": epoch,
                "best_ap50": best_ap50,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "lr_scheduler_state_dict": lr_scheduler.state_dict(),
            },
            LAST_CHECKPOINT,
        )

    # On reprend le meilleur modèle sur val pour les prédictions finales.
    checkpoint = torch.load(CHECKPOINT, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    print(
        f"Meilleur checkpoint : epoch {checkpoint['epoch']}, "
        f"AP50={checkpoint['ap50']:.4f}"
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for split in ("val", "test"):
        records = predict(model, loaders[split], datasets[split], device)
        path = OUTPUT_DIR / f"predictions_{split}.json"
        path.write_text(json.dumps(records, indent=2), encoding="utf-8")
        print(f"{len(records)} prédictions sauvegardées : {path}")


if __name__ == "__main__":
    main()
