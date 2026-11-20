"""Télécharge et extrait le dataset Penn-Fudan Pedestrian."""

import subprocess
import zipfile
from pathlib import Path

URL = "https://www.cis.upenn.edu/~jshi/ped_html/PennFudanPed.zip"

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
ZIP_PATH = DATA_DIR / "PennFudanPed.zip"
EXTRACTED_DIR = DATA_DIR / "PennFudanPed"


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    if EXTRACTED_DIR.exists():
        print("Dataset déjà présent :", EXTRACTED_DIR)
        return

    if not ZIP_PATH.exists():
        print("Téléchargement :", URL)
        subprocess.run(
            ["curl.exe", "-L", "--fail", "--output", str(ZIP_PATH), URL],
            check=True,
        )

    print("Extraction...")
    with zipfile.ZipFile(ZIP_PATH) as archive:
        archive.extractall(DATA_DIR)

    print("Terminé :", EXTRACTED_DIR)


if __name__ == "__main__":
    main()
