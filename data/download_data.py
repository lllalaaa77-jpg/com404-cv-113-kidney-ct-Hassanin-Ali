"""Dataset download helper for CT Kidney Dataset: Normal-Cyst-Tumor-Stone.

Source:
    https://www.kaggle.com/datasets/nazmul0087/ct-kidney-dataset-normal-cyst-tumor-and-stone

This script does NOT commit data to GitHub. It downloads the dataset locally
into ``data/raw/`` using ``kagglehub`` (or prints manual instructions if
``kagglehub`` / Kaggle credentials are unavailable).
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

DATASET_HANDLE = "nazmul0087/ct-kidney-dataset-normal-cyst-tumor-and-stone"
DATASET_URL = (
    "https://www.kaggle.com/datasets/nazmul0087/"
    "ct-kidney-dataset-normal-cyst-tumor-and-stone"
)
DEFAULT_TARGET_DIR = Path(__file__).resolve().parent / "raw"


def print_manual_instructions(target_dir: Path) -> None:
    """Print clear manual download and placement instructions."""
    print("\n=== Manual Download Instructions ===")
    print(f"1. Open: {DATASET_URL}")
    print("2. Download and unzip the archive (~1.52 GB compressed).")
    print(f"3. Place the extracted folder under: {target_dir}")
    print("   Expected structure (one nested wrapper folder is also supported):")
    print(f"     {target_dir}/CT-KIDNEY-DATASET-Normal-Cyst-Tumor-Stone/")
    print("       ├── Cyst/")
    print("       ├── Normal/")
    print("       ├── Stone/")
    print("       └── Tumor/")
    print("4. Or pass your existing local path directly to prepare_data.py:")
    print('   python src/prepare_data.py --data-dir "C:/path/to/your/dataset"')
    print("====================================\n")


def download_dataset(target_dir: Path, copy_files: bool = False) -> Path | None:
    """Download dataset via kagglehub and optionally copy into data/raw."""
    try:
        import kagglehub
    except ImportError:
        print("[INFO] 'kagglehub' is not installed. Run: pip install kagglehub")
        print_manual_instructions(target_dir)
        return None

    try:
        print(f"[INFO] Downloading '{DATASET_HANDLE}' via kagglehub...")
        cache_path = Path(kagglehub.dataset_download(DATASET_HANDLE))
        print(f"[OK] Downloaded to kagglehub cache: {cache_path}")
    except Exception as exc:
        print(f"[WARN] Automatic download failed: {exc}")
        print_manual_instructions(target_dir)
        return None

    target_dir.mkdir(parents=True, exist_ok=True)
    if copy_files:
        dest = target_dir / "CT-KIDNEY-DATASET-Normal-Cyst-Tumor-Stone"
        if dest.exists():
            print(f"[INFO] Target directory already exists: {dest}")
        else:
            print(f"[INFO] Copying dataset into {dest} ...")
            shutil.copytree(cache_path, dest)
            print(f"[OK] Copied to {dest}")
        return dest

    print("\n[NEXT STEP] Run data preparation directly from the downloaded path:")
    print(f'  python src/prepare_data.py --data-dir "{cache_path}"')
    return cache_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download CT Kidney Dataset from Kaggle (never committed to Git)."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_TARGET_DIR,
        help="Local destination folder for raw dataset (default: data/raw).",
    )
    parser.add_argument(
        "--copy",
        action="store_true",
        help="Copy files from kagglehub cache into --output-dir.",
    )
    parser.add_argument(
        "--instructions-only",
        action="store_true",
        help="Print manual download instructions without calling Kaggle.",
    )
    args = parser.parse_args()

    if args.instructions_only:
        print_manual_instructions(args.output_dir)
        return

    download_dataset(args.output_dir, copy_files=args.copy)


if __name__ == "__main__":
    main()
