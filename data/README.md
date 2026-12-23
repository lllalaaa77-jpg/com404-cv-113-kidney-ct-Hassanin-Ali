# Data Directory

Raw dataset files are **excluded from Git** via `.gitignore` because the archive is ~1.52 GB compressed (exceeding the 50 MB course/GitHub limit).

## Dataset Source
- **Name:** CT Kidney Dataset: Normal–Cyst–Tumor–Stone
- **Kaggle URL:** https://www.kaggle.com/datasets/nazmul0087/ct-kidney-dataset-normal-cyst-tumor-and-stone
- **Classes:** `Cyst`, `Normal`, `Stone`, `Tumor` (12,446 axial CT slice images in total)

## Setup Options
1. **Automatic download via `kagglehub`:**
   ```bash
   python data/download_data.py
   ```
2. **Use an existing local copy:**
   Pass your dataset folder path directly to `src/prepare_data.py`:
   ```bash
   python src/prepare_data.py --data-dir "PATH_TO_DATASET"
   ```
   Nested wrapper folders (e.g., `CT-KIDNEY-DATASET-Normal-Cyst-Tumor-Stone/CT-KIDNEY-DATASET-Normal-Cyst-Tumor-Stone/`) are detected automatically.
