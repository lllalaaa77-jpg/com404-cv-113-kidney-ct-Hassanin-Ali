# Kidney CT Classification: Normal, Cyst, Tumour, Stone

- **Course:** COM404 — Computer Vision, Al-Farabi University
- **Project Code:** CV-113
- **Student:** Hassanein Ali Dawood Salloum Al-Shammari (Morning Study)
- **Repository:** `https://github.com/lllalaaa77-jpg/com404-cv-113-kidney-ct-Hassanin-Ali`
- **Report:** [`report/report.pdf`](report/report.pdf)

## Problem
This project classifies axial abdominal CT kidney slices into four diagnostic categories: **Cyst**, **Normal**, **Stone**, and **Tumor**. It compares an interpretable handcrafted computer vision baseline against a fine-tuned pretrained CNN under a near-duplicate-aware split, reporting Accuracy, macro-F1, per-class metrics, confusion matrices, and an explicit data-leakage audit.

## Dataset & Split
- **Dataset:** *CT Kidney Dataset: Normal–Cyst–Tumor–Stone* (Kaggle, ~1.52 GB compressed, 12,446 anonymized JPEG slices)
- **URL:** https://www.kaggle.com/datasets/nazmul0087/ct-kidney-dataset-normal-cyst-tumor-and-stone
- **Class counts (Kaggle specification):** Normal `5,077` (~40.8%), Cyst `3,709` (~29.8%), Tumor `2,283` (~18.3%), Stone `1,377` (~11.1%)
- **Patient IDs & Leakage Control:** Explicit patient IDs are absent from the public JPEG filenames because DICOM headers were stripped during anonymization. `src/prepare_data.py` checks filenames empirically, detects **exact duplicates** (SHA-256) and **near-duplicate adjacent slices** (64-bit dHash, Hamming distance ≤ 6), clusters them via Union-Find, and constructs a **cluster-grouped stratified 70% / 15% / 15% split** (`seed=42`) so no duplicate/near-duplicate cluster crosses train/val/test.
- **Data Size Rule:** Raw images and model checkpoints are excluded via `.gitignore` to keep the repository lightweight (< 50 MB).

## Repository Structure
```text
com404-cv-113-kidney-ct-Hassanin-Ali/
├── data/
│   ├── README.md                 # Dataset instructions (no raw data committed)
│   └── download_data.py          # Kaggle download helper script
├── src/
│   ├── config.py                 # Paths, classes, seed, project metadata
│   ├── utils.py                  # Seeding, device helper, metrics, class weights
│   ├── prepare_data.py           # Duplicate/near-duplicate audit & grouped split
│   ├── features.py               # Handcrafted CV features for baseline
│   ├── model.py                  # Baseline linear softmax & pretrained CNN builder
│   ├── train.py                  # Reproducible training CLI (baseline / cnn)
│   ├── evaluate.py               # Test evaluation, CMs, plots & error examples
│   └── generate_report.py        # Compiles 2-page A4 (11pt) report/report.pdf
├── notebooks/
│   └── COM404_CV113_Walkthrough.ipynb
├── results/                      # Audit JSONs, CSV tables, evaluation figures
├── report/
│   └── report.pdf                # Final 2-page A4 technical report
├── COMMIT_PLAN.md                # 4-day commit schedule
├── PRESENTATION_GUIDE.md         # 5-minute presentation script & Q&A
├── requirements.txt
└── README.md
```

## Exact Run Commands (Fresh Clone)
```bash
git clone https://github.com/lllalaaa77-jpg/com404-cv-113-kidney-ct-Hassanin-Ali.git
cd com404-cv-113-kidney-ct-Hassanin-Ali

python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# Linux/macOS:
# source .venv/bin/activate

pip install -r requirements.txt

# 1. Download dataset (or skip if you already have a local copy)
python data/download_data.py

# 2. Scan dataset, run near-duplicate leakage audit, and build 70/15/15 split
python src/prepare_data.py --data-dir "PATH_TO_DATASET" --dhash-threshold 6 --seed 42

# 3. Train Baseline (handcrafted CV features + class-weighted linear softmax)
python src/train.py --model baseline --epochs 40 --batch-size 128 --seed 42

# 4. Fine-tune Pretrained CNN (ResNet-18 default; also supports mobilenet_v3_small, efficientnet_b0)
python src/train.py --model cnn --backbone resnet18 --epochs 8 --batch-size 32 --freeze-epochs 1 --seed 42

# 5. Evaluate both models on the held-out test split and save figures/tables
python src/evaluate.py --seed 42

# 6. Regenerate the 2-page A4 (11pt) report PDF from real experiment artifacts
python src/generate_report.py
```

## Main Results (Held-Out Test Set)
> **Status:** Pipeline verified; awaiting execution on the local dataset to populate real metrics and figures below. Do not insert estimated values.

| Model | Accuracy | Macro-F1 | Cyst F1 | Normal F1 | Stone F1 | Tumor F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Baseline (CV Features + Linear Softmax) | Pending | Pending | Pending | Pending | Pending | Pending |
| Pretrained CNN (`resnet18`, fine-tuned) | Pending | Pending | Pending | Pending | Pending | Pending |

After running `src/evaluate.py`, the embedded figure below will render automatically:

![Confusion Matrix Comparison](results/confusion_matrix_comparison.png)

## Reproducibility
- Random seed `42` is fixed across Python `random`, NumPy, PyTorch, CUDA, and `DataLoader` shuffling (`src/utils.py`).
- Baseline feature z-score standardization is fit **strictly on the training split** and stored inside the checkpoint.
- Model selection uses **validation macro-F1** (not accuracy) due to class imbalance.

## AI Tool Disclosure
AI assistance (**Google Antigravity / Gemini**) was used to help scaffold and organize the Python pipeline scripts, design the dHash near-duplicate leakage audit, build plotting and PDF generation utilities, and draft documentation wording. All dataset execution, verification of metrics, interpretation of error cases, and final submission review are performed by the student.
