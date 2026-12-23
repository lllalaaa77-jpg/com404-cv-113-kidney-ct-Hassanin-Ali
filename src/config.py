"""Central configuration and metadata for COM404 CV-113."""

from __future__ import annotations

from pathlib import Path

# Repository paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
CACHE_DIR = DATA_DIR / "cache"
RESULTS_DIR = PROJECT_ROOT / "results"
CHECKPOINTS_DIR = PROJECT_ROOT / "checkpoints"
REPORT_DIR = PROJECT_ROOT / "report"

# Project & author metadata
PROJECT_META = {
    "course": "COM404 — Computer Vision",
    "university": "Al-Farabi University",
    "project_code": "CV-113",
    "title": "Kidney CT Classification: Normal, Cyst, Tumour, Stone",
    "student_name": "Hassanein Ali Dawood Salloum Al-Shammari",
    "study_type": "Morning Study",
    "repo_name": "com404-cv-113-kidney-ct-Hassanin-Ali",
    "github_url": "https://github.com/lllalaaa77-jpg/com404-cv-113-kidney-ct-Hassanin-Ali",
    "dataset_name": "CT Kidney Dataset: Normal–Cyst–Tumor–Stone",
    "dataset_url": (
        "https://www.kaggle.com/datasets/nazmul0087/"
        "ct-kidney-dataset-normal-cyst-tumor-and-stone"
    ),
}

# Canonical class ordering (sorted alphabetically to match ImageFolder conventions)
CLASS_NAMES = ["Cyst", "Normal", "Stone", "Tumor"]
CLASS_TO_IDX = {name: idx for idx, name in enumerate(CLASS_NAMES)}
IDX_TO_CLASS = {idx: name for idx, name in enumerate(CLASS_NAMES)}

# Display colors (colorblind-friendly Okabe-Ito / publication palette)
CLASS_COLORS = {
    "Cyst": "#2A9D8F",
    "Normal": "#457B9D",
    "Stone": "#E76F51",
    "Tumor": "#E9C46A",
}

# Reproducibility and default hyperparameters
DEFAULT_SEED = 42
DEFAULT_TRAIN_RATIO = 0.70
DEFAULT_VAL_RATIO = 0.15
DEFAULT_TEST_RATIO = 0.15
DEFAULT_DHASH_THRESHOLD = 6

# Image defaults
BASELINE_IMG_SIZE = 128
CNN_IMG_SIZE = 224
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
