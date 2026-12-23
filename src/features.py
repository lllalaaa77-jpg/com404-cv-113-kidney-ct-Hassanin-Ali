"""Handcrafted Computer Vision feature extractor for the Baseline model.

Every feature group has a clear radiological/visual rationale for axial kidney CT:
1. Intensity histogram (32 bins) & quantiles: separates air/background, fluid
   (low-density cysts), soft tissue (normal/tumor), and hyperdense calcifications
   (kidney stones).
2. High-intensity bright-pixel ratios (>0.80, >0.90, >0.96): sensitive to stones.
3. Sobel gradient magnitude stats + histogram & Canny edge density: captures
   sharp cyst borders vs irregular tumor boundaries.
4. Laplacian variance & sharpness stats: measures interior homogeneity vs texture.
5. 4x4 spatial grid mean & std (32 dims): preserves coarse anatomical layout.
6. HOG-like gradient orientation histogram (4x4 cells x 8 bins = 128 dims):
   captures local structural shape patterns.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

from config import BASELINE_IMG_SIZE, CACHE_DIR


def extract_ct_features(gray_u8: np.ndarray, img_size: int = BASELINE_IMG_SIZE) -> np.ndarray:
    """Extract a fixed-length interpretable CV feature vector from a CT slice."""
    resized = cv2.resize(gray_u8, (img_size, img_size), interpolation=cv2.INTER_AREA)
    img = resized.astype(np.float32) / 255.0
    feats: list[np.ndarray] = []

    # 1. Global intensity histogram (32 bins)
    hist, _ = np.histogram(img, bins=32, range=(0.0, 1.0), density=False)
    feats.append((hist / max(hist.sum(), 1)).astype(np.float32))

    # 2. Global intensity & higher-order stats + bright-pixel ratios (stones)
    flat = img.ravel()
    mean = float(flat.mean())
    std = float(flat.std()) + 1e-6
    centered = (flat - mean) / std
    skew = float((centered**3).mean())
    kurt = float((centered**4).mean())
    p10, p25, p50, p75, p90, p99 = np.percentile(flat, [10, 25, 50, 75, 90, 99])
    iqr = float(p75 - p25)
    bright_80 = float((flat > 0.80).mean())
    bright_90 = float((flat > 0.90).mean())
    bright_96 = float((flat > 0.96).mean())
    dark_05 = float((flat < 0.05).mean())
    feats.append(
        np.array(
            [
                mean, std, float(p10), float(p25), float(p50), float(p75),
                float(p90), float(p99), iqr, skew, kurt,
                bright_80, bright_90, bright_96, dark_05,
            ],
            dtype=np.float32,
        )
    )

    # 3. Sobel gradient magnitude histogram & edge density
    gx = cv2.Sobel(img, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(img, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.sqrt(gx * gx + gy * gy)
    mag_norm = np.clip(mag / (mag.max() + 1e-6), 0.0, 1.0)
    ghist, _ = np.histogram(mag_norm, bins=16, range=(0.0, 1.0), density=False)
    feats.append((ghist / max(ghist.sum(), 1)).astype(np.float32))

    edges = cv2.Canny(resized, threshold1=60, threshold2=140)
    edge_density = float((edges > 0).mean())
    feats.append(
        np.array(
            [
                float(mag.mean()),
                float(mag.std()),
                float(np.percentile(mag, 90)),
                float(np.percentile(mag, 98)),
                edge_density,
            ],
            dtype=np.float32,
        )
    )

    # 4. Laplacian variance (texture / sharpness)
    lap = cv2.Laplacian(img, cv2.CV_32F, ksize=3)
    abs_lap = np.abs(lap)
    feats.append(
        np.array(
            [
                float(lap.var()),
                float(abs_lap.mean()),
                float(np.percentile(abs_lap, 95)),
            ],
            dtype=np.float32,
        )
    )

    # 5. Spatial 4x4 grid intensity mean & std (32 features)
    grid = 4
    cell = img_size // grid
    grid_vals: list[float] = []
    for r in range(grid):
        for c in range(grid):
            patch = img[r * cell : (r + 1) * cell, c * cell : (c + 1) * cell]
            grid_vals.append(float(patch.mean()))
            grid_vals.append(float(patch.std()))
    feats.append(np.asarray(grid_vals, dtype=np.float32))

    # 6. HOG-like unsigned orientation histogram: 4x4 cells x 8 bins = 128 dims
    ang = (np.degrees(np.arctan2(gy, gx)) + 180.0) % 180.0
    hog_bins = 8
    bin_width = 180.0 / hog_bins
    hog_feats: list[np.ndarray] = []
    for r in range(grid):
        for c in range(grid):
            pm = mag[r * cell : (r + 1) * cell, c * cell : (c + 1) * cell]
            pa = ang[r * cell : (r + 1) * cell, c * cell : (c + 1) * cell]
            bin_idx = np.clip((pa / bin_width).astype(np.int32), 0, hog_bins - 1)
            cell_hist = np.bincount(
                bin_idx.ravel(), weights=pm.ravel(), minlength=hog_bins
            ).astype(np.float32)
            cell_hist /= float(np.linalg.norm(cell_hist) + 1e-6)
            hog_feats.append(cell_hist)
    feats.append(np.concatenate(hog_feats, axis=0))

    return np.concatenate(feats, axis=0).astype(np.float32)


def extract_or_load_features(
    df: pd.DataFrame,
    cache_tag: str = "full",
    img_size: int = BASELINE_IMG_SIZE,
    cache_dir: Path = CACHE_DIR,
    use_cache: bool = True,
) -> np.ndarray:
    """Extract features for every row in ``df`` with optional NPZ caching."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / f"baseline_features_{cache_tag}_{img_size}.npz"

    if use_cache and cache_path.exists():
        data = np.load(cache_path, allow_pickle=False)
        if (
            "X" in data
            and data["X"].shape[0] == len(df)
            and "n_rows" in data
            and int(data["n_rows"]) == len(df)
        ):
            print(f"[INFO] Loaded cached baseline features: {cache_path} {data['X'].shape}")
            return data["X"].astype(np.float32)

    features: list[np.ndarray] = []
    for path_str in tqdm(df["path"].tolist(), desc="Extracting CV features"):
        img = cv2.imread(path_str, cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise FileNotFoundError(f"Failed to read image: {path_str}")
        features.append(extract_ct_features(img, img_size=img_size))

    X = np.stack(features, axis=0).astype(np.float32)
    if use_cache:
        np.savez_compressed(cache_path, X=X, n_rows=np.array(len(df)))
        print(f"[OK] Cached baseline features to {cache_path} {X.shape}")
    return X
