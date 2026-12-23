"""Data discovery, near-duplicate detection, leakage audit, and splitting.

Key design goals for COM404 CV-113:
1. Automatically locate Normal, Cyst, Stone, Tumor folders (handles nested
   Kaggle wrapper directories).
2. Explicitly check whether filenames/folders encode patient IDs (the public
   Kaggle version strips DICOM identifiers during JPEG anonymization).
3. Detect exact duplicates (SHA-256) and near-duplicate sequential CT slices
   using 64-bit Difference Hash (dHash) Hamming distance + Union-Find clustering.
4. Measure cross-split leakage of a naive random stratified split versus a
   group-aware stratified split that keeps every cluster inside ONE split.
5. Save deterministic train/val/test CSV (70/15/15) + audit JSON + plots.
"""

from __future__ import annotations

import argparse
import hashlib
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import cv2
import matplotlib
import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config import (
    CLASS_COLORS,
    CLASS_NAMES,
    CLASS_TO_IDX,
    DEFAULT_DHASH_THRESHOLD,
    DEFAULT_SEED,
    DEFAULT_TEST_RATIO,
    DEFAULT_TRAIN_RATIO,
    DEFAULT_VAL_RATIO,
    PROCESSED_DIR,
    RAW_DATA_DIR,
    RESULTS_DIR,
)
from utils import save_json, seed_everything

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


class UnionFind:
    """Disjoint-set structure for clustering duplicate/near-duplicate slices."""

    def __init__(self, n: int) -> None:
        self.parent = list(range(n))
        self.rank = [0] * n

    def find(self, x: int) -> int:
        root = x
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[x] != root:
            nxt = self.parent[x]
            self.parent[x] = root
            x = nxt
        return root

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        if self.rank[ra] < self.rank[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        if self.rank[ra] == self.rank[rb]:
            self.rank[ra] += 1


def find_class_directories(root: Path) -> dict[str, Path]:
    """Locate the four class directories under ``root`` (supports nesting)."""
    target_lower = {c.lower(): c for c in CLASS_NAMES}
    found: dict[str, Path] = {}

    if not root.exists():
        raise FileNotFoundError(f"Dataset directory does not exist: {root}")

    candidates = [root] + [p for p in root.rglob("*") if p.is_dir()]
    for d in candidates:
        key = d.name.lower()
        if key in target_lower and target_lower[key] not in found:
            # Verify the folder actually contains images directly
            has_img = any(
                f.is_file() and f.suffix.lower() in IMAGE_EXTENSIONS
                for f in d.iterdir()
            )
            if has_img:
                found[target_lower[key]] = d

    missing = [c for c in CLASS_NAMES if c not in found]
    if missing:
        raise FileNotFoundError(
            f"Could not find class folders {missing} inside {root}. "
            f"Found: {list(found.keys())}"
        )
    return found


def compute_sha256(path: Path) -> str:
    """Compute SHA-256 hex digest of raw image bytes."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_dhash_bits(gray_img: np.ndarray, hash_size: int = 8) -> np.ndarray:
    """Compute 64-bit Difference Hash (dHash) as a signed int8 {-1, +1} vector."""
    resized = cv2.resize(
        gray_img, (hash_size + 1, hash_size), interpolation=cv2.INTER_AREA
    )
    diff = resized[:, 1:] > resized[:, :-1]
    return np.where(diff.ravel(), 1, -1).astype(np.int8)


def inspect_patient_ids(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Check whether filenames match common patient-ID naming patterns."""
    # Example anonymized filenames in Kaggle dataset: "Cyst- (1).jpg", "Normal- (123).jpg"
    sample_names = [Path(r["rel_path"]).name for r in records[:10]]
    patient_patterns = [
        re.compile(r"(?:patient|pat|pid|subj|case)[_\-\s]*(\d+)", re.IGNORECASE),
        re.compile(r"\b(\d{4,})[_\-]\d+", re.IGNORECASE),
    ]
    matched = 0
    for r in records:
        name = Path(r["rel_path"]).stem
        if any(p.search(name) for p in patient_patterns):
            matched += 1

    ratio = matched / max(len(records), 1)
    has_patient_ids = ratio >= 0.5
    note = (
        "Explicit patient IDs detected in filenames; grouping can use them directly."
        if has_patient_ids
        else (
            "No explicit patient IDs found in filenames/folders (consistent with "
            "anonymized Kaggle JPEG export). Splitting uses per-image dHash "
            "near-duplicate clustering to reduce sequential-slice leakage."
        )
    )
    return {
        "has_explicit_patient_ids": has_patient_ids,
        "pattern_match_ratio": round(ratio, 4),
        "sample_filenames": sample_names,
        "note": note,
    }


def scan_and_hash_images(
    class_dirs: dict[str, Path], data_root: Path
) -> tuple[list[dict[str, Any]], int, dict[str, int]]:
    """Scan images, verify readability, record resolution, SHA-256, and dHash."""
    records: list[dict[str, Any]] = []
    skipped = 0
    resolutions: Counter[str] = Counter()

    for class_name in CLASS_NAMES:
        folder = class_dirs[class_name]
        files = sorted(
            f
            for f in folder.iterdir()
            if f.is_file() and f.suffix.lower() in IMAGE_EXTENSIONS
        )
        for path in tqdm(files, desc=f"Scanning {class_name:6s}", leave=False):
            try:
                with Image.open(path) as img:
                    width, height = img.size
                    gray = np.asarray(img.convert("L"))
                sha = compute_sha256(path)
                dhash = compute_dhash_bits(gray)
            except Exception:
                skipped += 1
                continue

            resolutions[f"{width}x{height}"] += 1
            try:
                rel = str(path.resolve().relative_to(data_root.resolve()))
            except ValueError:
                rel = f"{class_name}/{path.name}"

            records.append(
                {
                    "path": str(path.resolve()),
                    "rel_path": rel.replace("\\", "/"),
                    "label": class_name,
                    "label_idx": CLASS_TO_IDX[class_name],
                    "width": int(width),
                    "height": int(height),
                    "sha256": sha,
                    "dhash_vec": dhash,
                    "dhash_hex": "".join(
                        f"{int(''.join('1' if b > 0 else '0' for b in dhash[i:i+4]), 2):x}"
                        for i in range(0, 64, 4)
                    ),
                }
            )

    top_res = dict(resolutions.most_common(5))
    return records, skipped, top_res


def build_duplicate_clusters(
    records: list[dict[str, Any]],
    dhash_threshold: int = 6,
    chunk_size: int = 512,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Cluster exact duplicates and near-duplicate CT slices using Union-Find.

    Hamming distance between two {-1, +1}^64 vectors a, b is (64 - a·b) / 2.
    Using threshold T means a·b >= 64 - 2*T.
    """
    n = len(records)
    uf = UnionFind(n)

    # 1. Exact duplicate grouping by SHA-256
    sha_map: dict[str, list[int]] = defaultdict(list)
    for i, r in enumerate(records):
        sha_map[r["sha256"]].append(i)

    exact_dup_groups = 0
    exact_dup_extra_images = 0
    exact_dup_pairs = 0
    exact_cross_class = 0
    for idxs in sha_map.values():
        if len(idxs) > 1:
            exact_dup_groups += 1
            exact_dup_extra_images += len(idxs) - 1
            exact_dup_pairs += len(idxs) * (len(idxs) - 1) // 2
            labels = {records[k]["label"] for k in idxs}
            if len(labels) > 1:
                exact_cross_class += 1
            base = idxs[0]
            for k in idxs[1:]:
                uf.union(base, k)

    # 2. Near-duplicate grouping by 64-bit dHash Hamming distance
    X = np.stack([r["dhash_vec"] for r in records], axis=0).astype(np.float32)
    labels_arr = np.asarray([r["label_idx"] for r in records], dtype=np.int64)
    min_dot = 64.0 - 2.0 * float(dhash_threshold)

    near_pairs_total = 0
    near_pairs_cross_class = 0
    near_pairs_per_node = np.zeros(n, dtype=np.int32)

    for start in tqdm(range(0, n, chunk_size), desc="Near-dup check ", leave=False):
        end = min(start + chunk_size, n)
        # Compare chunk [start:end] against [start:n] to visit each pair once
        dots = X[start:end] @ X[start:].T
        rows, cols = np.where(dots >= min_dot)
        for r_off, c_off in zip(rows.tolist(), cols.tolist()):
            i = start + r_off
            j = start + c_off
            if j <= i:
                continue
            near_pairs_total += 1
            near_pairs_per_node[i] += 1
            near_pairs_per_node[j] += 1
            if labels_arr[i] != labels_arr[j]:
                near_pairs_cross_class += 1
            uf.union(i, j)

    # Map roots to contiguous group_id integers
    root_to_gid: dict[int, int] = {}
    group_ids = np.empty(n, dtype=np.int64)
    for i in range(n):
        root = uf.find(i)
        if root not in root_to_gid:
            root_to_gid[root] = len(root_to_gid)
        group_ids[i] = root_to_gid[root]

    cluster_sizes = np.bincount(group_ids)
    multi_clusters = cluster_sizes[cluster_sizes > 1]

    # Check if any cluster mixes classes
    cluster_labels: dict[int, set[int]] = defaultdict(set)
    for i, gid in enumerate(group_ids.tolist()):
        cluster_labels[gid].add(int(labels_arr[i]))
    mixed_clusters = sum(1 for s in cluster_labels.values() if len(s) > 1)

    stats = {
        "dhash_threshold_bits": int(dhash_threshold),
        "exact_duplicate_groups": int(exact_dup_groups),
        "exact_duplicate_extra_images": int(exact_dup_extra_images),
        "exact_duplicate_pairs": int(exact_dup_pairs),
        "exact_cross_class_groups": int(exact_cross_class),
        "near_duplicate_pairs": int(near_pairs_total),
        "near_duplicate_cross_class_pairs": int(near_pairs_cross_class),
        "images_with_near_duplicate": int((near_pairs_per_node > 0).sum()),
        "images_with_near_duplicate_pct": round(
            float((near_pairs_per_node > 0).mean() * 100.0), 2
        ),
        "total_unique_clusters": int(len(cluster_sizes)),
        "multi_image_clusters": int(len(multi_clusters)),
        "max_cluster_size": int(cluster_sizes.max()) if len(cluster_sizes) else 0,
        "mixed_class_clusters": int(mixed_clusters),
        "median_multi_cluster_size": (
            float(np.median(multi_clusters)) if len(multi_clusters) else 1.0
        ),
    }
    return group_ids, stats


def naive_stratified_split(
    labels: np.ndarray,
    train_ratio: float,
    val_ratio: float,
    seed: int,
) -> np.ndarray:
    """Create a standard image-level stratified split (used for leakage audit)."""
    rng = np.random.default_rng(seed)
    splits = np.full(len(labels), "train", dtype=object)

    for c in np.unique(labels):
        idxs = np.where(labels == c)[0].copy()
        rng.shuffle(idxs)
        n = len(idxs)
        n_train = int(round(n * train_ratio))
        n_val = int(round(n * val_ratio))
        # Ensure non-empty val/test if class has >=3 samples
        if n >= 3:
            n_val = max(1, n_val)
            n_train = min(n_train, n - n_val - 1)
        splits[idxs[n_train : n_train + n_val]] = "val"
        splits[idxs[n_train + n_val :]] = "test"
    return splits


def group_stratified_split(
    labels: np.ndarray,
    group_ids: np.ndarray,
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
    seed: int,
) -> np.ndarray:
    """Assign each duplicate cluster strictly to ONE split, balanced by class.

    Uses greedy largest-cluster-first assignment that minimizes class-count
    deficit relative to target split ratios.
    """
    rng = np.random.default_rng(seed)
    n_classes = len(CLASS_NAMES)
    split_names = ["train", "val", "test"]
    ratios = np.asarray([train_ratio, val_ratio, test_ratio], dtype=np.float64)
    ratios = ratios / ratios.sum()

    # Build group metadata: member indices and class-count vector
    groups: dict[int, list[int]] = defaultdict(list)
    for i, gid in enumerate(group_ids.tolist()):
        groups[gid].append(i)

    group_items = []
    for gid, idxs in groups.items():
        counts = np.bincount(labels[idxs], minlength=n_classes).astype(np.float64)
        primary_class = int(np.argmax(counts))
        group_items.append((len(idxs), float(rng.random()), gid, idxs, counts, primary_class))

    # Largest clusters first for stable ratio matching; random tie-breaker via seed
    group_items.sort(key=lambda t: (-t[0], t[1]))

    total_per_class = np.bincount(labels, minlength=n_classes).astype(np.float64)
    target = np.outer(ratios, np.maximum(total_per_class, 1.0))  # (3, C)
    current = np.zeros((3, n_classes), dtype=np.float64)
    total_target = ratios * len(labels)
    total_current = np.zeros(3, dtype=np.float64)

    assigned = np.full(len(labels), "train", dtype=object)

    for size, _tie, _gid, idxs, counts, _pc in group_items:
        # Score each split by relative remaining capacity across classes in this cluster
        present = counts > 0
        best_split = 0
        best_score = -1e18
        for s in range(3):
            # Fractional deficit for classes represented in this cluster
            cls_deficit = (target[s, present] - current[s, present]) / np.maximum(
                target[s, present], 1.0
            )
            size_deficit = (total_target[s] - total_current[s]) / max(total_target[s], 1.0)
            score = float(np.average(cls_deficit, weights=counts[present])) + 0.15 * size_deficit
            if score > best_score:
                best_score = score
                best_split = s

        s_name = split_names[best_split]
        assigned[idxs] = s_name
        current[best_split] += counts
        total_current[best_split] += size

    return assigned


def measure_cross_split_leakage(
    records: list[dict[str, Any]],
    splits: np.ndarray,
    dhash_threshold: int,
    chunk_size: int = 512,
) -> dict[str, Any]:
    """Count exact and near-duplicate test slices matching any train slice."""
    train_idx = np.where(splits == "train")[0]
    test_idx = np.where(splits == "test")[0]

    train_shas = {records[i]["sha256"] for i in train_idx}
    exact_leaked_test = sum(
        1 for i in test_idx if records[i]["sha256"] in train_shas
    )

    X_train = np.stack([records[i]["dhash_vec"] for i in train_idx], axis=0).astype(np.float32)
    X_test = np.stack([records[i]["dhash_vec"] for i in test_idx], axis=0).astype(np.float32)
    min_dot = 64.0 - 2.0 * float(dhash_threshold)

    near_leaked_test = 0
    for start in range(0, len(test_idx), chunk_size):
        end = min(start + chunk_size, len(test_idx))
        dots = X_test[start:end] @ X_train.T
        near_leaked_test += int((dots.max(axis=1) >= min_dot).sum())

    n_test = max(len(test_idx), 1)
    return {
        "test_size": int(len(test_idx)),
        "exact_dup_test_in_train": int(exact_leaked_test),
        "exact_dup_test_in_train_pct": round(exact_leaked_test / n_test * 100.0, 2),
        "near_dup_test_in_train": int(near_leaked_test),
        "near_dup_test_in_train_pct": round(near_leaked_test / n_test * 100.0, 2),
    }


def save_eda_plots(df: pd.DataFrame, audit: dict[str, Any], results_dir: Path) -> None:
    """Save class distribution and leakage comparison plots."""
    results_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.edgecolor": "#CCCCCC"})

    # 1. Class distribution across splits
    fig, ax = plt.subplots(figsize=(7.2, 4.2), dpi=180)
    x = np.arange(len(CLASS_NAMES))
    width = 0.25
    split_palette = {"train": "#1D3557", "val": "#457B9D", "test": "#E76F51"}
    for idx, sp in enumerate(["train", "val", "test"]):
        counts = [
            int(((df["label"] == c) & (df["split"] == sp)).sum()) for c in CLASS_NAMES
        ]
        bars = ax.bar(
            x + (idx - 1) * width,
            counts,
            width=width,
            label=f"{sp.capitalize()} (n={(df['split'] == sp).sum():,})",
            color=split_palette[sp],
            edgecolor="white",
            linewidth=0.6,
        )
        for bar, val in zip(bars, counts):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + max(df["label"].value_counts()) * 0.01,
                f"{val:,}",
                ha="center",
                va="bottom",
                fontsize=7.2,
                color="#222222",
            )

    ax.set_xticks(x)
    ax.set_xticklabels(CLASS_NAMES, fontsize=10, fontweight="bold")
    ax.set_ylabel("Number of CT Slices", fontsize=10)
    ax.set_title(
        "Class Distribution Across Leakage-Reduced Splits",
        fontsize=11.5,
        fontweight="bold",
        pad=10,
    )
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(results_dir / "class_distribution.png", bbox_inches="tight")
    plt.close(fig)

    # 2. Naive vs Group-aware leakage comparison
    naive = audit["leakage_naive_random_split"]
    grouped = audit["leakage_group_split"]
    fig, ax = plt.subplots(figsize=(6.4, 3.8), dpi=180)
    metrics = ["Exact Duplicate\nTest-in-Train (%)", f"Near-Duplicate (dHash≤{audit['near_duplicate_stats']['dhash_threshold_bits']})\nTest-in-Train (%)"]
    naive_vals = [naive["exact_dup_test_in_train_pct"], naive["near_dup_test_in_train_pct"]]
    group_vals = [grouped["exact_dup_test_in_train_pct"], grouped["near_dup_test_in_train_pct"]]

    xm = np.arange(len(metrics))
    w = 0.32
    b1 = ax.bar(xm - w / 2, naive_vals, width=w, color="#C1121F", label="Naive Random Split")
    b2 = ax.bar(xm + w / 2, group_vals, width=w, color="#2A9D8F", label="Cluster-Grouped Split (Ours)")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                h + 1.0,
                f"{h:.1f}%",
                ha="center",
                va="bottom",
                fontsize=9,
                fontweight="bold",
            )
    ax.set_xticks(xm)
    ax.set_xticklabels(metrics, fontsize=9.5)
    ax.set_ylabel("Test Slices Matching Train (%)", fontsize=9.5)
    ax.set_ylim(0, max(max(naive_vals), 10.0) * 1.25)
    ax.set_title("Cross-Split Leakage Audit: Naive vs. Grouped Split", fontsize=11, fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(results_dir / "leakage_audit.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Prepare CT Kidney dataset with near-duplicate clustering and leakage audit."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=RAW_DATA_DIR,
        help="Path to raw CT Kidney dataset directory.",
    )
    parser.add_argument(
        "--output-csv",
        type=Path,
        default=PROCESSED_DIR / "splits.csv",
        help="Output CSV path containing image paths, labels, group IDs, and splits.",
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=RESULTS_DIR,
        help="Directory to store split_audit.json and EDA plots.",
    )
    parser.add_argument(
        "--dhash-threshold",
        type=int,
        default=DEFAULT_DHASH_THRESHOLD,
        help="Max Hamming distance (out of 64 bits) to link near-duplicate slices (default: 6).",
    )
    parser.add_argument(
        "--train-ratio",
        type=float,
        default=DEFAULT_TRAIN_RATIO,
    )
    parser.add_argument(
        "--val-ratio",
        type=float,
        default=DEFAULT_VAL_RATIO,
    )
    parser.add_argument(
        "--test-ratio",
        type=float,
        default=DEFAULT_TEST_RATIO,
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
    )
    args = parser.parse_args()

    seed_everything(args.seed)
    class_dirs = find_class_directories(args.data_dir)
    print(f"[INFO] Found class directories under {args.data_dir}:")
    for cls, path in class_dirs.items():
        print(f"  - {cls:6s}: {path}")

    records, skipped, top_resolutions = scan_and_hash_images(class_dirs, args.data_dir)
    if not records:
        raise RuntimeError("No readable images found in dataset directories.")

    patient_check = inspect_patient_ids(records)
    print(f"[INFO] Loaded {len(records):,} valid images (skipped {skipped}).")
    print(f"[INFO] Patient ID check: {patient_check['note']}")

    group_ids, dup_stats = build_duplicate_clusters(
        records, dhash_threshold=args.dhash_threshold
    )
    labels_arr = np.asarray([r["label_idx"] for r in records], dtype=np.int64)

    naive_splits = naive_stratified_split(
        labels_arr, args.train_ratio, args.val_ratio, args.seed
    )
    grouped_splits = group_stratified_split(
        labels_arr,
        group_ids,
        args.train_ratio,
        args.val_ratio,
        args.test_ratio,
        args.seed,
    )

    leakage_naive = measure_cross_split_leakage(
        records, naive_splits, args.dhash_threshold
    )
    leakage_grouped = measure_cross_split_leakage(
        records, grouped_splits, args.dhash_threshold
    )

    df = pd.DataFrame(
        [
            {
                "path": r["path"],
                "rel_path": r["rel_path"],
                "label": r["label"],
                "label_idx": r["label_idx"],
                "width": r["width"],
                "height": r["height"],
                "sha256": r["sha256"],
                "dhash_hex": r["dhash_hex"],
                "group_id": int(group_ids[i]),
                "split": str(grouped_splits[i]),
                "naive_split": str(naive_splits[i]),
            }
            for i, r in enumerate(records)
        ]
    )

    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.output_csv, index=False, encoding="utf-8")

    # Summary counts per class and split
    split_counts = {
        sp: {
            c: int(((df["split"] == sp) & (df["label"] == c)).sum())
            for c in CLASS_NAMES
        }
        for sp in ["train", "val", "test"]
    }
    class_counts = {c: int((df["label"] == c).sum()) for c in CLASS_NAMES}

    audit = {
        "data_dir": str(args.data_dir.resolve()),
        "seed": int(args.seed),
        "total_images": int(len(df)),
        "skipped_images": int(skipped),
        "class_counts": class_counts,
        "split_counts": split_counts,
        "split_totals": {sp: int((df["split"] == sp).sum()) for sp in ["train", "val", "test"]},
        "top_resolutions": top_resolutions,
        "patient_id_check": patient_check,
        "near_duplicate_stats": dup_stats,
        "leakage_naive_random_split": leakage_naive,
        "leakage_group_split": leakage_grouped,
        "split_method": (
            f"Cluster-grouped stratified split (dHash Hamming <= {args.dhash_threshold}) "
            f"targeting {int(args.train_ratio*100)}/{int(args.val_ratio*100)}/{int(args.test_ratio*100)}"
        ),
    }
    save_json(audit, args.results_dir / "split_audit.json")
    save_eda_plots(df, audit, args.results_dir)

    print("\n=== Split & Leakage Audit Summary ===")
    print(f"Total valid images        : {audit['total_images']:,}")
    print(f"Class counts              : {class_counts}")
    print(f"Split totals (group split): {audit['split_totals']}")
    print(
        f"Exact dup groups / extra  : {dup_stats['exact_duplicate_groups']:,} / "
        f"{dup_stats['exact_duplicate_extra_images']:,}"
    )
    print(
        f"Near-dup pairs (dHash<={args.dhash_threshold}) : "
        f"{dup_stats['near_duplicate_pairs']:,} "
        f"({dup_stats['images_with_near_duplicate_pct']:.1f}% of images have >=1 near-dup)"
    )
    print(
        f"Naive random test-in-train: exact={leakage_naive['exact_dup_test_in_train_pct']:.1f}%, "
        f"near={leakage_naive['near_dup_test_in_train_pct']:.1f}%"
    )
    print(
        f"Grouped split test-in-train: exact={leakage_grouped['exact_dup_test_in_train_pct']:.1f}%, "
        f"near={leakage_grouped['near_dup_test_in_train_pct']:.1f}%"
    )
    print(f"[OK] Saved split CSV to   : {args.output_csv}")
    print(f"[OK] Saved audit JSON to  : {args.results_dir / 'split_audit.json'}")
    print(f"[OK] Saved EDA plots to   : {args.results_dir}")


if __name__ == "__main__":
    main()
