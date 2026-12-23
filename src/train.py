"""Training script for Baseline (handcrafted CV + Linear Softmax) and Pretrained CNN.

Examples:
    python src/train.py --model baseline --epochs 40
    python src/train.py --model cnn --backbone resnet18 --epochs 8 --batch-size 32
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset, TensorDataset
from torchvision import transforms
from tqdm import tqdm

from config import (
    BASELINE_IMG_SIZE,
    CACHE_DIR,
    CHECKPOINTS_DIR,
    CLASS_NAMES,
    CNN_IMG_SIZE,
    DEFAULT_SEED,
    IMAGENET_MEAN,
    IMAGENET_STD,
    PROCESSED_DIR,
    RESULTS_DIR,
)
from features import extract_or_load_features
from model import (
    SUPPORTED_BACKBONES,
    BaselineLinearClassifier,
    build_cnn_model,
    set_requires_grad,
)
from utils import (
    compute_class_weights,
    compute_classification_metrics,
    get_device,
    save_json,
    seed_everything,
)


class KidneyCTDataset(Dataset):
    """PyTorch Dataset loading CT slice JPEGs/PNGs from a split DataFrame."""

    def __init__(self, df: pd.DataFrame, transform: transforms.Compose) -> None:
        self.paths = df["path"].tolist()
        self.labels = df["label_idx"].astype(int).tolist()
        self.rel_paths = df["rel_path"].tolist()
        self.transform = transform

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        with Image.open(self.paths[idx]) as img:
            rgb = img.convert("RGB")
        return self.transform(rgb), self.labels[idx]


def build_cnn_transforms(img_size: int) -> tuple[transforms.Compose, transforms.Compose]:
    """Build medically plausible train augmentations and deterministic eval transforms."""
    train_tf = transforms.Compose(
        [
            transforms.Resize((img_size, img_size)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=10),
            transforms.RandomAffine(
                degrees=0, translate=(0.05, 0.05), scale=(0.95, 1.05)
            ),
            transforms.ColorJitter(brightness=0.10, contrast=0.10),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )
    eval_tf = transforms.Compose(
        [
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )
    return train_tf, eval_tf


def maybe_subsample(df: pd.DataFrame, max_per_class: int | None, seed: int) -> pd.DataFrame:
    """Optionally cap rows per class inside each split (for quick debugging only)."""
    if not max_per_class or max_per_class <= 0:
        return df.reset_index(drop=True)
    parts = []
    for (_sp, _lbl), grp in df.groupby(["split", "label"], sort=True):
        if len(grp) > max_per_class:
            parts.append(grp.sample(n=max_per_class, random_state=seed))
        else:
            parts.append(grp)
    return pd.concat(parts, ignore_index=True)


def run_eval_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, dict[str, Any]]:
    """Run one validation pass and return average loss + metrics dict."""
    model.eval()
    total_loss = 0.0
    total_n = 0
    all_preds: list[np.ndarray] = []
    all_targets: list[np.ndarray] = []

    with torch.no_grad():
        for xb, yb in loader:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            logits = model(xb)
            loss = criterion(logits, yb)
            bs = yb.size(0)
            total_loss += float(loss.item()) * bs
            total_n += bs
            all_preds.append(logits.argmax(dim=1).cpu().numpy())
            all_targets.append(yb.cpu().numpy())

    y_pred = np.concatenate(all_preds, axis=0)
    y_true = np.concatenate(all_targets, axis=0)
    metrics = compute_classification_metrics(y_true, y_pred, CLASS_NAMES)
    return total_loss / max(total_n, 1), metrics


def train_baseline(args: argparse.Namespace, df: pd.DataFrame, device: torch.device) -> None:
    """Train standardized handcrafted-feature linear softmax baseline."""
    t0 = time.time()
    cache_tag = (
        f"subset_{args.max_per_class}" if args.max_per_class else "full"
    )
    X_all = extract_or_load_features(
        df,
        cache_tag=cache_tag,
        img_size=args.baseline_img_size,
        cache_dir=CACHE_DIR,
        use_cache=not args.no_cache,
    )
    y_all = df["label_idx"].astype(np.int64).to_numpy()
    splits = df["split"].to_numpy()

    train_mask = splits == "train"
    val_mask = splits == "val"

    X_train, y_train = X_all[train_mask], y_all[train_mask]
    X_val, y_val = X_all[val_mask], y_all[val_mask]

    # Fit z-score scaler STRICTLY on train set to prevent leakage
    mean = X_train.mean(axis=0, keepdims=True)
    std = X_train.std(axis=0, keepdims=True)
    std = np.where(std < 1e-6, 1.0, std)
    X_train_s = (X_train - mean) / std
    X_val_s = (X_val - mean) / std

    train_ds = TensorDataset(
        torch.tensor(X_train_s, dtype=torch.float32),
        torch.tensor(y_train, dtype=torch.long),
    )
    val_ds = TensorDataset(
        torch.tensor(X_val_s, dtype=torch.float32),
        torch.tensor(y_val, dtype=torch.long),
    )

    gen = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, generator=gen)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size * 2, shuffle=False)

    model = BaselineLinearClassifier(
        in_features=X_train_s.shape[1], num_classes=len(CLASS_NAMES), dropout=0.1
    ).to(device)
    class_weights = compute_class_weights(y_train, len(CLASS_NAMES)).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    best_f1 = -1.0
    best_epoch = 0
    history: list[dict[str, Any]] = []
    ckpt_path = args.checkpoints_dir / "best_baseline.pt"
    args.checkpoints_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"\n[TRAIN] Baseline (Handcrafted CV [{X_train_s.shape[1]} dims] + Linear Softmax) "
        f"| epochs={args.epochs} | lr={args.lr} | device={device}"
    )

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        n_seen = 0
        correct = 0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
            bs = yb.size(0)
            running_loss += float(loss.item()) * bs
            correct += int((logits.argmax(dim=1) == yb).sum().item())
            n_seen += bs
        scheduler.step()

        train_loss = running_loss / max(n_seen, 1)
        train_acc = correct / max(n_seen, 1)
        val_loss, val_metrics = run_eval_epoch(model, val_loader, criterion, device)
        val_f1 = val_metrics["macro_f1"]
        val_acc = val_metrics["accuracy"]

        history.append(
            {
                "epoch": epoch,
                "train_loss": round(train_loss, 5),
                "train_acc": round(train_acc, 5),
                "val_loss": round(val_loss, 5),
                "val_acc": round(val_acc, 5),
                "val_macro_f1": round(val_f1, 5),
                "lr": float(optimizer.param_groups[0]["lr"]),
            }
        )

        if val_f1 > best_f1:
            best_f1 = val_f1
            best_epoch = epoch
            torch.save(
                {
                    "model_type": "baseline",
                    "state_dict": model.state_dict(),
                    "in_features": int(X_train_s.shape[1]),
                    "scaler_mean": mean.squeeze(0).astype(np.float32),
                    "scaler_std": std.squeeze(0).astype(np.float32),
                    "img_size": int(args.baseline_img_size),
                    "class_names": CLASS_NAMES,
                    "best_epoch": epoch,
                    "best_val_macro_f1": float(val_f1),
                    "best_val_accuracy": float(val_acc),
                    "hyperparams": {
                        "epochs": int(args.epochs),
                        "batch_size": int(args.batch_size),
                        "lr": float(args.lr),
                        "weight_decay": float(args.weight_decay),
                        "seed": int(args.seed),
                    },
                },
                ckpt_path,
            )

        if epoch == 1 or epoch % 5 == 0 or epoch == args.epochs:
            print(
                f"  Epoch {epoch:02d}/{args.epochs} | "
                f"tr_loss={train_loss:.4f} tr_acc={train_acc:.3f} | "
                f"va_loss={val_loss:.4f} va_acc={val_acc:.3f} va_f1={val_f1:.3f}"
            )

    elapsed = round(time.time() - t0, 2)
    out = {
        "model_type": "baseline",
        "feature_dim": int(X_train_s.shape[1]),
        "best_epoch": best_epoch,
        "best_val_macro_f1": round(best_f1, 6),
        "elapsed_seconds": elapsed,
        "hyperparams": {
            "epochs": int(args.epochs),
            "batch_size": int(args.batch_size),
            "lr": float(args.lr),
            "weight_decay": float(args.weight_decay),
            "img_size": int(args.baseline_img_size),
            "seed": int(args.seed),
            "class_weights": [round(float(w), 4) for w in class_weights.cpu().tolist()],
        },
        "history": history,
    }
    save_json(out, args.results_dir / "history_baseline.json")
    print(f"[OK] Baseline best val macro-F1={best_f1:.4f} (epoch {best_epoch}) in {elapsed:.1f}s")
    print(f"[OK] Saved checkpoint: {ckpt_path}")


def train_cnn(args: argparse.Namespace, df: pd.DataFrame, device: torch.device) -> None:
    """Fine-tune a pretrained CNN backbone with class-weighted cross-entropy."""
    t0 = time.time()
    train_df = df[df["split"] == "train"].reset_index(drop=True)
    val_df = df[df["split"] == "val"].reset_index(drop=True)

    train_tf, eval_tf = build_cnn_transforms(args.img_size)
    train_ds = KidneyCTDataset(train_df, transform=train_tf)
    val_ds = KidneyCTDataset(val_df, transform=eval_tf)

    gen = torch.Generator().manual_seed(args.seed)
    pin_mem = device.type == "cuda"
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=pin_mem,
        generator=gen,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=pin_mem,
    )

    model, backbone_params, head_params = build_cnn_model(
        backbone=args.backbone,
        num_classes=len(CLASS_NAMES),
        pretrained=not args.no_pretrained,
        dropout=args.dropout,
    )
    model = model.to(device)

    class_weights = compute_class_weights(
        train_df["label_idx"].to_numpy(), len(CLASS_NAMES)
    ).to(device)
    criterion = nn.CrossEntropyLoss(
        weight=class_weights, label_smoothing=args.label_smoothing
    )

    optimizer = torch.optim.AdamW(
        [
            {"params": backbone_params, "lr": args.backbone_lr},
            {"params": head_params, "lr": args.head_lr},
        ],
        weight_decay=args.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    best_f1 = -1.0
    best_epoch = 0
    history: list[dict[str, Any]] = []
    ckpt_path = args.checkpoints_dir / "best_cnn.pt"
    args.checkpoints_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"\n[TRAIN] Pretrained CNN ({args.backbone}) | epochs={args.epochs} "
        f"(freeze_warmup={args.freeze_epochs}) | bs={args.batch_size} | "
        f"backbone_lr={args.backbone_lr} head_lr={args.head_lr} | device={device}"
    )

    for epoch in range(1, args.epochs + 1):
        frozen = epoch <= args.freeze_epochs
        set_requires_grad(backbone_params, not frozen)
        model.train()

        running_loss = 0.0
        n_seen = 0
        correct = 0
        pbar = tqdm(
            train_loader,
            desc=f"Epoch {epoch:02d}/{args.epochs} ({'head' if frozen else 'full'})",
            leave=False,
        )
        for xb, yb in pbar:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()

            bs = yb.size(0)
            running_loss += float(loss.item()) * bs
            correct += int((logits.argmax(dim=1) == yb).sum().item())
            n_seen += bs
            pbar.set_postfix(loss=f"{loss.item():.4f}")

        scheduler.step()
        train_loss = running_loss / max(n_seen, 1)
        train_acc = correct / max(n_seen, 1)

        val_loss, val_metrics = run_eval_epoch(model, val_loader, criterion, device)
        val_f1 = val_metrics["macro_f1"]
        val_acc = val_metrics["accuracy"]

        history.append(
            {
                "epoch": epoch,
                "stage": "frozen_backbone" if frozen else "fine_tune",
                "train_loss": round(train_loss, 5),
                "train_acc": round(train_acc, 5),
                "val_loss": round(val_loss, 5),
                "val_acc": round(val_acc, 5),
                "val_macro_f1": round(val_f1, 5),
                "backbone_lr": float(optimizer.param_groups[0]["lr"]),
                "head_lr": float(optimizer.param_groups[1]["lr"]),
            }
        )

        print(
            f"  Epoch {epoch:02d}/{args.epochs} [{'head' if frozen else 'full'}] | "
            f"tr_loss={train_loss:.4f} tr_acc={train_acc:.3f} | "
            f"va_loss={val_loss:.4f} va_acc={val_acc:.3f} va_f1={val_f1:.3f}"
        )

        if val_f1 > best_f1:
            best_f1 = val_f1
            best_epoch = epoch
            torch.save(
                {
                    "model_type": "cnn",
                    "backbone": args.backbone,
                    "state_dict": model.state_dict(),
                    "img_size": int(args.img_size),
                    "dropout": float(args.dropout),
                    "class_names": CLASS_NAMES,
                    "best_epoch": epoch,
                    "best_val_macro_f1": float(val_f1),
                    "best_val_accuracy": float(val_acc),
                    "hyperparams": {
                        "backbone": args.backbone,
                        "pretrained": not args.no_pretrained,
                        "epochs": int(args.epochs),
                        "freeze_epochs": int(args.freeze_epochs),
                        "batch_size": int(args.batch_size),
                        "backbone_lr": float(args.backbone_lr),
                        "head_lr": float(args.head_lr),
                        "weight_decay": float(args.weight_decay),
                        "label_smoothing": float(args.label_smoothing),
                        "dropout": float(args.dropout),
                        "img_size": int(args.img_size),
                        "seed": int(args.seed),
                    },
                },
                ckpt_path,
            )

    elapsed = round(time.time() - t0, 2)
    out = {
        "model_type": "cnn",
        "backbone": args.backbone,
        "best_epoch": best_epoch,
        "best_val_macro_f1": round(best_f1, 6),
        "elapsed_seconds": elapsed,
        "hyperparams": {
            "backbone": args.backbone,
            "pretrained": not args.no_pretrained,
            "epochs": int(args.epochs),
            "freeze_epochs": int(args.freeze_epochs),
            "batch_size": int(args.batch_size),
            "backbone_lr": float(args.backbone_lr),
            "head_lr": float(args.head_lr),
            "weight_decay": float(args.weight_decay),
            "label_smoothing": float(args.label_smoothing),
            "dropout": float(args.dropout),
            "img_size": int(args.img_size),
            "seed": int(args.seed),
            "class_weights": [round(float(w), 4) for w in class_weights.cpu().tolist()],
        },
        "history": history,
    }
    save_json(out, args.results_dir / "history_cnn.json")
    print(f"[OK] CNN best val macro-F1={best_f1:.4f} (epoch {best_epoch}) in {elapsed:.1f}s")
    print(f"[OK] Saved checkpoint: {ckpt_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Baseline or Pretrained CNN model.")
    parser.add_argument("--model", choices=["baseline", "cnn"], required=True)
    parser.add_argument("--splits-csv", type=Path, default=PROCESSED_DIR / "splits.csv")
    parser.add_argument("--checkpoints-dir", type=Path, default=CHECKPOINTS_DIR)
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--max-per-class", type=int, default=None, help="Debug subset cap per class/split.")
    parser.add_argument("--no-cache", action="store_true")

    # Shared optimization args
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--weight-decay", type=float, default=1e-4)

    # Baseline args
    parser.add_argument("--lr", type=float, default=1e-2, help="Learning rate for baseline.")
    parser.add_argument("--baseline-img-size", type=int, default=BASELINE_IMG_SIZE)

    # CNN args
    parser.add_argument("--backbone", choices=SUPPORTED_BACKBONES, default="resnet18")
    parser.add_argument("--img-size", type=int, default=CNN_IMG_SIZE)
    parser.add_argument("--freeze-epochs", type=int, default=1)
    parser.add_argument("--backbone-lr", type=float, default=1e-4)
    parser.add_argument("--head-lr", type=float, default=5e-4)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--label-smoothing", type=float, default=0.05)
    parser.add_argument("--no-pretrained", action="store_true")

    args = parser.parse_args()

    # Fill sensible defaults per model type
    if args.epochs is None:
        args.epochs = 40 if args.model == "baseline" else 8
    if args.batch_size is None:
        args.batch_size = 128 if args.model == "baseline" else 32

    seed_everything(args.seed)
    device = get_device(args.device)

    if not args.splits_csv.exists():
        raise FileNotFoundError(
            f"Splits CSV not found at {args.splits_csv}. Run src/prepare_data.py first."
        )
    df = pd.read_csv(args.splits_csv)
    df = maybe_subsample(df, args.max_per_class, args.seed)
    print(f"[INFO] Loaded split rows: {len(df):,} | counts={df['split'].value_counts().to_dict()}")

    if args.model == "baseline":
        train_baseline(args, df, device)
    else:
        train_cnn(args, df, device)


if __name__ == "__main__":
    main()
