"""Evaluation, comparison tables, confusion matrices, and error-case visualization."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config import (
    CACHE_DIR,
    CHECKPOINTS_DIR,
    CLASS_NAMES,
    DEFAULT_SEED,
    PROCESSED_DIR,
    RESULTS_DIR,
)
from features import extract_or_load_features
from model import BaselineLinearClassifier, build_cnn_model
from train import KidneyCTDataset, build_cnn_transforms, maybe_subsample
from utils import (
    compute_classification_metrics,
    get_device,
    load_json,
    save_json,
    seed_everything,
)


def evaluate_baseline(
    ckpt_path: Path,
    df: pd.DataFrame,
    device: torch.device,
    cache_tag: str,
    use_cache: bool,
) -> dict[str, Any]:
    """Evaluate baseline checkpoint on the test split."""
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    img_size = int(ckpt["img_size"])
    X_all = extract_or_load_features(
        df,
        cache_tag=cache_tag,
        img_size=img_size,
        cache_dir=CACHE_DIR,
        use_cache=use_cache,
    )
    test_mask = (df["split"] == "test").to_numpy()
    X_test = X_all[test_mask]
    y_test = df.loc[test_mask, "label_idx"].astype(np.int64).to_numpy()

    mean = ckpt["scaler_mean"]
    std = ckpt["scaler_std"]
    X_test_s = (X_test - mean) / std

    model = BaselineLinearClassifier(
        in_features=int(ckpt["in_features"]), num_classes=len(CLASS_NAMES)
    ).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    with torch.no_grad():
        xb = torch.tensor(X_test_s, dtype=torch.float32, device=device)
        logits = model(xb)
        probs = torch.softmax(logits, dim=1).cpu().numpy()
        preds = probs.argmax(axis=1)

    metrics = compute_classification_metrics(y_test, preds, CLASS_NAMES)
    return {
        "model_name": "Baseline (CV Features + Linear Softmax)",
        "short_name": "Baseline",
        "best_epoch": int(ckpt["best_epoch"]),
        "best_val_macro_f1": round(float(ckpt["best_val_macro_f1"]), 6),
        "test_metrics": metrics,
        "y_true": y_test,
        "y_pred": preds,
        "probs": probs,
        "test_df": df.loc[test_mask].reset_index(drop=True),
    }


def evaluate_cnn(
    ckpt_path: Path,
    df: pd.DataFrame,
    device: torch.device,
    batch_size: int = 32,
    num_workers: int = 0,
) -> dict[str, Any]:
    """Evaluate pretrained CNN checkpoint on the test split."""
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    backbone = str(ckpt["backbone"])
    img_size = int(ckpt["img_size"])
    dropout = float(ckpt.get("dropout", 0.3))

    model, _, _ = build_cnn_model(
        backbone=backbone,
        num_classes=len(CLASS_NAMES),
        pretrained=False,
        dropout=dropout,
    )
    model.load_state_dict(ckpt["state_dict"])
    model = model.to(device)
    model.eval()

    test_df = df[df["split"] == "test"].reset_index(drop=True)
    _, eval_tf = build_cnn_transforms(img_size)
    test_ds = KidneyCTDataset(test_df, transform=eval_tf)
    test_loader = DataLoader(
        test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers
    )

    all_probs: list[np.ndarray] = []
    all_targets: list[np.ndarray] = []
    with torch.no_grad():
        for xb, yb in test_loader:
            xb = xb.to(device, non_blocking=True)
            logits = model(xb)
            probs = torch.softmax(logits, dim=1).cpu().numpy()
            all_probs.append(probs)
            all_targets.append(yb.numpy())

    probs_arr = np.concatenate(all_probs, axis=0)
    y_true = np.concatenate(all_targets, axis=0)
    y_pred = probs_arr.argmax(axis=1)
    metrics = compute_classification_metrics(y_true, y_pred, CLASS_NAMES)

    return {
        "model_name": f"Pretrained CNN ({backbone})",
        "short_name": f"CNN ({backbone})",
        "backbone": backbone,
        "best_epoch": int(ckpt["best_epoch"]),
        "best_val_macro_f1": round(float(ckpt["best_val_macro_f1"]), 6),
        "test_metrics": metrics,
        "y_true": y_true,
        "y_pred": y_pred,
        "probs": probs_arr,
        "test_df": test_df,
    }


def _draw_cm(ax: plt.Axes, cm: np.ndarray, title: str, cmap: str = "Blues") -> None:
    """Draw an annotated raw-count + row-normalized confusion matrix."""
    row_sums = np.maximum(cm.sum(axis=1, keepdims=True), 1)
    cm_norm = cm / row_sums

    im = ax.imshow(cm_norm, interpolation="nearest", cmap=cmap, vmin=0.0, vmax=1.0)
    ax.set_xticks(np.arange(len(CLASS_NAMES)))
    ax.set_yticks(np.arange(len(CLASS_NAMES)))
    ax.set_xticklabels(CLASS_NAMES, fontsize=9, fontweight="bold")
    ax.set_yticklabels(CLASS_NAMES, fontsize=9, fontweight="bold")
    ax.set_xlabel("Predicted Label", fontsize=9.5, fontweight="bold")
    ax.set_ylabel("True Label", fontsize=9.5, fontweight="bold")
    ax.set_title(title, fontsize=10.5, fontweight="bold", pad=8)

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            val = cm[i, j]
            pct = cm_norm[i, j] * 100.0
            txt_color = "white" if cm_norm[i, j] >= 0.55 else "#1F2937"
            ax.text(
                j,
                i,
                f"{val}\n({pct:.1f}%)",
                ha="center",
                va="center",
                color=txt_color,
                fontsize=8.2,
                fontweight="bold" if i == j else "normal",
            )
    return im


def save_confusion_matrices(
    baseline_res: dict[str, Any] | None,
    cnn_res: dict[str, Any] | None,
    results_dir: Path,
) -> None:
    """Save individual and side-by-side confusion matrix figures."""
    if baseline_res:
        cm = np.asarray(baseline_res["test_metrics"]["confusion_matrix"])
        fig, ax = plt.subplots(figsize=(5.0, 4.4), dpi=180)
        im = _draw_cm(
            ax,
            cm,
            f"Baseline Test Confusion Matrix\nAcc={baseline_res['test_metrics']['accuracy']*100:.1f}% | macro-F1={baseline_res['test_metrics']['macro_f1']*100:.1f}%",
            cmap="Oranges",
        )
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        fig.tight_layout()
        fig.savefig(results_dir / "confusion_matrix_baseline.png", bbox_inches="tight")
        plt.close(fig)

    if cnn_res:
        cm = np.asarray(cnn_res["test_metrics"]["confusion_matrix"])
        fig, ax = plt.subplots(figsize=(5.0, 4.4), dpi=180)
        im = _draw_cm(
            ax,
            cm,
            f"{cnn_res['short_name']} Test Confusion Matrix\nAcc={cnn_res['test_metrics']['accuracy']*100:.1f}% | macro-F1={cnn_res['test_metrics']['macro_f1']*100:.1f}%",
            cmap="Blues",
        )
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        fig.tight_layout()
        fig.savefig(results_dir / "confusion_matrix_cnn.png", bbox_inches="tight")
        plt.close(fig)

    if baseline_res and cnn_res:
        fig, axes = plt.subplots(
            1, 2, figsize=(9.6, 4.1), dpi=200, layout="constrained"
        )
        cm_b = np.asarray(baseline_res["test_metrics"]["confusion_matrix"])
        cm_c = np.asarray(cnn_res["test_metrics"]["confusion_matrix"])
        _draw_cm(
            axes[0],
            cm_b,
            f"Baseline (CV + Linear)\nAcc {baseline_res['test_metrics']['accuracy']*100:.1f}% | F1 {baseline_res['test_metrics']['macro_f1']*100:.1f}%",
            cmap="Blues",
        )
        im = _draw_cm(
            axes[1],
            cm_c,
            f"{cnn_res['short_name']} (Fine-Tuned)\nAcc {cnn_res['test_metrics']['accuracy']*100:.1f}% | F1 {cnn_res['test_metrics']['macro_f1']*100:.1f}%",
            cmap="Blues",
        )
        cbar = fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.88, pad=0.025)
        cbar.set_label("Row-Normalized Recall", fontsize=8.5)
        fig.savefig(results_dir / "confusion_matrix_comparison.png", bbox_inches="tight")
        plt.close(fig)


def save_model_comparison_plot(
    baseline_res: dict[str, Any], cnn_res: dict[str, Any], results_dir: Path
) -> None:
    """Plot overall and per-class F1 comparison between Baseline and CNN."""
    labels = ["Accuracy", "Macro-F1"] + [f"F1: {c}" for c in CLASS_NAMES]
    b_m = baseline_res["test_metrics"]
    c_m = cnn_res["test_metrics"]
    b_vals = [b_m["accuracy"] * 100, b_m["macro_f1"] * 100] + [
        b_m["per_class"][c]["f1"] * 100 for c in CLASS_NAMES
    ]
    c_vals = [c_m["accuracy"] * 100, c_m["macro_f1"] * 100] + [
        c_m["per_class"][c]["f1"] * 100 for c in CLASS_NAMES
    ]

    x = np.arange(len(labels))
    w = 0.35
    fig, ax = plt.subplots(figsize=(8.0, 3.9), dpi=200)
    r1 = ax.bar(x - w / 2, b_vals, width=w, color="#8D99AE", label=baseline_res["short_name"])
    r2 = ax.bar(x + w / 2, c_vals, width=w, color="#1D3557", label=cnn_res["short_name"])
    for bars in (r1, r2):
        for bar in bars:
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                h + 1.0,
                f"{h:.1f}",
                ha="center",
                va="bottom",
                fontsize=7.3,
                color="#1F2937",
            )
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.8, fontweight="bold")
    ax.set_ylabel("Score (%)", fontsize=9.5)
    ax.set_ylim(0, 112)
    ax.set_title("Test Set Performance: Baseline vs. Fine-Tuned Pretrained CNN", fontsize=11, fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(results_dir / "model_comparison.png", bbox_inches="tight")
    plt.close(fig)


def save_training_curves(results_dir: Path) -> None:
    """Plot CNN training/validation loss and validation macro-F1 curves."""
    hist_path = results_dir / "history_cnn.json"
    if not hist_path.exists():
        return
    data = load_json(hist_path)
    hist = data.get("history", [])
    if not hist:
        return

    epochs = [h["epoch"] for h in hist]
    tr_loss = [h["train_loss"] for h in hist]
    va_loss = [h["val_loss"] for h in hist]
    va_f1 = [h["val_macro_f1"] * 100 for h in hist]
    va_acc = [h["val_acc"] * 100 for h in hist]

    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.4), dpi=180)
    axes[0].plot(epochs, tr_loss, "o-", color="#1D3557", label="Train Loss", linewidth=1.8)
    axes[0].plot(epochs, va_loss, "s--", color="#E76F51", label="Val Loss", linewidth=1.8)
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Cross-Entropy Loss")
    axes[0].set_title(f"CNN Loss ({data.get('backbone', 'CNN')})", fontweight="bold")
    axes[0].grid(alpha=0.3, linestyle="--")
    axes[0].legend(frameon=False)

    axes[1].plot(epochs, va_f1, "o-", color="#2A9D8F", label="Val Macro-F1", linewidth=1.8)
    axes[1].plot(epochs, va_acc, "s--", color="#457B9D", label="Val Accuracy", linewidth=1.8)
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Score (%)")
    axes[1].set_ylim(0, 105)
    axes[1].set_title("Validation Macro-F1 & Accuracy", fontweight="bold")
    axes[1].grid(alpha=0.3, linestyle="--")
    axes[1].legend(frameon=False)

    for ax in axes:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.set_xticks(epochs)

    fig.tight_layout()
    fig.savefig(results_dir / "training_curves.png", bbox_inches="tight")
    plt.close(fig)


def save_error_examples(res: dict[str, Any], results_dir: Path, max_examples: int = 6) -> list[dict[str, Any]]:
    """Save a grid of misclassified CNN test CT slices for qualitative error analysis."""
    y_true = res["y_true"]
    y_pred = res["y_pred"]
    probs = res["probs"]
    test_df = res["test_df"]

    wrong_idx = np.where(y_true != y_pred)[0]
    cases: list[dict[str, Any]] = []
    if len(wrong_idx) == 0:
        # Still record empty cases cleanly
        save_json({"total_errors": 0, "examples": []}, results_dir / "error_cases.json")
        return cases

    # Prioritize highest-confidence mistakes across distinct true->pred pairs
    confs = probs[wrong_idx, y_pred[wrong_idx]]
    order = wrong_idx[np.argsort(-confs)]

    seen_pairs: set[tuple[int, int]] = set()
    chosen: list[int] = []
    for idx in order:
        pair = (int(y_true[idx]), int(y_pred[idx]))
        if pair not in seen_pairs:
            chosen.append(int(idx))
            seen_pairs.add(pair)
        if len(chosen) >= max_examples:
            break
    if len(chosen) < max_examples:
        for idx in order:
            if int(idx) not in chosen:
                chosen.append(int(idx))
            if len(chosen) >= max_examples:
                break

    cols = min(3, len(chosen))
    rows = int(np.ceil(len(chosen) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2.9, rows * 3.0), dpi=180)
    axes_arr = np.atleast_1d(axes).ravel()

    for ax_i, idx in enumerate(chosen):
        row = test_df.iloc[idx]
        t_lbl = CLASS_NAMES[int(y_true[idx])]
        p_lbl = CLASS_NAMES[int(y_pred[idx])]
        p_conf = float(probs[idx, int(y_pred[idx])])
        t_conf = float(probs[idx, int(y_true[idx])])

        with Image.open(row["path"]) as im:
            gray = np.asarray(im.convert("L"))
        axes_arr[ax_i].imshow(gray, cmap="gray")
        axes_arr[ax_i].set_title(
            f"True: {t_lbl} ({t_conf*100:.0f}%)\nPred: {p_lbl} ({p_conf*100:.0f}%)",
            fontsize=8.8,
            fontweight="bold",
            color="#B91C1C",
            pad=5,
        )
        axes_arr[ax_i].set_xlabel(Path(row["rel_path"]).name, fontsize=7.0, color="#4B5563")
        axes_arr[ax_i].set_xticks([])
        axes_arr[ax_i].set_yticks([])

        cases.append(
            {
                "rel_path": str(row["rel_path"]),
                "filename": Path(row["rel_path"]).name,
                "true_label": t_lbl,
                "pred_label": p_lbl,
                "pred_confidence": round(p_conf, 4),
                "true_confidence": round(t_conf, 4),
            }
        )

    for ax_i in range(len(chosen), len(axes_arr)):
        axes_arr[ax_i].axis("off")

    fig.suptitle(
        f"Sample Misclassified Test Slices — {res['short_name']} ({len(wrong_idx)} total errors)",
        fontsize=10.5,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    fig.savefig(results_dir / "error_examples.png", bbox_inches="tight")
    plt.close(fig)

    save_json({"total_errors": int(len(wrong_idx)), "examples": cases}, results_dir / "error_cases.json")
    return cases


def save_tables(
    baseline_res: dict[str, Any] | None,
    cnn_res: dict[str, Any] | None,
    results_dir: Path,
) -> None:
    """Export clean CSV tables for comparison and per-class metrics."""
    comp_rows = []
    per_class_rows = []

    for res in (baseline_res, cnn_res):
        if res is None:
            continue
        m = res["test_metrics"]
        comp_rows.append(
            {
                "model": res["model_name"],
                "best_epoch": res["best_epoch"],
                "val_macro_f1": round(res["best_val_macro_f1"], 4),
                "test_accuracy": round(m["accuracy"], 4),
                "test_macro_precision": round(m["macro_precision"], 4),
                "test_macro_recall": round(m["macro_recall"], 4),
                "test_macro_f1": round(m["macro_f1"], 4),
                "test_weighted_f1": round(m["weighted_f1"], 4),
                "test_samples": m["num_samples"],
            }
        )
        for c in CLASS_NAMES:
            pc = m["per_class"][c]
            per_class_rows.append(
                {
                    "model": res["short_name"],
                    "class": c,
                    "precision": round(pc["precision"], 4),
                    "recall": round(pc["recall"], 4),
                    "f1": round(pc["f1"], 4),
                    "support": pc["support"],
                    "tp": pc["tp"],
                    "fp": pc["fp"],
                    "fn": pc["fn"],
                }
            )

    if comp_rows:
        pd.DataFrame(comp_rows).to_csv(results_dir / "model_comparison.csv", index=False)
    if per_class_rows:
        pd.DataFrame(per_class_rows).to_csv(results_dir / "per_class_metrics.csv", index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Baseline & CNN on held-out test split.")
    parser.add_argument("--splits-csv", type=Path, default=PROCESSED_DIR / "splits.csv")
    parser.add_argument("--checkpoints-dir", type=Path, default=CHECKPOINTS_DIR)
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--max-per-class", type=int, default=None)
    parser.add_argument("--no-cache", action="store_true")
    args = parser.parse_args()

    seed_everything(args.seed)
    device = get_device(args.device)
    args.results_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.splits_csv)
    df = maybe_subsample(df, args.max_per_class, args.seed)
    cache_tag = f"subset_{args.max_per_class}" if args.max_per_class else "full"

    baseline_ckpt = args.checkpoints_dir / "best_baseline.pt"
    cnn_ckpt = args.checkpoints_dir / "best_cnn.pt"

    baseline_res = None
    cnn_res = None

    if baseline_ckpt.exists():
        print(f"[EVAL] Evaluating Baseline from {baseline_ckpt} ...")
        baseline_res = evaluate_baseline(
            baseline_ckpt, df, device, cache_tag=cache_tag, use_cache=not args.no_cache
        )
    else:
        print(f"[WARN] Missing baseline checkpoint: {baseline_ckpt}")

    if cnn_ckpt.exists():
        print(f"[EVAL] Evaluating Pretrained CNN from {cnn_ckpt} ...")
        cnn_res = evaluate_cnn(
            cnn_ckpt, df, device, batch_size=args.batch_size, num_workers=args.num_workers
        )
    else:
        print(f"[WARN] Missing CNN checkpoint: {cnn_ckpt}")

    if baseline_res is None and cnn_res is None:
        raise FileNotFoundError("No trained checkpoints found. Run src/train.py first.")

    save_confusion_matrices(baseline_res, cnn_res, args.results_dir)
    if baseline_res and cnn_res:
        save_model_comparison_plot(baseline_res, cnn_res, args.results_dir)
    save_training_curves(args.results_dir)
    save_tables(baseline_res, cnn_res, args.results_dir)

    primary_res = cnn_res if cnn_res is not None else baseline_res
    error_examples = save_error_examples(primary_res, args.results_dir, max_examples=6)

    summary: dict[str, Any] = {
        "class_names": CLASS_NAMES,
        "test_samples": int((df["split"] == "test").sum()),
        "models": {},
        "error_examples_count": len(error_examples),
    }
    for key, res in (("baseline", baseline_res), ("cnn", cnn_res)):
        if res is not None:
            summary["models"][key] = {
                "model_name": res["model_name"],
                "short_name": res["short_name"],
                "best_epoch": res["best_epoch"],
                "best_val_macro_f1": res["best_val_macro_f1"],
                "test_metrics": res["test_metrics"],
            }
    save_json(summary, args.results_dir / "metrics_summary.json")

    print("\n=== Test Evaluation Summary ===")
    for key, res in (("baseline", baseline_res), ("cnn", cnn_res)):
        if res is None:
            continue
        m = res["test_metrics"]
        print(
            f"{res['model_name']:42s} | Acc={m['accuracy']*100:5.2f}% | "
            f"Macro-F1={m['macro_f1']*100:5.2f}% | Weighted-F1={m['weighted_f1']*100:5.2f}%"
        )
        for c in CLASS_NAMES:
            pc = m["per_class"][c]
            print(
                f"    {c:6s}: P={pc['precision']*100:5.1f}%  R={pc['recall']*100:5.1f}%  "
                f"F1={pc['f1']*100:5.1f}%  (n={pc['support']})"
            )
    print(f"[OK] Saved evaluation artifacts to {args.results_dir}")


if __name__ == "__main__":
    main()
