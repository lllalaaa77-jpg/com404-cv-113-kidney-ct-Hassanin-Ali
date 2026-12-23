# 5-Minute Presentation Guide — COM404 (CV-113)

**Student:** Hassanein Ali Dawood Salloum Al-Shammari (Morning Study)  
**Title:** Kidney CT Classification: Normal, Cyst, Tumour, Stone  

---

## Timing Breakdown (5 Minutes Total)

### 0:00 – 0:45 | 1. Problem & Dataset
- State the 4-class task: axial kidney CT slices classified into **Cyst**, **Normal**, **Stone**, and **Tumor**.
- Highlight the two main challenges:
  1. **Class imbalance** (Normal is ~41% vs. Stone ~11%).
  2. **Anonymized slices without patient IDs** — adjacent CT slices can leak between train and test.
- Show `results/class_distribution.png`.

### 0:45 – 1:45 | 2. Leakage-Aware Splitting (`src/prepare_data.py`)
- Explain *why* a naive random split is risky for medical CT datasets.
- Walk through the 2-step check:
  - **SHA-256** catches exact duplicate files.
  - **64-bit dHash (Hamming ≤ 6)** links visually near-identical adjacent slices using Union-Find.
- Show `results/leakage_audit.png` and quote the exact naive vs. grouped leakage percentages from `results/split_audit.json`.

### 1:45 – 3:00 | 3. Method: Baseline vs. Pretrained CNN
- **Baseline (`src/features.py` + `src/model.py`):** Interpretable handcrafted CV features (intensity histogram, bright-pixel stone ratios, Sobel/Canny edges, Laplacian variance, 4×4 grid stats, HOG-like orientations) + train-fit z-score + linear softmax.
- **Main Method (`src/model.py` + `src/train.py`):** Fine-tuned pretrained CNN (`ResNet-18` default) with:
  - Medically valid augmentations (horizontal flip, ±10° rotation, ±5% shift/scale, mild brightness/contrast — **no vertical flip**).
  - Class-weighted Cross-Entropy + label smoothing.
  - Frozen-head warmup followed by differential LR AdamW + CosineAnnealingLR.
  - Checkpoint selected by **validation macro-F1** (not accuracy!).

### 3:00 – 4:15 | 4. Results & Error Analysis (`src/evaluate.py`)
- Show `results/model_comparison.png` and `results/confusion_matrix_comparison.png`.
- Compare Accuracy, macro-F1, and **Stone F1** (minority class) between Baseline and CNN.
- Show `results/error_examples.png` and explain 1–2 specific misclassified slices (true label, predicted label, confidence, and visual reason).

### 4:15 – 5:00 | 5. Leakage Impact, Limitations & Next Step
- Be honest: dHash clustering removes exact/near-duplicate slice leakage, *but* distant slices of the same patient can still sit across splits because DICOM patient IDs were stripped.
- Next steps: DICOM dataset with explicit patient IDs + HU windowing + Grad-CAM saliency maps + external validation.

---

## Likely Examiner Questions & Crisp Answers

1. **Why macro-F1 instead of Accuracy?**  
   Because *Normal* is nearly 4× larger than *Stone*; a model that misses stones can still post high accuracy. Macro-F1 weights all four diagnoses equally.
2. **Why no vertical flip in CT augmentation?**  
   Axial CT slices have consistent dorsal-ventral orientation (spine at bottom). Horizontal flip mirrors left/right kidneys validly, whereas vertical flip creates anatomically unrealistic images.
3. **Why not fit feature scaling on the whole dataset?**  
   Fitting z-score mean/std on train+test leaks test distribution statistics into training. In `src/train.py`, the scaler is computed strictly on the training split and saved inside the baseline checkpoint.
4. **Can you guarantee zero patient leakage?**  
   No — the public Kaggle JPEG dataset stripped DICOM patient IDs. We explicitly checked for IDs in filenames, eliminated exact/near-duplicate slice leakage via SHA-256 + dHash clustering, and clearly reported this residual limitation in both the README and report.
5. **How did you use AI tools?**  
   Disclosed transparently in both `README.md` and `report/report.pdf`: used for code scaffolding, pipeline structuring, plotting utilities, and drafting documentation; verified and executed by the student.
