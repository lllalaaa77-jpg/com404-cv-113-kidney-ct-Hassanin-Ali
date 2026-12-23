"""Generate the 2-page A4 (11pt) technical report PDF from real experiment artifacts.

Uses headless Google Chrome or Microsoft Edge (no LaTeX installation required) to
render a precision-typeset HTML/CSS report into ``report/report.pdf``.
"""

from __future__ import annotations

import argparse
import html
import subprocess
from pathlib import Path
from typing import Any

from config import CLASS_NAMES, PROJECT_META, REPORT_DIR, RESULTS_DIR
from utils import load_json

BROWSER_CANDIDATES = [
    Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
    Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
    Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"),
    Path("/usr/bin/google-chrome"),
    Path("/usr/bin/chromium"),
    Path("/usr/bin/chromium-browser"),
]


def find_browser() -> Path | None:
    """Locate a Chromium-based browser executable for headless PDF printing."""
    for p in BROWSER_CANDIDATES:
        if p.exists():
            return p
    return None


def _fmt_pct(val: float | None) -> str:
    return f"{val * 100:.2f}%" if val is not None else "Pending"


def _fmt_num(val: int | None) -> str:
    return f"{val:,}" if val is not None else "Pending"


def build_report_html(
    results_dir: Path,
    github_url: str,
) -> str:
    """Assemble strictly formatted 2-page A4 11pt HTML from results JSON/PNGs."""
    audit_path = results_dir / "split_audit.json"
    metrics_path = results_dir / "metrics_summary.json"
    hist_cnn_path = results_dir / "history_cnn.json"
    hist_base_path = results_dir / "history_baseline.json"
    errors_path = results_dir / "error_cases.json"

    audit: dict[str, Any] | None = load_json(audit_path) if audit_path.exists() else None
    metrics: dict[str, Any] | None = load_json(metrics_path) if metrics_path.exists() else None
    hist_cnn: dict[str, Any] | None = load_json(hist_cnn_path) if hist_cnn_path.exists() else None
    hist_base: dict[str, Any] | None = load_json(hist_base_path) if hist_base_path.exists() else None
    errors: dict[str, Any] | None = load_json(errors_path) if errors_path.exists() else None

    # Data section values
    if audit:
        total_imgs = _fmt_num(audit["total_images"])
        cc = audit["class_counts"]
        class_line = (
            f"Normal {cc['Normal']:,}, Cyst {cc['Cyst']:,}, "
            f"Tumor {cc['Tumor']:,}, Stone {cc['Stone']:,}"
        )
        st = audit["split_totals"]
        split_line = f"{st['train']:,} train / {st['val']:,} val / {st['test']:,} test"
        top_res = next(iter(audit.get("top_resolutions", {"varies": 0}).keys()), "varies")
        nd = audit["near_duplicate_stats"]
        ln = audit["leakage_naive_random_split"]
        lg = audit["leakage_group_split"]
        dhash_thr = nd["dhash_threshold_bits"]
        dup_summary = (
            f"SHA-256 found {nd['exact_duplicate_groups']:,} exact-duplicate groups "
            f"({nd['exact_duplicate_extra_images']:,} extra copies). "
            f"64-bit dHash (Hamming &le; {dhash_thr}) linked {nd['near_duplicate_pairs']:,} near-duplicate pairs "
            f"({nd['images_with_near_duplicate_pct']:.1f}% of slices had &ge;1 near-duplicate). "
            f"In a naive random split, {ln['near_dup_test_in_train_pct']:.1f}% of test slices matched a train slice "
            f"(exact: {ln['exact_dup_test_in_train_pct']:.1f}%); cluster-grouped splitting reduced cross-split matches "
            f"to {lg['near_dup_test_in_train_pct']:.1f}% (exact: {lg['exact_dup_test_in_train_pct']:.1f}%)."
        )
    else:
        total_imgs = "12,446 (expected)"
        class_line = "Normal 5,077, Cyst 3,709, Tumor 2,283, Stone 1,377 (Kaggle metadata)"
        split_line = "Pending execution of prepare_data.py (70% / 15% / 15%)"
        top_res = "512x512 (typical)"
        dup_summary = (
            "Pending execution of prepare_data.py to measure exact (SHA-256) and "
            "near-duplicate (64-bit dHash) slice leakage between train and test splits."
        )

    # Hyperparameters
    if hist_cnn:
        hp = hist_cnn["hyperparams"]
        cnn_backbone = hp["backbone"]
        cnn_spec = (
            f"<code>{html.escape(cnn_backbone)}</code> (ImageNet weights), 224&times;224 RGB, "
            f"AdamW (backbone LR={hp['backbone_lr']}, head LR={hp['head_lr']}, WD={hp['weight_decay']}), "
            f"CosineAnnealingLR, bs={hp['batch_size']}, {hp['epochs']} epochs "
            f"({hp['freeze_epochs']} frozen-head warmup), class-weighted CE "
            f"(label smoothing={hp['label_smoothing']}), dropout={hp['dropout']}, seed={hp['seed']}."
        )
    else:
        cnn_backbone = "resnet18"
        cnn_spec = (
            "<code>resnet18</code> (ImageNet weights), 224&times;224 RGB, "
            "AdamW (backbone LR=1e-4, head LR=5e-4, WD=1e-4), CosineAnnealingLR, "
            "bs=32, 8 epochs (1 warmup), class-weighted CE (smoothing=0.05), seed=42."
        )

    if hist_base:
        bhp = hist_base["hyperparams"]
        base_dim = hist_base["feature_dim"]
        base_spec = (
            f"{base_dim}-dim CV features ({bhp['img_size']}&times;{bhp['img_size']} gray) + "
            f"train-fit z-score + linear softmax, AdamW (LR={bhp['lr']}, WD={bhp['weight_decay']}), "
            f"{bhp['epochs']} epochs."
        )
    else:
        base_spec = (
            "231-dim handcrafted CV features (128&times;128 gray) + train-fit z-score + "
            "linear softmax, AdamW (LR=1e-2, WD=1e-4), 40 epochs."
        )

    # Results table
    b_data = metrics["models"].get("baseline") if metrics else None
    c_data = metrics["models"].get("cnn") if metrics else None

    def model_row(data: dict[str, Any] | None, fallback_label: str) -> str:
        if not data:
            return (
                f"<tr><td>{fallback_label}</td><td>&mdash;</td><td>&mdash;</td>"
                f"<td>&mdash;</td><td>&mdash;</td><td>&mdash;</td><td>&mdash;</td></tr>"
            )
        m = data["test_metrics"]
        pc = m["per_class"]
        return (
            f"<tr>"
            f"<td><strong>{html.escape(data['short_name'])}</strong></td>"
            f"<td><strong>{_fmt_pct(m['accuracy'])}</strong></td>"
            f"<td><strong>{_fmt_pct(m['macro_f1'])}</strong></td>"
            f"<td>{pc['Cyst']['f1']*100:.1f}%</td>"
            f"<td>{pc['Normal']['f1']*100:.1f}%</td>"
            f"<td>{pc['Stone']['f1']*100:.1f}%</td>"
            f"<td>{pc['Tumor']['f1']*100:.1f}%</td>"
            f"</tr>"
        )

    cm_comp_path = results_dir / "confusion_matrix_comparison.png"
    cm_cnn_path = results_dir / "confusion_matrix_cnn.png"
    err_img_path = results_dir / "error_examples.png"

    if cm_comp_path.exists():
        fig_src = cm_comp_path.resolve().as_uri()
        fig_html = (
            f'<div class="fig-wrap">'
            f'<img src="{fig_src}" alt="Confusion Matrix Comparison" class="fig-cm" />'
            f'<div class="caption"><strong>Figure 1.</strong> Held-out test confusion matrices (counts and row-normalized recall) '
            f'comparing the handcrafted-feature baseline and fine-tuned {html.escape(cnn_backbone)}.</div>'
            f'</div>'
        )
    elif cm_cnn_path.exists():
        fig_src = cm_cnn_path.resolve().as_uri()
        fig_html = (
            f'<div class="fig-wrap">'
            f'<img src="{fig_src}" alt="CNN Confusion Matrix" class="fig-cm-single" />'
            f'<div class="caption"><strong>Figure 1.</strong> Held-out test confusion matrix for fine-tuned {html.escape(cnn_backbone)}.</div>'
            f'</div>'
        )
    else:
        fig_html = (
            '<div class="fig-placeholder">'
            'Confusion matrix figure pending execution of <code>python src/evaluate.py</code>.'
            '</div>'
        )

    # Dynamic Analysis bullets from real metrics & errors
    if b_data and c_data:
        bm = b_data["test_metrics"]
        cm_m = c_data["test_metrics"]
        acc_gain = (cm_m["accuracy"] - bm["accuracy"]) * 100.0
        f1_gain = (cm_m["macro_f1"] - bm["macro_f1"]) * 100.0
        best_cls = max(CLASS_NAMES, key=lambda c: cm_m["per_class"][c]["f1"])
        worst_cls = min(CLASS_NAMES, key=lambda c: cm_m["per_class"][c]["f1"])
        best_f1 = cm_m["per_class"][best_cls]["f1"] * 100.0
        worst_f1 = cm_m["per_class"][worst_cls]["f1"] * 100.0
        stone_f1_b = bm["per_class"]["Stone"]["f1"] * 100.0
        stone_f1_c = cm_m["per_class"]["Stone"]["f1"] * 100.0
        total_err = errors["total_errors"] if errors else 0
        verb = "outperformed" if f1_gain >= 0 else "trailed"
        analysis_strength = (
            f"Fine-tuning <code>{html.escape(cnn_backbone)}</code> {verb} the linear CV baseline by "
            f"<strong>{acc_gain:+.2f} pp</strong> in Accuracy and <strong>{f1_gain:+.2f} pp</strong> in macro-F1 "
            f"on the {cm_m['num_samples']:,}-slice held-out test set. Strongest class: "
            f"<strong>{best_cls}</strong> (F1 {best_f1:.1f}%); hardest class: "
            f"<strong>{worst_cls}</strong> (F1 {worst_f1:.1f}%). Minority class <em>Stone</em> improved from "
            f"{stone_f1_b:.1f}% to {stone_f1_c:.1f}% F1."
        )
        if errors and errors.get("examples"):
            exs = errors["examples"][:2]
            ex_texts = [
                f"<code>{html.escape(e['filename'])}</code> (true <strong>{e['true_label']}</strong>, "
                f"predicted <strong>{e['pred_label']}</strong> at {e['pred_confidence']*100:.0f}% confidence)"
                for e in exs
            ]
            err_sentence = (
                f"Across {total_err} total test error(s), representative failure cases include: "
                + "; ".join(ex_texts)
                + ". Such confusions typically occur on low-contrast or small-lesion slices where focal tissue "
                "resembles normal parenchyma or adjacent organ boundaries."
            )
        else:
            err_sentence = (
                f"The model produced {total_err} test error(s); near-zero error rates on anonymized 2D slices "
                "should still be interpreted cautiously given possible unlinked same-patient anatomy across non-adjacent slices."
            )
    else:
        analysis_strength = (
            "Pending execution of training and evaluation scripts to populate verified baseline vs. CNN "
            "gains, strongest/weakest classes, and minority-class Stone recall."
        )
        err_sentence = (
            "Two concrete misclassified test slices will be inserted automatically after running "
            "<code>python src/evaluate.py</code> and regenerating this report."
        )

    if err_img_path.exists():
        err_fig_html = (
            f'<div class="fig-wrap compact">'
            f'<img src="{err_img_path.resolve().as_uri()}" alt="Misclassified Examples" class="fig-err" />'
            f'<div class="caption"><strong>Figure 2.</strong> Sample misclassified test slices from '
            f'{html.escape(cnn_backbone)} (highest-confidence errors across distinct class pairs).</div>'
            f'</div>'
        )
    else:
        err_fig_html = ""

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>COM404 CV-113 Report — Hassanein Ali</title>
<style>
  @page {{
    size: A4;
    margin: 9mm 11mm 9mm 11mm;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    font-family: "Segoe UI", Arial, Helvetica, sans-serif;
    font-size: 11pt;
    line-height: 1.22;
    color: #1A202C;
    margin: 0;
    padding: 0;
  }}
  .header {{
    border-bottom: 2px solid #1D3557;
    padding-bottom: 4px;
    margin-bottom: 5px;
  }}
  .eyebrow {{
    font-size: 8pt;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: #457B9D;
    font-weight: 700;
    margin-bottom: 1px;
  }}
  h1 {{
    font-size: 14.5pt;
    color: #0F172A;
    margin: 0 0 2px 0;
    line-height: 1.15;
  }}
  .meta {{
    font-size: 9pt;
    color: #334155;
    line-height: 1.25;
  }}
  .meta a {{
    color: #1D4ED8;
    text-decoration: none;
  }}
  h2 {{
    font-size: 11.2pt;
    color: #1D3557;
    margin: 6px 0 2.5px 0;
    padding-bottom: 1px;
    border-bottom: 1px solid #CBD5E1;
  }}
  p {{
    margin: 0 0 3.5px 0;
    text-align: justify;
  }}
  ul {{
    margin: 1.5px 0 3.5px 0;
    padding-left: 16px;
  }}
  li {{
    margin-bottom: 1.5px;
  }}
  code {{
    font-family: Consolas, "Courier New", monospace;
    font-size: 9pt;
    background: #F1F5F9;
    padding: 0 2px;
    border-radius: 2px;
  }}
  .pipeline-wrap {{
    margin: 2px 0 3px 0;
    text-align: center;
  }}
  table {{
    width: 100%;
    border-collapse: collapse;
    margin: 3px 0 4px 0;
    font-size: 9.5pt;
  }}
  th, td {{
    border: 1px solid #CBD5E1;
    padding: 3px 4px;
    text-align: center;
  }}
  th:first-child, td:first-child {{
    text-align: left;
  }}
  th {{
    background: #1D3557;
    color: #FFFFFF;
    font-weight: 600;
  }}
  tr:nth-child(even) td {{
    background: #F8FAFC;
  }}
  .fig-wrap {{
    text-align: center;
    margin: 2px 0 2px 0;
  }}
  .fig-wrap.compact {{
    margin: 3px 0 4px 0;
  }}
  .fig-cm {{
    width: 90%;
    max-height: 54mm;
    object-fit: contain;
  }}
  .fig-cm-single {{
    width: 52%;
    max-height: 54mm;
    object-fit: contain;
  }}
  .fig-err {{
    width: 84%;
    max-height: 62mm;
    object-fit: contain;
  }}
  .fig-placeholder {{
    border: 1px dashed #94A3B8;
    background: #F8FAFC;
    padding: 10px;
    text-align: center;
    font-size: 9.6pt;
    color: #475569;
    margin: 5px 0;
  }}
  .caption {{
    font-size: 8.4pt;
    color: #475569;
    margin-top: 1px;
    line-height: 1.2;
  }}
  .page-break {{
    page-break-before: always;
  }}
  .ai-note {{
    margin-top: 5px;
    padding: 4.5px 7px;
    border-left: 3px solid #457B9D;
    background: #F8FAFC;
    font-size: 9.2pt;
    color: #334155;
    line-height: 1.25;
  }}
</style>
</head>
<body>

  <!-- PAGE 1 -->
  <div class="header">
    <div class="eyebrow">Al-Farabi University &bull; COM404 Computer Vision &bull; Individual Project Report</div>
    <h1>{html.escape(PROJECT_META["title"])}</h1>
    <div class="meta">
      <strong>Student:</strong> {html.escape(PROJECT_META["student_name"])} ({html.escape(PROJECT_META["study_type"])}) &nbsp;|&nbsp;
      <strong>Code:</strong> {html.escape(PROJECT_META["project_code"])}<br />
      <strong>GitHub:</strong> <a href="{html.escape(github_url)}">{html.escape(github_url)}</a>
    </div>
  </div>

  <h2>1. Problem</h2>
  <p>
    We address four-class classification of axial abdominal CT slices into <em>Normal</em>,
    <em>Cyst</em>, <em>Tumor</em>, and <em>Stone</em>. Because class frequencies are imbalanced
    and adjacent CT slices can be visually near-identical, the task requires high minority-class
    sensitivity (especially for <em>Stone</em> and <em>Tumor</em>) evaluated under a leakage-aware split
    using Accuracy, macro-F1, and per-class confusion analysis.
  </p>

  <h2>2. Data &amp; Leakage Audit</h2>
  <p>
    <strong>Source:</strong> <em>{html.escape(PROJECT_META["dataset_name"])}</em> (Kaggle:
    <code>nazmul0087/ct-kidney-dataset-normal-cyst-tumor-and-stone</code>), {total_imgs} axial CT images
    ({html.escape(class_line)}; dominant resolution {html.escape(top_res)}). Explicit patient IDs are
    absent because DICOM metadata were stripped during anonymization.
  </p>
  <p>
    <strong>Splitting &amp; near-duplicate check:</strong> {dup_summary} Resulting split:
    <strong>{html.escape(split_line)}</strong> (seed=42; every duplicate cluster is confined to one split).
  </p>

  <h2>3. Method</h2>
  <div class="pipeline-wrap">
    <svg viewBox="0 0 740 82" width="100%" height="52" xmlns="http://www.w3.org/2000/svg" font-family="Segoe UI, Arial, sans-serif">
      <defs>
        <marker id="arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
          <path d="M 0 1 L 10 5 L 0 9 z" fill="#457B9D"/>
        </marker>
      </defs>
      <rect x="2" y="10" width="108" height="62" rx="6" fill="#F1F5F9" stroke="#1D3557" stroke-width="1.3"/>
      <text x="56" y="33" font-size="10.5" font-weight="700" text-anchor="middle" fill="#0F172A">1. Raw CT</text>
      <text x="56" y="48" font-size="8.8" text-anchor="middle" fill="#334155">4 classes</text>
      <text x="56" y="61" font-size="8.3" text-anchor="middle" fill="#475569">no patient IDs</text>

      <line x1="110" y1="41" x2="128" y2="41" stroke="#457B9D" stroke-width="1.6" marker-end="url(#arr)"/>

      <rect x="130" y="10" width="124" height="62" rx="6" fill="#E6F4F1" stroke="#2A9D8F" stroke-width="1.3"/>
      <text x="192" y="33" font-size="10.5" font-weight="700" text-anchor="middle" fill="#0F172A">2. Dedup Split</text>
      <text x="192" y="48" font-size="8.8" text-anchor="middle" fill="#334155">SHA-256 + dHash</text>
      <text x="192" y="61" font-size="8.3" text-anchor="middle" fill="#475569">70/15/15 grouped</text>

      <line x1="254" y1="41" x2="272" y2="41" stroke="#457B9D" stroke-width="1.6" marker-end="url(#arr)"/>

      <rect x="274" y="6" width="138" height="31" rx="5" fill="#F8FAFC" stroke="#64748B" stroke-width="1.2"/>
      <text x="343" y="25" font-size="9.5" font-weight="700" text-anchor="middle" fill="#334155">3a. CV Baseline</text>

      <rect x="274" y="45" width="138" height="31" rx="5" fill="#EFF6FF" stroke="#1D3557" stroke-width="1.3"/>
      <text x="343" y="64" font-size="9.5" font-weight="700" text-anchor="middle" fill="#1D3557">3b. Fine-Tuned CNN</text>

      <line x1="412" y1="22" x2="432" y2="35" stroke="#457B9D" stroke-width="1.4" marker-end="url(#arr)"/>
      <line x1="412" y1="60" x2="432" y2="47" stroke="#457B9D" stroke-width="1.4" marker-end="url(#arr)"/>

      <rect x="434" y="10" width="142" height="62" rx="6" fill="#F1F5F9" stroke="#1D3557" stroke-width="1.3"/>
      <text x="505" y="33" font-size="10.5" font-weight="700" text-anchor="middle" fill="#0F172A">4. Train &amp; Select</text>
      <text x="505" y="48" font-size="8.8" text-anchor="middle" fill="#334155">Class-weighted CE</text>
      <text x="505" y="61" font-size="8.3" text-anchor="middle" fill="#475569">Best val macro-F1</text>

      <line x1="576" y1="41" x2="594" y2="41" stroke="#457B9D" stroke-width="1.6" marker-end="url(#arr)"/>

      <rect x="596" y="10" width="140" height="62" rx="6" fill="#FFF7ED" stroke="#E76F51" stroke-width="1.3"/>
      <text x="666" y="33" font-size="10.5" font-weight="700" text-anchor="middle" fill="#0F172A">5. Test Audit</text>
      <text x="666" y="48" font-size="8.8" text-anchor="middle" fill="#334155">Acc, Macro-F1, CM</text>
      <text x="666" y="61" font-size="8.3" text-anchor="middle" fill="#475569">+ error examples</text>
    </svg>
  </div>
  <ul>
    <li><strong>Step 1–2 (Split):</strong> Scan folders, hash slices (SHA-256 exact + 64-bit dHash), cluster via Union-Find, assign each cluster strictly to train/val/test stratified by class.</li>
    <li><strong>Step 3a (Baseline):</strong> {base_spec} Features combine 32-bin intensity histogram, quantiles/bright-pixel ratios (stones), Sobel/Canny edges, Laplacian variance, 4&times;4 grid stats, and 4&times;4&times;8 HOG-like orientations.</li>
    <li><strong>Step 3b (Main Method):</strong> {cnn_spec}</li>
    <li><strong>Step 4 (Augmentation &amp; Selection):</strong> Train-only horizontal flip, &plusmn;10&deg; rotation, &plusmn;5% affine shift/scale, and &plusmn;10% brightness/contrast jitter (no vertical flip). Checkpoints selected strictly by validation macro-F1.</li>
    <li><strong>Step 5 (Evaluation):</strong> Held-out test evaluation reporting Accuracy, macro-F1, per-class Precision/Recall/F1, raw + row-normalized Confusion Matrix, and high-confidence error cases.</li>
  </ul>

  <h2>4. Results (Held-Out Test Set)</h2>
  <table>
    <thead>
      <tr>
        <th>Model</th>
        <th>Accuracy</th>
        <th>Macro-F1</th>
        <th>Cyst F1</th>
        <th>Normal F1</th>
        <th>Stone F1</th>
        <th>Tumor F1</th>
      </tr>
    </thead>
    <tbody>
      {model_row(b_data, "Baseline (CV + Linear)")}
      {model_row(c_data, f"CNN ({cnn_backbone})")}
    </tbody>
  </table>
  {fig_html}

  <!-- PAGE 2 -->
  <div class="page-break"></div>

  <h2>5. Analysis: Successes, Failures &amp; Leakage Impact</h2>
  <p><strong>Strengths vs. Baseline:</strong> {analysis_strength}</p>
  <p><strong>Error Modes (1–2 concrete examples):</strong> {err_sentence}</p>
  {err_fig_html}
  <p>
    <strong>Data leakage impact:</strong> Without explicit patient IDs, a naive random slice split places
    adjacent slices from the same CT scan in both train and test, allowing a CNN to memorize background
    anatomy (ribs, scanner table, body contour) instead of renal pathology. Grouping exact and dHash
    near-duplicates removes direct slice overlap and yields a stricter generalization estimate; however,
    anatomically distant slices of the same patient can still differ by more than 6 dHash bits, so
    reported 2D-slice scores likely remain an optimistic upper bound on true unseen-patient performance.
  </p>

  <h2>6. Limitations &amp; Next Steps</h2>
  <ul>
    <li><strong>Missing patient metadata:</strong> Because DICOM headers and patient IDs were stripped in the public JPEG release, true patient-level grouping is impossible; dHash clustering mitigates but cannot completely eliminate same-patient correlation.</li>
    <li><strong>Lossy 2D representation &amp; no HU calibration:</strong> 8-bit JPEGs discard raw Hounsfield Unit (HU) attenuation values and 3D volumetric context critical for distinguishing subtle stones, complex cysts, and small tumors.</li>
    <li><strong>No spatial explainability or external cohort:</strong> Single-source hospital slices may not generalize across CT vendors, slice thicknesses, or contrast phases.</li>
    <li><strong>Next steps:</strong> (1) Validate on a DICOM dataset with explicit patient IDs and HU windowing (e.g., soft-tissue and bone windows); (2) add Grad-CAM overlays to confirm the CNN attends to renal parenchyma rather than body borders; (3) test k-fold cross-validation and focal loss / temperature scaling for calibrated clinical triage.</li>
  </ul>

  <h2>Reproducibility &amp; Code Map</h2>
  <p>
    Fixed seed (<code>42</code>) across Python, NumPy, and PyTorch. Full pipeline reproduces from a fresh clone via:
    <code>data/download_data.py</code> &rarr; <code>src/prepare_data.py</code> &rarr;
    <code>src/train.py --model baseline</code> &rarr; <code>src/train.py --model cnn</code> &rarr;
    <code>src/evaluate.py</code> &rarr; <code>src/generate_report.py</code>.
    Neither raw dataset files (~1.52 GB) nor checkpoints are committed to Git.
  </p>

  <div class="ai-note">
    <strong>AI Tool Disclosure:</strong> AI coding assistance (Google Antigravity / Gemini) was used to help
    structure the Python pipeline scripts, design the dHash leakage-audit helper, format plots, and draft
    report/README wording. All code execution, dataset handling, experimental verification, and final
    interpretation are reviewed and owned by the student.
  </div>

</body>
</html>
"""


def compile_pdf(html_path: Path, pdf_path: Path) -> bool:
    """Print HTML file to A4 PDF using headless Chrome or Edge."""
    browser = find_browser()
    if browser is None:
        print("[WARN] No Chrome/Edge executable found to compile PDF.")
        return False

    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    url = html_path.resolve().as_uri()
    cmd = [
        str(browser),
        "--headless",
        "--disable-gpu",
        "--no-sandbox",
        "--no-pdf-header-footer",
        f"--print-to-pdf={pdf_path.resolve()}",
        url,
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0 or not pdf_path.exists():
        print(f"[WARN] Browser PDF export returned code {proc.returncode}: {proc.stderr.strip()}")
        return False
    print(f"[OK] Generated report PDF: {pdf_path} ({pdf_path.stat().st_size / 1024:.1f} KB)")
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description="Build 2-page A4 11pt report/report.pdf.")
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument("--report-dir", type=Path, default=REPORT_DIR)
    parser.add_argument(
        "--github-url",
        type=str,
        default=PROJECT_META["github_url"],
    )
    args = parser.parse_args()

    args.report_dir.mkdir(parents=True, exist_ok=True)
    html_content = build_report_html(args.results_dir, args.github_url)
    html_path = args.report_dir / "report.html"
    pdf_path = args.report_dir / "report.pdf"
    html_path.write_text(html_content, encoding="utf-8")
    print(f"[OK] Wrote report HTML: {html_path}")
    compile_pdf(html_path, pdf_path)


if __name__ == "__main__":
    main()
