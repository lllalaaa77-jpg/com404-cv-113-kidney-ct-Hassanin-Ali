# 4-Day Git Commit Plan — COM404-CV113-Hassanein-Ali

This plan distributes meaningful, genuine commits across **4 separate days** (with real development milestones and **no** large data or checkpoint files committed to GitHub).

> **Important:** Make each commit honestly on its day as you verify and push that stage. Verify `git status` before every push to confirm no dataset images (`data/raw/`) or model weights (`checkpoints/*.pt`) are staged.

---

## Day 1 — Repository Setup & Data Preparation Pipeline
**Goal:** Initialize the public repo, add dependency specs, `.gitignore`, download instructions, and the near-duplicate-aware split + leakage audit script.

```bash
git init
git branch -M main
git add .gitignore requirements.txt data/README.md data/download_data.py src/__init__.py src/config.py src/utils.py src/prepare_data.py
git commit -m "feat(data): initialize repo, download helper, and dHash leakage-aware split pipeline"
git remote add origin https://github.com/lllalaaa77-jpg/com404-cv-113-kidney-ct-Hassanin-Ali.git
git push -u origin main
```

**Verify before Day 2:**
- `data/raw/` is ignored in `git status`.
- `python src/prepare_data.py --data-dir "<PATH>"` produces `results/split_audit.json`, `results/class_distribution.png`, and `results/leakage_audit.png`.

---

## Day 2 — Baseline CV Features & Model Training Pipeline
**Goal:** Implement the handcrafted computer vision baseline, pretrained CNN model builder, and reproducible training script; run both models and verify checkpoints locally.

```bash
git add src/features.py src/model.py src/train.py results/split_audit.json results/class_distribution.png results/leakage_audit.png
git commit -m "feat(models): add handcrafted CV baseline, pretrained CNN fine-tuning, and split audit figures"
git push
```

**Verify before Day 3:**
- Run `python src/train.py --model baseline` and `python src/train.py --model cnn`.
- Confirm `checkpoints/best_baseline.pt` and `checkpoints/best_cnn.pt` remain untracked (ignored by `.gitignore`).

---

## Day 3 — Evaluation, Confusion Matrices & Error Analysis
**Goal:** Add full test evaluation (`evaluate.py`), export CSV metrics tables, confusion matrices, comparison bar chart, training curves, and misclassified error examples.

```bash
git add src/evaluate.py results/metrics_summary.json results/model_comparison.csv results/per_class_metrics.csv results/history_baseline.json results/history_cnn.json results/error_cases.json results/*.png
git commit -m "feat(eval): evaluate baseline vs CNN with per-class metrics, confusion matrices, and error analysis"
git push
```

---

## Day 4 — 2-Page Report PDF, README, Notebook & Presentation Readiness
**Goal:** Generate the final 2-page A4 11pt report (`report/report.pdf`), finalize `README.md` with exact reproduction commands and AI disclosure, and add the optional walkthrough notebook and presentation guide.

```bash
git add src/generate_report.py report/report.pdf report/report.html notebooks/COM404_CV113_Walkthrough.ipynb README.md COMMIT_PLAN.md PRESENTATION_GUIDE.md
git commit -m "docs(report): add 2-page A4 report PDF, README with results, walkthrough notebook, and presentation guide"
git push
```

**Final Pre-Submission Checklist:**
- [ ] Repo is **Public** on GitHub under `com404-cv-113-kidney-ct-Hassanin-Ali`.
- [ ] No file in the repo exceeds **50 MB** (no dataset archive, no raw CT images, no `.pt`/`.pth` weights).
- [ ] `report/report.pdf` is **exactly 2 pages, A4, 11pt**.
- [ ] `README.md` shows real results, embedded confusion matrix image, link to `report/report.pdf`, exact fresh-clone commands, and AI tool disclosure.
