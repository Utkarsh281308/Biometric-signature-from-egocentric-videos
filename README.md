# Biometric Signature from Egocentric Videos

**Level 4 Dissertation Project — University of Glasgow**
**Author:** Utkarsh Agrawal
**Dataset:** UT Ego Dataset (4 subjects, 5 clips each)

---

## Overview

This project investigates whether the identity of a wearable camera wearer can be inferred from egocentric video footage in which no facial information is present. A complete identification pipeline is implemented using dense optical flow features and five classical machine learning classifiers.

The central finding is that all five classifiers exceed the 25% four-class chance baseline, with the best classifier (SVM) achieving **62.86% accuracy** on face-anonymised naturalistic footage — confirming that egocentric video is not anonymous even when faces are not visible.

---

## Project Structure

```
FInal_Year_Project/
│
├── complete_pipeline.py          # Single entry point — runs the full pipeline
│
├── src/
│   ├── video_preprocessor.py     # Sliding-window clip segmentation
│   ├── gait_feature_extractor.py # 224-dimensional optical flow feature extraction
│   ├── Env_Noise_Reduction.py    # Three-stage noise reduction pipeline
│   └── GaitVisualizer.py         # Optical flow visualisation tool
│
├── classifiers/
│   ├── gait_classifier.py        # Main classifier orchestrator
│   ├── SVM.py                    # RBF-kernel Support Vector Machine
│   ├── K_nn_Classifier.py        # K-Nearest Neighbours (k=28)
│   ├── Decision_Tree.py          # Decision Tree (depth=5)
│   ├── Logistic_Regression.py    # Logistic Regression (C=0.25)
│   └── __init__.py
│
├── scripts/
│   ├── base_feature_importance.py  # Grouped feature importance plot
│   └── make_noise.py               # Before/after noise reduction figure
│
├── resources/
│   ├── raw_videos/               # Place source clips here (subject1_clip1.mp4 etc.)
│   └── processed_videos/         # Auto-generated 4-second sub-clips
│
├── features/                     # Auto-generated CSV feature files
├── results/                      # Auto-generated plots and evaluation outputs
└── README.md
```

---

## Requirements

Install all dependencies with:

```bash
pip install opencv-python numpy pandas scikit-learn scipy matplotlib seaborn Pillow
```

| Package | Purpose |
|---|---|
| `opencv-python` | Farnebäck optical flow computation |
| `numpy` | Array operations |
| `pandas` | Feature CSV handling |
| `scikit-learn` | Classifiers, cross-validation, scaling |
| `scipy` | Median filter, DFT |
| `matplotlib` / `seaborn` | Result plots |
| `Pillow` | GIF generation (optional) |

---

## Quick Start

### Step 1 — Add your videos

Place manually trimmed walking segments in `resources/raw_videos/`, named as:

```
subject1_clip1.mp4
subject1_clip2.mp4
...
subject4_clip5.mp4
```

Each file should be approximately 60 seconds of continuous walking at 15 fps.

### Step 2 — Run the full pipeline

```bash
python complete_pipeline.py
```

This runs all five stages automatically:
1. Splits source clips into overlapping 4-second sub-clips (50% overlap)
2. Applies three-stage noise reduction to each frame pair
3. Extracts 224-dimensional optical flow feature vectors
4. Trains and evaluates all five classifiers
5. Saves all result artefacts to `results/`

---

## Pipeline Stages

### 1. Video Preprocessing (`src/video_preprocessor.py`)

Splits each ~60s source clip into overlapping 4-second sub-clips using a sliding window:
- **Window:** 60 frames (4 seconds at 15 fps = 4 gait cycles)
- **Stride:** 30 frames (2 seconds, 50% overlap)
- Sub-clips with insufficient motion are discarded automatically

### 2. Noise Reduction (integrated in `src/gait_feature_extractor.py`)

Three-stage pipeline applied to every consecutive frame pair:
1. **Histogram equalisation** — normalises brightness across frames
2. **Dominant motion subtraction** — suppresses independently moving objects using 80th-percentile threshold
3. **3×3 spatial median filter** — removes residual isolated noise

### 3. Feature Extraction (`src/gait_feature_extractor.py`)

Produces a **224-dimensional feature vector** per 4-second clip:
- 11 per-frame flow descriptors (mean/std/median of vx, vy, magnitude, asymmetry, vertical variance)
- 5 temporal aggregations per descriptor per gait cycle (mean, std, min, max, DFT magnitude)
- 4 gait cycles → 11 × 5 × 4 = **220 intra-cycle features**
- 4 inter-cycle consistency features (std and range of cycle-averaged vx and vy) → **224 total**

### 4. Classification (`classifiers/`)

Five classifiers evaluated under identical conditions:

| Classifier | Key parameters | Test accuracy |
|---|---|---|
| SVM (RBF) | C=1.0, gamma=scale | **62.86%** |
| Logistic Regression | C=0.25, L2, one-vs-rest | 60.00% |
| Random Forest | 50 trees, max_depth=4 | 54.29% |
| Decision Tree | max_depth=5 | 53.65% |
| KNN | k=28, Euclidean | 52.70% |
| Chance baseline | — | 25.00% |

All classifiers use:
- 80/20 stratified train/test split (`random_state=42`)
- `StandardScaler` fitted on training set only
- 5-fold stratified cross-validation for overfitting diagnostics

---

## Output Artefacts

All saved to `results/` automatically:

| File | Contents |
|---|---|
| `confusion_matrix.png` | 4×4 confusion matrix |
| `feature_importance.png` | Top 20 features by RF mean decrease in impurity |
| `base_feature_importance.png` | Importances grouped by base descriptor |
| `cross_validation_analysis.png` | Per-fold train/validation accuracy |
| `learning_curves.png` | Accuracy vs training set size |
| `decision_tree_depth_analysis.png` | Depth sweep bias-variance curve |
| `comprehensive_analysis.png` | Per-subject and per-clip accuracy |
| `per_subject_accuracy.csv` | Per-subject accuracy table |
| `per_clip_accuracy.csv` | Per-clip accuracy table |
| `ANALYSIS_SUMMARY.md` | Auto-generated markdown summary |

---

## Visualisation Tools

### Live optical flow preview

Watch any video with optical flow arrows overlaid in real time:

```bash
python src/GaitVisualizer.py resources/raw_videos/subject1_clip1.mp4
```

Controls: **SPACE** = pause/resume, **Q** = quit

### Before/after noise reduction comparison

Side-by-side window showing raw flow (left) vs cleaned flow (right):

```bash
python src/GaitVisualizer.py resources/raw_videos/subject1_clip1.mp4 --compare
```

### Save gait phase screenshots

```bash
python src/GaitVisualizer.py resources/raw_videos/subject1_clip1.mp4 --save
```

### Grouped feature importance plot

```bash
python scripts/base_feature_importance.py
```

---

## Reproducing Results

The full experiment is reproducible from a clean checkout:

```bash
python complete_pipeline.py
```

All stochastic components (train/test split, Random Forest, cross-validation) use `random_state=42`. Smart caching means if feature CSVs already exist, only the classification stage re-runs.

---

## Dataset

**UT Ego Dataset** — University of Texas at Austin Visual Recognition Group
4 subjects, everyday activities, 15 fps, 320×480px, faces artificially blurred.

Walking segments were manually extracted from the full activity videos (5 clips per subject, ~60s each) and placed in `resources/raw_videos/` before running the pipeline.

---

## Key Results

- All 5 classifiers exceed the 25% four-class chance baseline
- Best accuracy: **SVM 62.86%** (more than double chance)
- Mean accuracy across all classifiers: **56.70%**
- Most discriminative features: vertical flow descriptors (head-bob energy)
- Cross-validated accuracy (Random Forest): **39.76% ± 9.35%**
