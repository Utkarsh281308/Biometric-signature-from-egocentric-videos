# Biometric Signature from Egocentric Videos

This project investigates whether the identity of a wearable camera wearer can be inferred
from egocentric video footage in which no facial information is present. A complete
identification pipeline extracts dense optical flow features from face-anonymised walking
video and classifies the camera wearer using five classical machine learning classifiers.

The central finding is that all five classifiers exceed the 25% four-class chance baseline,
with the best classifier (SVM) achieving **62.86% accuracy** on naturalistic footage,
confirming that egocentric video is not anonymous even when faces are not visible.

### File Structure

```
FInal_Year_Project/
│
├── complete_pipeline.py            # Single entry point — runs the full pipeline
│
├── src/
│   ├── video_preprocessor.py       # Sliding-window clip segmentation
│   ├── gait_feature_extractor.py   # 224-dimensional optical flow feature extraction
│   ├── Env_Noise_Reduction.py      # Three-stage noise reduction pipeline
│   └── GaitVisualizer.py           # Optical flow visualisation tool
│
├── classifiers/
│   ├── gait_classifier.py          # Main classifier orchestrator (Random Forest)
│   ├── SVM.py                      # RBF-kernel Support Vector Machine
│   ├── K_nn_Classifier.py          # K-Nearest Neighbours (k=28)
│   ├── Decision_Tree.py            # Decision Tree (depth=5)
│   └── Logistic_Regression.py      # Logistic Regression (C=0.25)
│
├── scripts/
│   ├── base_feature_importance.py  # Grouped feature importance plot
│   └── make_noise.py               # Before/after noise reduction figure
│
├── resources/
│   ├── raw_videos/                 # Place source clips here before running
│   └── processed_videos/           # Auto-generated 4-second sub-clips
│
├── features/                       # Auto-generated CSV feature files (one per source clip)
├── results/                        # Auto-generated plots and evaluation outputs
├── README.md
└── manual.md
```

---

## Build Instructions

### Requirements

* Python 3.8 or higher
* Tested on Windows 10 and Windows 11
* No special hardware required — all processing runs on CPU

Install all required packages with:

```bash
pip install opencv-python numpy pandas scikit-learn scipy matplotlib seaborn Pillow
```

| Package | Version tested | Purpose |
|---|---|---|
| `opencv-python` | 4.x | Farnebäck optical flow computation |
| `numpy` | 1.23+ | Array operations |
| `pandas` | 1.5+ | Feature CSV handling |
| `scikit-learn` | 1.1+ | Classifiers, cross-validation, scaling |
| `scipy` | 1.9+ | Median filter, DFT |
| `matplotlib` | 3.6+ | Result plots |
| `seaborn` | 0.12+ | Heatmap visualisations |
| `Pillow` | 9.x | GIF generation (optional) |

### Build Steps

1. Clone or download the repository.

2. Install dependencies:
```bash
pip install opencv-python numpy pandas scikit-learn scipy matplotlib seaborn Pillow
```

3. Place manually trimmed walking video segments in `resources/raw_videos/`, named as:
```
subject1_clip1.mp4
subject1_clip2.mp4
...
subject4_clip5.mp4
```
Each file should be approximately 60 seconds of continuous walking at 15 fps.

4. Run the full pipeline:
```bash
python complete_pipeline.py
```

This automatically creates `results/` and `features/` directories if they do not exist,
and runs all five pipeline stages end-to-end.

### Test Steps

To verify the pipeline is working correctly:

1. Run the full pipeline:
```bash
python complete_pipeline.py
```

2. Check that the following output files are created in `results/`:
```
confusion_matrix.png
feature_importance.png
cross_validation_analysis.png
comprehensive_analysis.png
per_subject_accuracy.csv
per_clip_accuracy.csv
ANALYSIS_SUMMARY.md
```

3. Open `results/ANALYSIS_SUMMARY.md` and confirm:
   - All five classifiers report test accuracy above **25%** (the four-class chance baseline)
   - SVM reports approximately **62.86%** test accuracy
   - Random Forest cross-validation mean is approximately **39.76%**

4. To verify the optical flow visualisation works independently:
```bash
python src/GaitVisualizer.py resources/raw_videos/subject1_clip1.mp4
```
A window should open showing the video with red optical flow arrows overlaid.
Press **Q** to quit.
