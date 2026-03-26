# User Manual

This manual describes how to use the egocentric gait identification pipeline,
including running the full experiment, using individual classifiers, and
using the visualisation tools.

---

## 1. Running the Full Pipeline

The simplest way to reproduce all results is to run the single entry-point script:

```bash
python complete_pipeline.py
```

This will:
1. Read source clips from `resources/raw_videos/`
2. Split each clip into overlapping 4-second sub-clips and save to `resources/processed_videos/`
3. Extract 224-dimensional optical flow feature vectors and save CSVs to `features/`
4. Train and evaluate all five classifiers
5. Save all plots and result tables to `results/`

**Smart caching:** if `features/` already contains CSV files, the pipeline skips
preprocessing and goes straight to classification. Delete the `features/` directory
to force a full re-run from scratch.

---

## 2. Running Individual Classifiers

Each classifier can be run independently on the already-extracted features:

```bash
# Random Forest (primary classifier with full analysis)
python classifiers/gait_classifier.py

# Support Vector Machine
python classifiers/SVM.py

# K-Nearest Neighbours
python classifiers/K_nn_Classifier.py

# Decision Tree
python classifiers/Decision_Tree.py

# Logistic Regression
python classifiers/Logistic_Regression.py
```

Each script loads the feature CSVs from `features/`, trains the classifier,
and prints accuracy results to the terminal. The Random Forest classifier
additionally saves cross-validation plots, learning curves, and feature
importance figures to `results/`.

---

## 3. Visualisation Tools

### 3.1 Live Optical Flow Preview

Watch a video with optical flow arrows overlaid in real time:

```bash
python src/GaitVisualizer.py resources/raw_videos/subject1_clip1.mp4
```

| Key | Action |
|---|---|
| SPACE | Pause / resume |
| Q | Quit |

Red arrows show per-pixel motion vectors. The blue arrow at the frame centre
shows the dominant camera translation (global motion).

### 3.2 Before/After Noise Reduction Comparison

Side-by-side window showing raw optical flow (left) vs cleaned optical flow (right):

```bash
python src/GaitVisualizer.py resources/raw_videos/subject1_clip1.mp4 --compare
```

Useful for verifying that the three-stage noise reduction pipeline is working correctly.

### 3.3 Save Gait Phase Images

Save static images of optical flow across four gait phases to `results/`:

```bash
python src/GaitVisualizer.py resources/raw_videos/subject1_clip1.mp4 --save
```

Saves `results/gait_phases_subject1.png`.

### 3.4 Grouped Feature Importance Plot

Generate a bar chart of Random Forest feature importances grouped by base descriptor:

```bash
python scripts/base_feature_importance.py
```

Saves `results/base_feature_importance.png`.

---

## 4. Understanding the Output

### results/ANALYSIS_SUMMARY.md
Auto-generated summary of all key metrics. Check this first after a run.

### results/comprehensive_analysis.png
Four-panel figure showing:
- Per-subject accuracy bar chart
- Per-clip accuracy heat map
- 4×4 confusion matrix
- Test sample distribution

### results/cross_validation_analysis.png
Five-fold cross-validation results showing per-fold accuracy and train-validation gap.
A large gap indicates overfitting due to correlated overlapping sub-clips.

### results/feature_importance.png
Top 20 features ranked by Random Forest mean decrease in impurity.

### results/base_feature_importance.png
Same importances summed by base descriptor (11 descriptors + inter-cycle group),
directly corresponding to the feature table in the dissertation.

### results/per_subject_accuracy.csv
Per-subject accuracy, sample count, and error count in CSV format.

### results/per_clip_accuracy.csv
Per-source-clip accuracy for intra-subject consistency analysis.

---

## 5. Adding New Video Data

To run on different subjects or clips:

1. Place new `.mp4` files in `resources/raw_videos/` following the naming convention:
```
subjectN_clipM.mp4
```
where `N` is the subject number and `M` is the clip number.

2. Delete the `features/` directory to clear cached features:
```bash
# Windows
rmdir /s /q features

# Mac/Linux
rm -rf features/
```

3. Re-run the pipeline:
```bash
python complete_pipeline.py
```

---

## 6. Troubleshooting

| Problem | Solution |
|---|---|
| `FileNotFoundError: results/...` | Create the `results/` folder manually or re-run `complete_pipeline.py` which creates it automatically |
| `Cannot open video` error in GaitVisualizer | Check the video path is correct and the file exists |
| `No feature files found` | Run `complete_pipeline.py` first to generate features, or check `features/` directory |
| Video window too large | The `--compare` mode resizes to 480px width per panel; adjust `target_w` in `GaitVisualizer.py` |
| Slow feature extraction | Normal — optical flow computation is CPU-intensive; allow 5--10 minutes for 20 source clips |
