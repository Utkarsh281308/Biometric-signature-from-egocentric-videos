# Plan

* **Biometric Signature from Egocentric Videos**
* **Utkarsh Agrawal**
* **2837124a**
* **Dr. Tanaya Guha**

Week-by-week plan for the whole project. Updated as the project progressed.

---

## Winter Semester

* **Week 1** *(w/c 22 Sep 2025)*
  First supervisor meeting (25 Sep). Introduced to the dissertation process and project topic. Discussed the general idea of egocentric video and motion-based identity analysis. Team members Gabriel and Nile also present.

* **Week 2** *(w/c 29 Sep 2025)*
  Refined project idea. Began reading research papers on gait recognition and egocentric video, including Hoshen & Peleg (2016) and Thapar et al. (2020). Explored possible datasets.

* **Week 3** *(w/c 6 Oct 2025)*
  Second supervisor meeting (9 Oct). Reviewed project idea and continued literature review. Discussed possible data sources and approaches for representing motion in egocentric video.

* **Week 4** *(w/c 13 Oct 2025)*
  Continued literature review. Investigated egocentric datasets and YouTube vlog-style egocentric videos as a possible data source.

* **Week 5** *(w/c 20 Oct 2025)*
  Third supervisor meeting (23 Oct). Discussed using YouTube vlog channels — rejected due to inconsistent cameras and recording conditions making fair comparison impossible. Tasked with finding a more reliable dataset.

* **Week 6** *(w/c 27 Oct 2025)*
  Searched for open-source egocentric datasets. Found the UT Ego Dataset from the University of Texas (4 subjects, everyday activities, faces blurred).

* **Week 7** *(w/c 3 Nov 2025)*
  Fourth supervisor meeting (6 Nov). Supervisor approved the UT Ego Dataset. Advised to trim videos to walking-only segments for gait analysis. Began manually extracting walking clips from the dataset.

* **Week 8** *(w/c 10 Nov 2025)*
  Fifth supervisor meeting (13 Nov). Prepared sample clips for Subject 1. Discussed the problem of optical flow capturing motion from non-subject objects. Supervisor suggested visualising optical flow with arrows to understand Farnebäck output. Began implementing optical flow visualisation.

* **Week 9** *(w/c 17 Nov 2025)*
  Implemented Farnebäck dense optical flow computation. Built initial optical flow visualiser with red arrow overlays. Investigated noise from independently moving objects and illumination changes.

* **Week 10** *(w/c 24 Nov 2025)*
  Sixth supervisor meeting (27 Nov). Chose Random Forest as the initial primary classifier. Discussed handling unwanted motion using relative motion subtraction. Began designing the three-stage noise reduction pipeline (histogram equalisation, dominant motion subtraction, spatial median filter).

* **Week 11 [PROJECT WEEK]** *(w/c 1 Dec 2025)*
  Implemented the three-stage noise reduction pipeline. Began extracting statistical features from optical flow (mean vx, vy, magnitude, asymmetry, vertical variance). Started designing the 224-dimensional feature vector with intra-cycle and inter-cycle components.

* **Week 12 [PROJECT WEEK]** *(w/c 8 Dec 2025)*
  End-of-semester status report submitted. Communicated progress to supervisor (Meeting 7, 12 Dec). Summarised work completed: dataset prepared, optical flow pipeline implemented, baseline feature extraction in progress.

---

## Winter Break

Continued development during the semester break. Built a baseline Random Forest model using the extracted features. Processed all 20 source clips (4 subjects × 5 clips). Tuned initial hyperparameters and evaluated baseline accuracy.

---

## Spring Semester

* **Week 13** *(w/c 19 Jan 2026)*
  Returned from break. Finalised baseline model. Prepared results to present to supervisor.

* **Week 14** *(w/c 26 Jan 2026)*
  Eighth supervisor meeting (29 Jan). Presented baseline model and preliminary results. Supervisor suggested implementing additional classifiers (SVM, KNN, Decision Tree, Logistic Regression) to compare performance across multiple families of classical machine learning methods.

* **Week 15** *(w/c 2 Feb 2026)*
  Ninth supervisor meeting (5 Feb). Presented initial Random Forest results and all 20 prepared clips. Identified risk of data leakage due to small dataset size. Decided to implement sliding-window segmentation (4s window, 2s stride, 50% overlap) to increase the number of training samples and reduce missing motion patterns.

* **Week 16** *(w/c 9 Feb 2026)*
  Tenth supervisor meeting (12 Feb). Completed full pipeline using all subjects and clips. Discussed multi-class classification issue with Logistic Regression (one-vs-rest strategy confirmed). Refined classifier evaluation and cross-validation protocol.

* **Week 17** *(w/c 16 Feb 2026)*
  Eleventh supervisor meeting (19 Feb). Analysed results across all five classifiers. Discussed subject-level confusion patterns and per-clip accuracy variation. Began dissertation write-up: Introduction, Background, and Analysis chapters.

* **Week 19** *(w/c 2 Mar 2026)*
  Completed Design and Implementation chapters. Added cross-validation analysis, feature importance plots, and per-subject/per-clip evaluation tables. Began Evaluation chapter.

* **Week 20** *(w/c 9 Mar 2026)*
  Completed Evaluation chapter including H1/H2 hypothesis testing, confusion analysis, feature importance analysis, and limitations section. Added grouped feature importance figure and base descriptor importance plot.

* **Week 21** *(w/c 16 Mar 2026)*
  Completed Conclusion chapter. Wrote Abstract and Acknowledgements. Addressed supervisor feedback: added cross-validation detail, feature type definitions in objectives, optical flow visualisation figure, and expanded feature physical interpretation table.

* **Week 22 [TERM ENDS]** *(w/c 23 Mar 2026)*
  Final proofreading and dissertation polishing. Fixed remaining inconsistencies (KNN k value, overlap percentage, citation keys). Added appendices including raw feature importance ranking and optical flow quality comparison figure. Wrote README and user manual.


