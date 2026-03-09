"""
Complete Pipeline: Raw Videos → Clips → Features → Classification → Results

This script runs the entire analysis pipeline for your dissertation.
Just point it at your raw videos and let it run!
"""

import os
import sys
from pathlib import Path
import shutil

# Make src and classifiers importable from project root
sys.path.insert(0, str(Path(__file__).parent))

def print_step(step_num, title):
    """Print formatted step header."""
    print("\n" + "="*70)
    print(f"STEP {step_num}: {title}")
    print("="*70 + "\n")

def check_requirements():
    """Check if required packages are installed."""
    required = ['cv2', 'numpy', 'pandas', 'sklearn', 'matplotlib', 'seaborn', 'scipy']
    missing = []

    for package in required:
        try:
            __import__(package)
        except ImportError:
            missing.append(package)

    if missing:
        print("ERROR: Missing required packages:")
        for pkg in missing:
            print(f"  - {pkg}")
        print("\nInstall them with:")
        print(f"  pip install {' '.join(missing)}")
        return False
    return True

def setup_directories():
    """Create necessary directories."""
    dirs = [
        'resources/raw_videos',
        'resources/processed_videos',
        'features',
        'results'
    ]
    for d in dirs:
        Path(d).mkdir(parents=True, exist_ok=True)
    return dirs

def run_complete_pipeline():
    """
    Run the complete pipeline from start to finish.
    """
    print("""
    ╔═══════════════════════════════════════════════════════════════════╗
    ║                                                                   ║
    ║          EGOCENTRIC VIDEO GAIT ANALYSIS PIPELINE                 ║
    ║          Dissertation Project: Biometric Signatures              ║
    ║                                                                   ║
    ╚═══════════════════════════════════════════════════════════════════╝
    """)

    # Check requirements
    if not check_requirements():
        return

    # Setup
    print_step(0, "SETUP")
    dirs = setup_directories()
    print("✓ Directories created:")
    for d in dirs:
        print(f"  - {d}/")

    # Step 1: Check raw videos
    print_step(1, "CHECK RAW VIDEOS")
    raw_video_dir = Path('resources/raw_videos')
    raw_videos = list(raw_video_dir.glob('*.mp4')) + \
                 list(raw_video_dir.glob('*.avi')) + \
                 list(raw_video_dir.glob('*.mov'))

    if not raw_videos:
        print("⚠ No videos found in 'resources/raw_videos/' folder!")
        print("\nPlease:")
        print("1. Copy your videos into resources/raw_videos/")
        print("2. Name them: subject1.mp4, subject2.mp4, subject3.mp4, subject4.mp4")
        print("   (or subject1_day1.mp4, etc.)")
        print("\nThen run this script again.")
        return

    print(f"✓ Found {len(raw_videos)} videos:")
    for vid in raw_videos:
        print(f"  - {vid.name}")

    # Step 2: Preprocess videos
    print_step(2, "SPLIT VIDEOS INTO CLIPS")
    print("This will take a while...")
    print("Processing...")

    from src.video_preprocessor import VideoPreprocessor
    preprocessor = VideoPreprocessor(
        clip_duration=4,
        overlap=2,  # 50% overlap gives more data
        min_motion_threshold=0.5
    )

    preprocessor.organize_videos(
        input_dir='resources/raw_videos',
        output_dir='resources/processed_videos'
    )

    # Step 3: Extract features
    print_step(3, "EXTRACT GAIT FEATURES")

    from src.gait_feature_extractor import GaitFeatureExtractor

    # Process all clips
    subjects = [d for d in Path('resources/processed_videos').iterdir() if d.is_dir()]

    for subject_dir in subjects:
        print(f"\nProcessing {subject_dir.name}...")
        clips = list(subject_dir.glob('*.mp4'))

        print(f"  Found {len(clips)} clips")

        # Process first N clips (to speed up for testing, remove limit for final run)
        # Remove [:20] to process all clips
        for i, clip_path in enumerate(clips[:20], 1):
            print(f"  [{i}/{min(20, len(clips))}] {clip_path.name}...", end='')

            try:
                extractor = GaitFeatureExtractor(str(clip_path))
                features = extractor.process_video(output_dir='features')

                # Rename feature file to include subject ID
                old_name = clip_path.stem + '_gait_features.csv'
                new_name = f"{subject_dir.name}_{clip_path.stem}_gait_features.csv"

                old_path = Path('features') / old_name
                new_path = Path('features') / new_name

                if old_path.exists():
                    shutil.move(str(old_path), str(new_path))

                print(" ✓")
            except Exception as e:
                print(f" ✗ Error: {e}")

    # Step 4: Train and evaluate
    print_step(4, "TRAIN CLASSIFIER")

    from classifiers.gait_classifier import run_closed_set_experiment

    try:
        classifier, accuracy = run_closed_set_experiment(feature_dir='features')

        # Move results to results folder
        result_files = ['confusion_matrix.png', 'feature_importance.png']
        for fname in result_files:
            if os.path.exists(fname):
                shutil.move(fname, f'results/{fname}')

    except Exception as e:
        print(f"Error in classification: {e}")
        return

    # Step 5: Summary
    print_step(5, "PIPELINE COMPLETE!")

    print(f"""
    ╔═══════════════════════════════════════════════════════════════════╗
    ║                         RESULTS SUMMARY                           ║
    ╠═══════════════════════════════════════════════════════════════════╣
    ║                                                                   ║
    ║  Classification Accuracy: {accuracy*100:>5.2f}%                   ║
    ║                                                                   ║
    ╚═══════════════════════════════════════════════════════════════════╝

    Results are in:
       - results/confusion_matrix.png
       - results/feature_importance.png
       - features/*.csv (raw feature data)

    For your dissertation:
       1. Include the confusion matrix
       2. Discuss feature importance
       3. Compare with paper's 92.5%
       4. Explain why differences exist (dataset, implementation)

    Next steps:
       - Run with different optical flow resolutions (sparse flow experiment)
       - Test privacy mitigation (add noise, reduce resolution)
       - Create visualizations for your dissertation
    """)

# Quick test with single video
def quick_test(video_path='2nd.mp4', subject_name='subject2'):
    """
    Quick test on a single video to verify everything works.
    Use this before running the full pipeline!
    """
    print("="*70)
    print("QUICK TEST MODE")
    print("="*70)

    # 1. Process video
    print("\n[1/3] Splitting video into clips...")
    from src.video_preprocessor import quick_process_single_video
    quick_process_single_video(video_path, subject_name, 'resources/processed_videos')

    # 2. Extract features from first clip
    print("\n[2/3] Extracting features from first clip...")
    from src.gait_feature_extractor import GaitFeatureExtractor

    clips = list(Path('resources/processed_videos').glob('**/*.mp4'))
    if clips:
        extractor = GaitFeatureExtractor(str(clips[0]))
        features = extractor.process_video(output_dir='features')
        print(f"✓ Extracted {len(features)} feature vectors")

    # 3. Summary
    print("\n[3/3] Test complete!")
    print("\nIf you see features extracted successfully, you're ready!")
    print("Run the full pipeline with: run_complete_pipeline()")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == '--test':
        quick_test()
    else:
        run_complete_pipeline()
