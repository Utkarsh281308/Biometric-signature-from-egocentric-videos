import cv2 as cv
import os
import numpy as np
from pathlib import Path

class VideoPreprocessor:
    """
    Preprocesses long egocentric videos into manageable clips.
    Organizes them by subject for easy feature extraction.
    NOW WITH SMART CACHING - skips already processed videos!
    """
    
    def __init__(self, clip_duration=4, overlap=0, min_motion_threshold=0.5):
        """
        Args:
            clip_duration: Duration of each clip in seconds (paper uses 4 sec = 60 frames)
            overlap: Overlap between clips in seconds (0 = no overlap, 2 = 50% overlap)
            min_motion_threshold: Minimum motion to keep clip (filter static scenes)
        """
        self.clip_duration = clip_duration
        self.overlap = overlap
        self.min_motion_threshold = min_motion_threshold
    
    def check_already_processed(self, video_file, output_dir='resources/processed_videos'):
        """
        Check if this video has already been processed.
        
        Returns:
            bool: True if already processed, False otherwise
        """
        video_stem = video_file.stem  # e.g., "subject1_clip1"
        subject_id = self._extract_subject_id(video_file.name)
        
        # Check if subject directory exists and has clips
        subject_dir = Path(output_dir) / subject_id
        
        if subject_dir.exists():
            clips = list(subject_dir.glob('*.mp4'))
            if len(clips) > 0:
                return True
        
        return False
    
    def organize_videos(self, input_dir='resources/raw_videos', output_dir='resources/processed_videos'):
        """
        Organize and split all videos in input directory.
        SMART: Skips already processed videos!
        
        Expected structure:
            raw_videos/
                subject1_clip1.mp4   ← 5 clips per subject
                subject1_clip2.mp4
                subject1_clip3.mp4
                subject1_clip4.mp4
                subject1_clip5.mp4
                subject2_clip1.mp4
                ...
        
        Output structure:
            processed_videos/
                person_subject1_clip1/
                    person_subject1_clip1_clip_0000.mp4
                    person_subject1_clip1_clip_0001.mp4
                    ...
                person_subject2_clip1/
                    ...
        """
        input_path = Path(input_dir)
        output_path = Path(output_dir)
        output_path.mkdir(exist_ok=True)
        
        # Find all video files
        video_files = list(input_path.glob('*.mp4')) + \
                     list(input_path.glob('*.avi')) + \
                     list(input_path.glob('*.mov'))
        
        if not video_files:
            print(f"No video files found in {input_dir}")
            return
        
        # Check which ones are already processed
        to_process = []
        already_done = []
        
        for video_file in video_files:
            if self.check_already_processed(video_file, output_dir):
                already_done.append(video_file)
            else:
                to_process.append(video_file)
        
        # Print status
        print("="*70)
        print("SMART CACHING: VIDEO PROCESSING STATUS")
        print("="*70 + "\n")
        
        print(f"✓ Already processed: {len(already_done)} videos")
        for vid in already_done:
            print(f"  - {vid.name}")
        
        print(f"\n⚡ Need to process: {len(to_process)} videos")
        for vid in to_process:
            print(f"  - {vid.name}")
        
        if not to_process:
            print("\n✓ All videos already processed! Skipping to next step.")
            return
        
        # Process only new videos
        print("\n" + "="*70)
        print(f"PROCESSING {len(to_process)} NEW VIDEOS")
        print("="*70 + "\n")
        
        for video_file in to_process:
            # Extract subject ID from filename
            # For "subject1_clip1.mp4" -> "person_subject1_clip1"
            video_stem = video_file.stem
            subject_id = f"person_{video_stem}"
            
            # Create subject directory
            subject_dir = output_path / subject_id
            subject_dir.mkdir(exist_ok=True)
            
            print(f"\nProcessing: {video_file.name}")
            print(f"Subject ID: {subject_id}")
            
            # Split video into clips
            self.split_video(
                str(video_file),
                str(subject_dir),
                subject_id
            )
        
        # Generate summary
        self._print_summary(output_path)
    
    def split_video(self, video_path, output_dir, subject_id):
        """
        Split a single video into clips.
        """
        cap = cv.VideoCapture(video_path)
        
        if not cap.isOpened():
            print(f"ERROR: Could not open {video_path}")
            return
        
        fps = cap.get(cv.CAP_PROP_FPS)
        total_frames = int(cap.get(cv.CAP_PROP_FRAME_COUNT))
        
        if fps <= 0:
            fps = 30.0
        
        # Calculate frames per clip
        frames_per_clip = int(self.clip_duration * fps)
        frames_overlap = int(self.overlap * fps)
        frames_step = frames_per_clip - frames_overlap
        
        print(f"  FPS: {fps:.2f}")
        print(f"  Total duration: {total_frames/fps/60:.2f} minutes")
        print(f"  Frames per clip: {frames_per_clip}")
        print(f"  Clip step: {frames_step} frames")
        
        clip_count = 0
        valid_clips = 0
        frame_buffer = []
        frame_idx = 0
        
        # For motion detection
        prev_gray = None
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            frame_buffer.append(frame)
            
            # Motion detection (to filter static clips)
            if prev_gray is not None and len(frame_buffer) == frames_per_clip:
                motion_score = self._compute_motion_score(frame_buffer)
                
                if motion_score >= self.min_motion_threshold:
                    # Save this clip
                    clip_filename = f"{subject_id}_clip_{valid_clips:04d}.mp4"
                    clip_path = os.path.join(output_dir, clip_filename)
                    
                    self._save_clip(frame_buffer, clip_path, fps)
                    valid_clips += 1
                else:
                    print(f"  Skipped clip {clip_count} (low motion: {motion_score:.2f})")
                
                # Slide window
                frame_buffer = frame_buffer[frames_step:]
                clip_count += 1
            
            # Update for motion detection
            gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
            prev_gray = gray
            frame_idx += 1
        
        cap.release()
        
        print(f"  ✓ Created {valid_clips} clips (rejected {clip_count - valid_clips} low-motion clips)")
    
    def _compute_motion_score(self, frames):
        """
        Compute motion score for a clip to filter out static scenes.
        Returns average optical flow magnitude.
        """
        if len(frames) < 2:
            return 0.0
        
        motion_scores = []
        
        # Sample every 5th frame to speed up
        for i in range(0, len(frames)-1, 5):
            gray1 = cv.cvtColor(frames[i], cv.COLOR_BGR2GRAY)
            gray2 = cv.cvtColor(frames[i+1], cv.COLOR_BGR2GRAY)
            
            flow = cv.calcOpticalFlowFarneback(
                gray1, gray2, None,
                pyr_scale=0.5, levels=2, winsize=15,
                iterations=2, poly_n=5, poly_sigma=1.2, flags=0
            )
            
            magnitude = np.sqrt(flow[..., 0]**2 + flow[..., 1]**2)
            motion_scores.append(np.mean(magnitude))
        
        return np.mean(motion_scores) if motion_scores else 0.0
    
    def _save_clip(self, frames, output_path, fps):
        """Save a clip to file."""
        if not frames:
            return
        
        height, width = frames[0].shape[:2]
        
        fourcc = cv.VideoWriter_fourcc(*'mp4v')
        out = cv.VideoWriter(output_path, fourcc, fps, (width, height))
        
        for frame in frames:
            out.write(frame)
        
        out.release()
    
    def _extract_subject_id(self, filename):
        """
        Extract subject ID from filename.
        Handles: subject1_clip1.mp4, subject2_clip3.mp4, etc.
        """
        # Remove extension
        name = os.path.splitext(filename)[0]
        
        # For "subject1_clip1" format, return as-is
        # For "subject1_video2" format, return first part
        if '_' in name:
            return name.split('_')[0]
        else:
            return f"person_{name}"
    
    def _print_summary(self, output_dir):
        """Print summary of processed data."""
        output_path = Path(output_dir)
        
        print("\n" + "="*70)
        print("PROCESSING SUMMARY")
        print("="*70)
        
        subjects = [d for d in output_path.iterdir() if d.is_dir()]
        
        total_clips = 0
        for subject_dir in subjects:
            clips = list(subject_dir.glob('*.mp4'))
            total_clips += len(clips)
            print(f"{subject_dir.name}: {len(clips)} clips")
        
        print(f"\nTotal subjects: {len(subjects)}")
        print(f"Total clips: {total_clips}")
        if len(subjects) > 0:
            print(f"Average clips per subject: {total_clips/len(subjects):.1f}")
        print("="*70)


def quick_process_single_video(video_path, subject_name, output_dir='resources/processed_videos'):
    """
    Quick function to process a single video.
    Useful for testing or processing one video at a time.
    
    Args:
        video_path: Path to your video (e.g., 'subject1_clip1.mp4')
        subject_name: ID for this subject (e.g., 'subject1_clip1')
        output_dir: Where to save clips
    """
    print(f"Processing single video: {video_path}")
    print(f"Subject: {subject_name}")
    
    # Create output directory
    output_path = Path(output_dir) / subject_name
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Process
    preprocessor = VideoPreprocessor(
        clip_duration=4,      # 4-second clips (as per paper)
        overlap=2,            # 2-second overlap (gives more clips)
        min_motion_threshold=0.5  # Filter static scenes
    )
    
    preprocessor.split_video(video_path, str(output_path), subject_name)
    
    print(f"\n✓ Done! Clips saved to: {output_path}")


if __name__ == "__main__":
    # Batch process all videos with smart caching
    preprocessor = VideoPreprocessor(clip_duration=4, overlap=2)
    preprocessor.organize_videos(input_dir='resources/raw_videos', output_dir='resources/processed_videos')