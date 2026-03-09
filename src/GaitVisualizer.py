"""
Gait Pattern Visualization Tool
Creates the red arrow visualizations like Figure 1 in the paper.
Shows optical flow during different gait phases.
"""

import cv2 as cv
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrow
import matplotlib.patches as mpatches

class GaitVisualizer:
    """
    Creates visualizations of optical flow during gait phases.
    Replicates the style from the paper's Figure 1.
    """
    
    def __init__(self, video_path):
        self.video_path = video_path
        self.farneback_params = dict(
            pyr_scale=0.5,
            levels=3,
            winsize=15,
            iterations=3,
            poly_n=5,
            poly_sigma=1.2,
            flags=0
        )
    
    def create_gait_phase_visualization(self, output_path='gait_phases.png', 
                                       num_phases=4, frames_per_phase=15):
        """
        Create a visualization showing optical flow across gait phases.
        
        Args:
            output_path: Where to save the visualization
            num_phases: Number of gait phases to show (default 4)
            frames_per_phase: Frames per phase (default 15 = 1 second at 15fps)
        """
        cap = cv.VideoCapture(self.video_path)
        
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open {self.video_path}")
        
        fps = cap.get(cv.CAP_PROP_FPS) or 30.0
        
        # Read initial frame
        ret, old_frame = cap.read()
        if not ret:
            raise RuntimeError("Cannot read video")
        
        old_gray = cv.cvtColor(old_frame, cv.COLOR_BGR2GRAY)
        
        # Storage for phase snapshots
        phase_images = []
        frame_idx = 0
        current_phase = 0
        phase_frame_count = 0
        
        print(f"Extracting gait phases from {self.video_path}...")
        
        while current_phase < num_phases:
            ret, frame = cap.read()
            if not ret:
                break
            
            frame_gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
            
            # Compute optical flow
            flow = cv.calcOpticalFlowFarneback(
                old_gray, frame_gray, None, **self.farneback_params
            )
            
            phase_frame_count += 1
            
            # Capture middle frame of each phase
            if phase_frame_count == frames_per_phase // 2:
                # Draw optical flow on this frame
                flow_vis = self._draw_optical_flow_arrows(frame.copy(), flow)
                phase_images.append(flow_vis)
                print(f"  Captured phase {current_phase + 1}/{num_phases}")
                current_phase += 1
                phase_frame_count = 0
            
            old_gray = frame_gray
            frame_idx += 1
        
        cap.release()
        
        if len(phase_images) < num_phases:
            print(f"Warning: Only captured {len(phase_images)} phases")
        
        # Create the visualization
        self._create_comparison_figure(phase_images, output_path)
        print(f"✓ Visualization saved to: {output_path}")
    
    def _draw_optical_flow_arrows(self, frame, flow, step=20, 
                                   arrow_color=(0, 0, 255), threshold=1.5):
        """
        Draw red arrows showing optical flow on the frame.
        Similar to the paper's visualization.
        
        Args:
            frame: RGB frame to draw on
            flow: Optical flow field
            step: Grid spacing for arrows
            arrow_color: Color in BGR (default red)
            threshold: Minimum flow magnitude to draw arrow
        """
        h, w = frame.shape[:2]
        
        # Create grid of points
        y, x = np.mgrid[step//2:h:step, step//2:w:step].reshape(2, -1).astype(int)
        
        # Get flow at grid points
        fx, fy = flow[y, x].T
        
        # Draw arrows
        for i in range(len(x)):
            # Calculate magnitude
            magnitude = np.sqrt(fx[i]**2 + fy[i]**2)
            
            # Only draw if flow is significant
            if magnitude > threshold:
                # Scale arrow for visibility
                scale = 2.0
                dx = int(fx[i] * scale)
                dy = int(fy[i] * scale)
                
                # Draw arrow
                cv.arrowedLine(
                    frame,
                    (x[i], y[i]),
                    (x[i] + dx, y[i] + dy),
                    arrow_color,
                    2,
                    tipLength=0.3
                )
        
        # Add global motion arrow (center of frame)
        center_x, center_y = w // 2, h // 2
        mean_fx = np.median(flow[..., 0])
        mean_fy = np.median(flow[..., 1])
        
        global_scale = 15
        cv.arrowedLine(
            frame,
            (center_x, center_y),
            (int(center_x + mean_fx * global_scale), 
             int(center_y + mean_fy * global_scale)),
            (255, 0, 0),  # Blue for global motion
            4,
            tipLength=0.4
        )
        
        return frame
    
    def _create_comparison_figure(self, phase_images, output_path):
        """
        Create a figure showing all gait phases side by side.
        """
        num_phases = len(phase_images)
        
        fig, axes = plt.subplots(1, num_phases, figsize=(4*num_phases, 4))
        
        if num_phases == 1:
            axes = [axes]
        
        phase_labels = ['Initial Contact', 'Midstance', 'Terminal Stance', 'Preswing']
        
        for i, (ax, img) in enumerate(zip(axes, phase_images)):
            # Convert BGR to RGB for matplotlib
            img_rgb = cv.cvtColor(img, cv.COLOR_BGR2RGB)
            ax.imshow(img_rgb)
            ax.set_title(phase_labels[i] if i < len(phase_labels) else f'Phase {i+1}',
                        fontsize=12, fontweight='bold')
            ax.axis('off')
        
        plt.tight_layout()
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close()
    
    def create_subject_comparison(self, video_path2, output_path='subject_comparison.png'):
        """
        Create a comparison between two subjects (like Figure 1 in the paper).
        
        Args:
            video_path2: Path to second subject's video
            output_path: Where to save the comparison
        """
        print("Creating subject comparison visualization...")
        
        # Extract phases from both videos
        phases1 = self._extract_phases(self.video_path, "Subject 1")
        phases2 = self._extract_phases(video_path2, "Subject 2")
        
        # Create comparison figure
        fig, axes = plt.subplots(2, 4, figsize=(16, 8))
        
        phase_labels = ['Initial Contact', 'Midstance', 'Terminal Stance', 'Preswing']
        
        for row, (phases, subject) in enumerate([(phases1, "Subject 1"), 
                                                  (phases2, "Subject 2")]):
            for col, (phase_img, label) in enumerate(zip(phases, phase_labels)):
                img_rgb = cv.cvtColor(phase_img, cv.COLOR_BGR2RGB)
                axes[row, col].imshow(img_rgb)
                
                # Title only on top row
                if row == 0:
                    axes[row, col].set_title(label, fontsize=12, fontweight='bold')
                
                # Subject label on left
                if col == 0:
                    axes[row, col].set_ylabel(subject, fontsize=12, fontweight='bold', 
                                             rotation=0, labelpad=40, va='center')
                
                axes[row, col].axis('off')
        
        plt.suptitle('Gait Pattern Comparison Between Two Subjects', 
                    fontsize=14, fontweight='bold', y=0.98)
        plt.tight_layout()
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"✓ Subject comparison saved to: {output_path}")
    
    def _extract_phases(self, video_path, subject_name):
        """Extract 4 gait phases from a video."""
        cap = cv.VideoCapture(video_path)
        
        ret, old_frame = cap.read()
        if not ret:
            raise RuntimeError(f"Cannot read {video_path}")
        
        old_gray = cv.cvtColor(old_frame, cv.COLOR_BGR2GRAY)
        
        phases = []
        frame_idx = 0
        phase_idx = 0
        frames_per_phase = 15
        
        print(f"  Extracting phases for {subject_name}...")
        
        while phase_idx < 4:
            ret, frame = cap.read()
            if not ret:
                break
            
            frame_gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
            flow = cv.calcOpticalFlowFarneback(
                old_gray, frame_gray, None, **self.farneback_params
            )
            
            # Capture middle frame of each phase
            if frame_idx % frames_per_phase == frames_per_phase // 2:
                flow_vis = self._draw_optical_flow_arrows(frame.copy(), flow)
                phases.append(flow_vis)
                phase_idx += 1
            
            old_gray = frame_gray
            frame_idx += 1
        
        cap.release()
        return phases
    
    def create_animated_gait_cycle(self, output_path='gait_cycle.gif', 
                                   num_frames=60, skip_frames=2):
        """
        Create an animated GIF showing one complete gait cycle.
        Great for presentations!
        
        Args:
            output_path: Output GIF path
            num_frames: Number of frames to include in one cycle
            skip_frames: Process every Nth frame for speed
        """
        try:
            from PIL import Image
        except ImportError:
            print("Error: PIL required for GIF creation. Install with: pip install Pillow")
            return
        
        cap = cv.VideoCapture(self.video_path)
        ret, old_frame = cap.read()
        if not ret:
            raise RuntimeError("Cannot read video")
        
        old_gray = cv.cvtColor(old_frame, cv.COLOR_BGR2GRAY)
        
        frames_for_gif = []
        frame_idx = 0
        collected = 0
        
        print(f"Creating animated gait cycle (this may take a minute)...")
        
        while collected < num_frames:
            ret, frame = cap.read()
            if not ret:
                break
            
            if frame_idx % skip_frames == 0:
                frame_gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
                flow = cv.calcOpticalFlowFarneback(
                    old_gray, frame_gray, None, **self.farneback_params
                )
                
                flow_vis = self._draw_optical_flow_arrows(frame.copy(), flow)
                
                # Convert BGR to RGB for PIL
                flow_vis_rgb = cv.cvtColor(flow_vis, cv.COLOR_BGR2RGB)
                frames_for_gif.append(Image.fromarray(flow_vis_rgb))
                
                collected += 1
                if collected % 10 == 0:
                    print(f"  Processed {collected}/{num_frames} frames")
                
                old_gray = frame_gray
            
            frame_idx += 1
        
        cap.release()
        
        # Save as GIF
        if frames_for_gif:
            frames_for_gif[0].save(
                output_path,
                save_all=True,
                append_images=frames_for_gif[1:],
                duration=100,  # ms per frame
                loop=0
            )
            print(f"✓ Animated GIF saved to: {output_path}")
        else:
            print("No frames collected!")


def create_dissertation_figures(video_path1, video_path2=None):
    """
    Quick function to generate all the visualizations you need.
    
    Args:
        video_path1: Path to first subject's video
        video_path2: (Optional) Path to second subject's video for comparison
    """
    viz = GaitVisualizer(video_path1)
    
    print("\n" + "="*70)
    print("CREATING DISSERTATION FIGURES")
    print("="*70 + "\n")
    
    # Figure 1: Single subject gait phases
    print("1. Creating gait phase visualization...")
    viz.create_gait_phase_visualization(
        output_path='results/gait_phases_subject1.png'
    )
    
    # Figure 2: Two-subject comparison (if second video provided)
    if video_path2:
        print("\n2. Creating subject comparison...")
        viz.create_subject_comparison(
            video_path2,
            output_path='results/subject_comparison.png'
        )
    
    # Figure 3: Animated gait cycle (optional, takes longer)
    print("\n3. Creating animated gait cycle (optional)...")
    response = input("Create animated GIF? (takes 1-2 min) [y/N]: ")
    if response.lower() == 'y':
        viz.create_animated_gait_cycle(
            output_path='results/gait_cycle.gif'
        )
    
    print("\n" + "="*70)
    print("COMPLETE! Check the results/ folder for your figures.")
    print("="*70)


# Example usage
if __name__ == "__main__":
    import sys
    
    # Create results directory
    Path('results').mkdir(exist_ok=True)
    
    # Check if video files are provided
    if len(sys.argv) < 2:
        print("""
Usage:
    # Single subject visualization
    python gait_visualizer.py video1.mp4
    
    # Two-subject comparison
    python gait_visualizer.py video1.mp4 video2.mp4
        """)
        
        # Try default video if it exists
        if Path('2nd.mp4').exists():
            print("\nFound 2nd.mp4, creating visualization...")
            create_dissertation_figures('2nd.mp4')
        else:
            print("\nNo video file found. Please provide a video path.")
    
    elif len(sys.argv) == 2:
        # Single subject
        create_dissertation_figures(sys.argv[1])
    
    else:
        # Two subjects
        create_dissertation_figures(sys.argv[1], sys.argv[2])