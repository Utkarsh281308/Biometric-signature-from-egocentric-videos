import cv2 as cv
import csv
import os
import numpy as np
from scipy import stats
from collections import deque
from scipy.ndimage import median_filter

class GaitFeatureExtractor:
    def __init__(self, video_path, gait_cycle_frames=15, num_cycles=4):
        self.video_path = video_path
        self.gait_cycle_frames = gait_cycle_frames
        self.num_cycles = num_cycles
        self.clip_frames = gait_cycle_frames * num_cycles  # 60 frames total
        
        self.farneback_params = dict(
            pyr_scale=0.5,
            levels=3,
            winsize=15,
            iterations=3,
            poly_n=5,
            poly_sigma=1.2,
            flags=0
        )
        
    def extract_flow_features(self, flow):
        """
        Extract statistical features from optical flow field.
        These capture the distribution and magnitude of motion.
        """
        vx = flow[..., 0]
        vy = flow[..., 1]
        magnitude = np.sqrt(vx**2 + vy**2)
        
        features = {
            # Global motion (what you already have)
            'mean_vx': float(np.mean(vx)),
            'mean_vy': float(np.mean(vy)),
            'median_vx': float(np.median(vx)),
            'median_vy': float(np.median(vy)),
            
            # Magnitude statistics
            'mean_magnitude': float(np.mean(magnitude)),
            'std_magnitude': float(np.std(magnitude)),
            'max_magnitude': float(np.max(magnitude)),
            
            # Distribution features
            'std_vx': float(np.std(vx)),
            'std_vy': float(np.std(vy)),
            
            # Head rotation indicators (left-right asymmetry)
            'flow_asymmetry': self._compute_asymmetry(vx),
            
            # Vertical bounce (gait characteristic)
            'vertical_variance': float(np.var(vy)),
        }
        
        return features
    
    def _compute_asymmetry(self, flow_x):
        """Compute left-right asymmetry in horizontal flow."""
        w = flow_x.shape[1]
        left = float(np.mean(flow_x[:, :w//2]))
        right = float(np.mean(flow_x[:, w//2:]))
        return right - left
    
    def extract_gait_cycle_features(self, flows):
        """
        Extract features from one gait cycle (15 frames of flow).
        Returns a feature vector representing that cycle.
        """
        cycle_features = []
        
        for flow in flows:
            frame_feats = self.extract_flow_features(flow)
            cycle_features.append(frame_feats)
        
        # Aggregate features across the gait cycle
        aggregated = {}
        
        # Get all feature keys from first frame
        feature_keys = cycle_features[0].keys()
        
        for key in feature_keys:
            values = [f[key] for f in cycle_features]
            
            # Temporal statistics across gait cycle
            aggregated[f'{key}_mean'] = np.mean(values)
            aggregated[f'{key}_std'] = np.std(values)
            aggregated[f'{key}_min'] = np.min(values)
            aggregated[f'{key}_max'] = np.max(values)
            
            # Frequency domain features (detect periodic gait patterns)
            fft = np.fft.fft(values)
            aggregated[f'{key}_fft_mag'] = float(np.abs(fft[1]))  # Dominant frequency
        
        return aggregated
    
    # REPLACE THE FLOW COMPUTATION WITH:
    def compute_clean_flow(self, frame1_gray, frame2_gray, percentile=80):
        # 1) Brightness normalization
        f1_eq = cv.equalizeHist(frame1_gray)
        f2_eq = cv.equalizeHist(frame2_gray)

        # 2) Optical flow
        flow = cv.calcOpticalFlowFarneback(
            f1_eq, f2_eq, None, **self.farneback_params
        )

        # 3) Dominant motion (median) and deviation
        median_vx = np.median(flow[..., 0])
        median_vy = np.median(flow[..., 1])
        deviation = np.sqrt((flow[..., 0] - median_vx) ** 2 +
                            (flow[..., 1] - median_vy) ** 2)

        # 4) Replace high-deviation pixels
        threshold = np.percentile(deviation, percentile)
        mask = deviation > threshold
        flow[..., 0][mask] = median_vx
        flow[..., 1][mask] = median_vy

        # 5) Spatial smoothing
        flow[..., 0] = median_filter(flow[..., 0], size=3)
        flow[..., 1] = median_filter(flow[..., 1], size=3)

        return flow

    def process_video(self, output_dir='features'):
        os.makedirs(output_dir, exist_ok=True)

        cap = cv.VideoCapture(self.video_path)
        ret, old_frame = cap.read()
        if not ret:
            raise RuntimeError("Unable to read input video.")

        old_gray = cv.cvtColor(old_frame, cv.COLOR_BGR2GRAY)

        all_clip_features = []
        current_clip_flows = []
        clip_idx = 0
        frame_idx = 0

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame_gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)

            
            flow = self.compute_clean_flow(old_gray, frame_gray, percentile=80)

            current_clip_flows.append(flow)

            if len(current_clip_flows) == self.clip_frames:
                clip_features = self._process_clip(current_clip_flows, clip_idx)
                all_clip_features.append(clip_features)

                current_clip_flows = current_clip_flows[self.gait_cycle_frames:]
                clip_idx += 1

            old_gray = frame_gray
            frame_idx += 1

        cap.release()
        self._save_features(all_clip_features, output_dir)
        return all_clip_features
    
    def _process_clip(self, flows, clip_idx):
        """
        Process one 60-frame clip by dividing into 4 gait cycles.
        """
        clip_feature = {'clip_id': clip_idx}
        
        # Divide into 4 gait cycles
        for cycle_num in range(self.num_cycles):
            start = cycle_num * self.gait_cycle_frames
            end = start + self.gait_cycle_frames
            cycle_flows = flows[start:end]
            
            # Extract features for this cycle
            cycle_feats = self.extract_gait_cycle_features(cycle_flows)
            
            # Add to clip features with cycle prefix
            for key, val in cycle_feats.items():
                clip_feature[f'cycle{cycle_num}_{key}'] = val
        
        # Also compute inter-cycle features (how cycles relate)
        clip_feature.update(self._compute_inter_cycle_features(flows))
        
        return clip_feature
    
    def _compute_inter_cycle_features(self, flows):
        """
        Compute features across gait cycles to capture gait rhythm.
        """
        # Extract global motion for each cycle
        cycle_motions = []
        for cycle_num in range(self.num_cycles):
            start = cycle_num * self.gait_cycle_frames
            end = start + self.gait_cycle_frames
            cycle_flows = flows[start:end]
            
            # Average motion in this cycle
            avg_vx = np.mean([np.mean(f[..., 0]) for f in cycle_flows])
            avg_vy = np.mean([np.mean(f[..., 1]) for f in cycle_flows])
            cycle_motions.append((avg_vx, avg_vy))
        
        # Compute variability across cycles
        vx_values = [m[0] for m in cycle_motions]
        vy_values = [m[1] for m in cycle_motions]
        
        return {
            'inter_cycle_vx_std': float(np.std(vx_values)),
            'inter_cycle_vy_std': float(np.std(vy_values)),
            'inter_cycle_vx_range': float(np.max(vx_values) - np.min(vx_values)),
            'inter_cycle_vy_range': float(np.max(vy_values) - np.min(vy_values)),
        }
    
    def _save_features(self, all_features, output_dir):
        """Save extracted features to CSV."""
        if not all_features:
            print("No features to save!")
            return
        
        # Get video name for filename
        video_name = os.path.splitext(os.path.basename(self.video_path))[0]
        csv_path = os.path.join(output_dir, f'{video_name}_gait_features.csv')
        
        # Write to CSV
        with open(csv_path, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=all_features[0].keys())
            writer.writeheader()
            writer.writerows(all_features)
        
        print(f"Features saved to: {csv_path}")


# Example usage
if __name__ == "__main__":
    # Process a single video
    extractor = GaitFeatureExtractor('2nd.mp4')
    features = extractor.process_video(output_dir='features')
    
    print("\nSample features from first clip:")
    if features:
        # Show first few features
        first_clip = features[0]
        for i, (key, val) in enumerate(list(first_clip.items())[:10]):
            print(f"  {key}: {val:.4f}")
        print(f"  ... (total {len(first_clip)} features per clip)")