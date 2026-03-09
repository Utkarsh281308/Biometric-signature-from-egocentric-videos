import os
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

class KNNGaitClassifier:
    """
    K-Nearest Neighbors classifier for person identification from gait features.
    NOW WITH: Per-subject and per-clip analysis + Overfitting detection!
    """
    
    def __init__(self, n_neighbors=5, weights='uniform', metric='euclidean'):
        """
        Args:
            n_neighbors: Number of neighbors to use
            weights: 'uniform' or 'distance' (inverse distance weighting)
            metric: Distance metric ('euclidean', 'manhattan', 'minkowski')
        """
        self.n_neighbors = n_neighbors
        self.weights = weights
        self.metric = metric
        self.scaler = StandardScaler()
        
        self.model = KNeighborsClassifier(
            n_neighbors=n_neighbors,
            weights=weights,
            metric=metric,
            n_jobs=-1
        )
        
        print(f"Initialized KNN with n_neighbors={n_neighbors}, weights={weights}, metric={metric}")
    
    def load_data(self, feature_dir='features'):
        """Load gait features from multiple subjects and clips."""
        all_data = []
        
        for filename in os.listdir(feature_dir):
            if filename.endswith('_gait_features.csv'):
                import re
                
                subject_match = re.search(r'subject(\d+)', filename)
                if subject_match:
                    subject_id = f'subject{subject_match.group(1)}'
                else:
                    subject_id = filename.split('_')[0]
                
                clip_match = re.search(r'clip(\d+)', filename)
                if clip_match:
                    video_clip = f'clip{clip_match.group(1)}'
                else:
                    video_clip = 'clip1'
                
                filepath = os.path.join(feature_dir, filename)
                df = pd.read_csv(filepath)
                df['subject_id'] = subject_id
                df['video_clip'] = video_clip
                df['source_file'] = filename
                
                all_data.append(df)
        
        if not all_data:
            raise ValueError(f"No feature files found in {feature_dir}")
        
        combined_df = pd.concat(all_data, ignore_index=True)
        
        print(f"Loaded data from {len(all_data)} files")
        print(f"Total clips: {len(combined_df)}")
        print(f"Subjects: {sorted(combined_df['subject_id'].unique())}")
        
        return combined_df
    
    def prepare_data(self, df):
        """Prepare features and labels for training."""
        feature_cols = [col for col in df.columns 
                       if col not in ['subject_id', 'video_clip', 'clip_id', 'source_file']]
        X = df[feature_cols]
        y = df['subject_id']
        X = X.fillna(0)
        
        print(f"\nFeature shape: {X.shape}")
        print(f"Number of subjects: {len(y.unique())}")
        
        return X, y
    
    def train(self, X_train, y_train, check_overfitting=True):
        """Train the KNN classifier."""
        # Normalize features (CRITICAL for KNN!)
        X_train_scaled = self.scaler.fit_transform(X_train)
        
        print(f"\nTraining KNN (k={self.n_neighbors})...")
        self.model.fit(X_train_scaled, y_train)
        print("Training complete!")
        
        # KNN is a lazy learner - it doesn't really "train"
        # But we can still check training accuracy
        if check_overfitting:
            train_acc = self.model.score(X_train_scaled, y_train)
            print(f"\n  Train Accuracy: {train_acc*100:.2f}%")
            print("   (Note: KNN often has 100% training accuracy for small k)")
    
    def evaluate(self, X_test, y_test, X_train=None, y_train=None):
        """Evaluate the classifier."""
        X_test_scaled = self.scaler.transform(X_test)
        
        y_pred = self.model.predict(X_test_scaled)
        test_accuracy = accuracy_score(y_test, y_pred)
        
        print(f"\n{'='*50}")
        print(f"Test Accuracy: {test_accuracy*100:.2f}%")
        print(f"{'='*50}")
        
        if X_train is not None and y_train is not None:
            X_train_scaled = self.scaler.transform(X_train)
            train_accuracy = accuracy_score(y_train, self.model.predict(X_train_scaled))
            
            print(f"\n{'='*70}")
            print("OVERFITTING/UNDERFITTING ANALYSIS")
            print(f"{'='*70}")
            print(f"Train Accuracy: {train_accuracy*100:.2f}%")
            print(f"Test Accuracy:  {test_accuracy*100:.2f}%")
            print(f"Difference:     {(train_accuracy - test_accuracy)*100:.2f}%")
            
            diff = (train_accuracy - test_accuracy) * 100
            
            print(f"{'='*70}\n")
        
        print("\nClassification Report:")
        print(classification_report(y_test, y_pred))
        
        self._plot_confusion_matrix(y_test, y_pred)
        
        return test_accuracy, y_pred
    
    def _plot_confusion_matrix(self, y_true, y_pred):
        """Plot confusion matrix."""
        cm = confusion_matrix(y_true, y_pred)
        
        plt.figure(figsize=(10, 8))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                    xticklabels=np.unique(y_true),
                    yticklabels=np.unique(y_true))
        plt.xlabel('Predicted', fontsize=12)
        plt.ylabel('Actual', fontsize=12)
        plt.title(f'KNN (k={self.n_neighbors}): Confusion Matrix', fontsize=14)
        plt.tight_layout()
        
        Path('results').mkdir(exist_ok=True)
        plt.savefig('results/knn_confusion_matrix.png', dpi=300, bbox_inches='tight')
        print("KNN confusion matrix saved: results/knn_confusion_matrix.png")
        plt.close()
    
    def find_optimal_k(self, X, y, k_range=range(1, 21), cv=5):
        """
        Find optimal k value using cross-validation.
        Helps prevent overfitting.
        """
        from sklearn.model_selection import cross_val_score
        
        print("\n" + "="*70)
        print("FINDING OPTIMAL K VALUE")
        print("="*70 + "\n")
        
        X_scaled = self.scaler.fit_transform(X)
        
        k_scores = []
        k_std = []
        
        for k in k_range:
            knn_temp = KNeighborsClassifier(n_neighbors=k, weights=self.weights, metric=self.metric)
            scores = cross_val_score(knn_temp, X_scaled, y, cv=cv, scoring='accuracy')
            k_scores.append(scores.mean())
            k_std.append(scores.std())
            print(f"k={k:2d}: {scores.mean()*100:.2f}% (±{scores.std()*100:.2f}%)")
        
        optimal_k = k_range[np.argmax(k_scores)]
        print(f"\n Optimal k = {optimal_k} with {max(k_scores)*100:.2f}% accuracy")
        
        # Plot k vs accuracy
        self._plot_k_analysis(k_range, k_scores, k_std, optimal_k)
        
        return optimal_k
    
    def _plot_k_analysis(self, k_range, k_scores, k_std, optimal_k):
        """Plot k value vs accuracy."""
        plt.figure(figsize=(10, 6))
        
        k_list = list(k_range)
        scores_pct = [s * 100 for s in k_scores]
        std_pct = [s * 100 for s in k_std]
        
        plt.plot(k_list, scores_pct, 'o-', linewidth=2, markersize=6, color='blue', label='CV Accuracy')
        plt.fill_between(k_list, 
                        np.array(scores_pct) - np.array(std_pct),
                        np.array(scores_pct) + np.array(std_pct),
                        alpha=0.2, color='blue')
        
        plt.axvline(x=optimal_k, color='red', linestyle='--', linewidth=2, 
                   label=f'Optimal k={optimal_k}')
        
        plt.xlabel('k (Number of Neighbors)', fontsize=12, fontweight='bold')
        plt.ylabel('Cross-Validation Accuracy (%)', fontsize=12, fontweight='bold')
        plt.title('KNN: Finding Optimal k Value', fontsize=14, fontweight='bold')
        plt.legend(fontsize=11)
        plt.grid(True, alpha=0.3)
        plt.xticks(k_list)
        
        plt.tight_layout()
        
        Path('results').mkdir(exist_ok=True)
        plt.savefig('results/knn_k_optimization.png', dpi=300, bbox_inches='tight')
        print(" K optimization plot saved: results/knn_k_optimization.png")
        plt.close()


def run_knn_experiment(feature_dir='features', n_neighbors=5, weights='uniform', 
                       metric='euclidean', optimize_k=False):
    """Run KNN classification experiment."""
    print("="*70)
    print("K-NEAREST NEIGHBORS GAIT CLASSIFICATION EXPERIMENT")
    print("="*70)
    
    classifier = KNNGaitClassifier(n_neighbors=n_neighbors, weights=weights, metric=metric)
    df = classifier.load_data(feature_dir)
    X, y = classifier.prepare_data(df)
    
    # Optionally find optimal k
    if optimize_k:
        optimal_k = classifier.find_optimal_k(X, y, k_range=range(20, 31))
        classifier = KNNGaitClassifier(n_neighbors=optimal_k, weights=weights, metric=metric)
        print(f"\nUsing optimal k={optimal_k}")
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    classifier.train(X_train, y_train)
    accuracy, predictions = classifier.evaluate(X_test, y_test, X_train, y_train)
    
    return classifier, accuracy


if __name__ == "__main__":
    # Run with k optimization
    classifier, accuracy = run_knn_experiment(
        n_neighbors=5, 
        weights='uniform', 
        metric='euclidean',
        optimize_k=True  # Set to True to find optimal k
    )
    print(f"\nKNN FINAL RESULT: {accuracy*100:.2f}% accuracy")