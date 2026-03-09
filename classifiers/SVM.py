import os
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

class SVMGaitClassifier:
    """
    SVM classifier for person identification from gait features.
    NOW WITH: Per-subject and per-clip analysis + Overfitting detection!
    """
    
    def __init__(self, kernel='rbf', C=1.0, gamma='scale'):
        """
        Args:
            kernel: Kernel type ('linear', 'rbf', 'poly', 'sigmoid')
            C: Regularization parameter (smaller = more regularization)
            gamma: Kernel coefficient for 'rbf', 'poly' and 'sigmoid'
        """
        self.kernel = kernel
        self.C = C
        self.gamma = gamma
        self.scaler = StandardScaler()
        
        self.model = SVC(
            kernel=kernel,
            C=C,
            gamma=gamma,
            random_state=42,
            cache_size=1000  # MB for kernel cache
        )
        
        print(f"Initialized SVM with kernel={kernel}, C={C}, gamma={gamma}")
    
    def load_data(self, feature_dir='features'):
        """
        Load gait features from multiple subjects and clips.
        """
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
        """Train the SVM classifier."""
        X_train_scaled = self.scaler.fit_transform(X_train)
        
        print(f"\nTraining SVM (kernel={self.kernel}, C={self.C})...")
        self.model.fit(X_train_scaled, y_train)
        print("Training complete!")
        
        if check_overfitting:
            train_acc = self.model.score(X_train_scaled, y_train)
            print(f"\n Train Accuracy: {train_acc*100:.2f}%")
        
        print(f"\nSVM Info:")
        print(f"  Number of support vectors: {len(self.model.support_)}")
    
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
        plt.title('SVM: Confusion Matrix', fontsize=14)
        plt.tight_layout()
        
        Path('results').mkdir(exist_ok=True)
        plt.savefig('results/svm_confusion_matrix.png', dpi=300, bbox_inches='tight')
        print("SVM confusion matrix saved: results/svm_confusion_matrix.png")
        plt.close()


def run_svm_experiment(feature_dir='features', kernel='rbf', C=1.0, gamma='scale'):
    """Run SVM classification experiment."""
    print("="*70)
    print("SVM GAIT CLASSIFICATION EXPERIMENT")
    print("="*70)
    
    classifier = SVMGaitClassifier(kernel=kernel, C=C, gamma=gamma)
    df = classifier.load_data(feature_dir)
    X, y = classifier.prepare_data(df)
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    classifier.train(X_train, y_train)
    accuracy, predictions = classifier.evaluate(X_test, y_test, X_train, y_train)
    
    return classifier, accuracy


if __name__ == "__main__":
    classifier, accuracy = run_svm_experiment(kernel='rbf', C=1.0, gamma='scale')
    print(f"\nSVM FINAL RESULT: {accuracy*100:.2f}% accuracy")