import os
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

class LogisticRegressionGaitClassifier:
    """
    Logistic Regression classifier for person identification from gait features.
    NOW WITH: Per-subject and per-clip analysis + Overfitting detection!
    """
    
    def __init__(self, C=1.0, penalty='l2', solver='lbfgs', max_iter=100000):
        """
        Args:
            C: Inverse of regularization strength (smaller = more regularization)
            penalty: Regularization type ('l1', 'l2', 'elasticnet', 'none')
            solver: Algorithm to use ('lbfgs', 'saga', 'liblinear')
            max_iter: Maximum number of iterations
        """
        self.C = C
        self.penalty = penalty
        self.solver = solver
        self.max_iter = max_iter
        self.scaler = StandardScaler()
        
        self.model = LogisticRegression(
            C=C,
            penalty=penalty,
            solver=solver,
            max_iter=max_iter,
            random_state=42,
            n_jobs=-1,
            multi_class='ovr'  # One-vs-Rest for multi-class
        )
        
        print(f"Initialized Logistic Regression with C={C}, penalty={penalty}, solver={solver}")
    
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
        """Train the Logistic Regression classifier."""
        # Normalize features (important for regularization to work properly)
        X_train_scaled = self.scaler.fit_transform(X_train)
        
        print(f"\nTraining Logistic Regression (C={self.C}, penalty={self.penalty})...")
        self.model.fit(X_train_scaled, y_train)
        print("Training complete!")
        
        if check_overfitting:
            train_acc = self.model.score(X_train_scaled, y_train)
            print(f"\n  Train Accuracy: {train_acc*100:.2f}%")
        
        # Show convergence info
        if hasattr(self.model, 'n_iter_'):
            print(f"  Converged in {self.model.n_iter_} iterations")
    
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
        plt.title(f'Logistic Regression (C={self.C}): Confusion Matrix', fontsize=14)
        plt.tight_layout()
        
        Path('results').mkdir(exist_ok=True)
        plt.savefig('results/logreg_confusion_matrix.png', dpi=300, bbox_inches='tight')
        print("Logistic Regression confusion matrix saved: results/logreg_confusion_matrix.png")
        plt.close()
    
    def plot_feature_importance(self, X, top_n=20):
        """
        Show feature importance based on coefficient magnitudes.
        For multi-class, shows average absolute coefficients.
        """
        print("\n" + "="*70)
        print("FEATURE IMPORTANCE ANALYSIS")
        print("="*70 + "\n")
        
        # Get coefficients (shape: n_classes x n_features)
        coefs = np.abs(self.model.coef_)
        
        # Average across classes
        avg_coefs = np.mean(coefs, axis=0)
        
        # Get top features
        indices = np.argsort(avg_coefs)[::-1][:top_n]
        
        print(f"Top {top_n} Most Important Features:")
        for i, idx in enumerate(indices, 1):
            print(f"{i:2d}. {X.columns[idx]:30s}: {avg_coefs[idx]:.4f}")
        
        # Plot
        plt.figure(figsize=(10, 6))
        plt.bar(range(top_n), avg_coefs[indices], color='steelblue', alpha=0.8, edgecolor='black')
        plt.xticks(range(top_n), [X.columns[i] for i in indices], 
                  rotation=45, ha='right', fontsize=9)
        plt.xlabel('Feature', fontsize=12, fontweight='bold')
        plt.ylabel('Average Absolute Coefficient', fontsize=12, fontweight='bold')
        plt.title(f'Logistic Regression: Top {top_n} Feature Importances', fontsize=14, fontweight='bold')
        plt.grid(axis='y', alpha=0.3)
        plt.tight_layout()
        
        Path('results').mkdir(exist_ok=True)
        plt.savefig('results/logreg_feature_importance.png', dpi=300, bbox_inches='tight')
        print("\n Feature importance plot saved: results/logreg_feature_importance.png")
        plt.close()
    
    def regularization_analysis(self, X, y, C_range=None, cv=5):
        """
        Analyze different C values to find optimal regularization.
        Helps prevent overfitting.
        """
        from sklearn.model_selection import cross_val_score
        
        if C_range is None:
            C_range = [0.001, 0.01, 0.12, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 100.0]
        
        print("\n" + "="*70)
        print("REGULARIZATION ANALYSIS (Finding Optimal C)")
        print("="*70 + "\n")
        
        X_scaled = self.scaler.fit_transform(X)
        
        train_scores = []
        val_scores = []
        val_std = []
        
        for C_val in C_range:
            logreg_temp = LogisticRegression(
                C=C_val, 
                penalty=self.penalty, 
                solver=self.solver,
                max_iter=self.max_iter,
                random_state=42,
                n_jobs=-1
            )
            
            # Cross-validation scores
            cv_scores = cross_val_score(logreg_temp, X_scaled, y, cv=cv, scoring='accuracy')
            
            # Training score
            logreg_temp.fit(X_scaled, y)
            train_score = logreg_temp.score(X_scaled, y)
            
            train_scores.append(train_score)
            val_scores.append(cv_scores.mean())
            val_std.append(cv_scores.std())
            
            print(f"C={C_val:7.3f}: Train={train_score*100:.2f}%, "
                  f"Val={cv_scores.mean()*100:.2f}% (±{cv_scores.std()*100:.2f}%), "
                  f"Gap={((train_score - cv_scores.mean())*100):.2f}%")
        
        optimal_idx = np.argmax(val_scores)
        optimal_C = C_range[optimal_idx]
        
        print(f"\n Optimal C = {optimal_C} with {val_scores[optimal_idx]*100:.2f}% validation accuracy")
        
        # Plot
        self._plot_regularization_analysis(C_range, train_scores, val_scores, val_std, optimal_C)
        
        return optimal_C
    
    def _plot_regularization_analysis(self, C_range, train_scores, val_scores, val_std, optimal_C):
        """Plot regularization analysis."""
        plt.figure(figsize=(10, 6))
        
        train_pct = [s * 100 for s in train_scores]
        val_pct = [s * 100 for s in val_scores]
        std_pct = [s * 100 for s in val_std]
        
        plt.semilogx(C_range, train_pct, 'o-', linewidth=2, markersize=6, 
                    color='blue', label='Training Accuracy')
        plt.semilogx(C_range, val_pct, 's-', linewidth=2, markersize=6, 
                    color='red', label='Validation Accuracy')
        
        plt.fill_between(C_range, 
                        np.array(val_pct) - np.array(std_pct),
                        np.array(val_pct) + np.array(std_pct),
                        alpha=0.2, color='red')
        
        plt.axvline(x=optimal_C, color='green', linestyle='--', linewidth=2, 
                   label=f'Optimal C={optimal_C}')
        
        plt.xlabel('C (Inverse Regularization Strength)', fontsize=12, fontweight='bold')
        plt.ylabel('Accuracy (%)', fontsize=12, fontweight='bold')
        plt.title('Logistic Regression: Regularization Analysis', fontsize=14, fontweight='bold')
        plt.legend(fontsize=11)
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        Path('results').mkdir(exist_ok=True)
        plt.savefig('results/logreg_regularization_analysis.png', dpi=300, bbox_inches='tight')
        print(" Regularization analysis plot saved: results/logreg_regularization_analysis.png")
        plt.close()


def run_logistic_regression_experiment(feature_dir='features', C=1.0, penalty='l2', 
                                       solver='lbfgs', optimize_C=False):
    """Run Logistic Regression classification experiment."""
    print("="*70)
    print("LOGISTIC REGRESSION GAIT CLASSIFICATION EXPERIMENT")
    print("="*70)
    
    classifier = LogisticRegressionGaitClassifier(C=C, penalty=penalty, solver=solver)
    df = classifier.load_data(feature_dir)
    X, y = classifier.prepare_data(df)
    
    # Optionally find optimal C
    if optimize_C:
        optimal_C = classifier.regularization_analysis(X, y)
        classifier = LogisticRegressionGaitClassifier(C=optimal_C, penalty=penalty, solver=solver)
        print(f"\nUsing optimal C={optimal_C}")
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    classifier.train(X_train, y_train)
    accuracy, predictions = classifier.evaluate(X_test, y_test, X_train, y_train)
    
    # Show feature importance
    classifier.plot_feature_importance(X_train, top_n=20)
    
    return classifier, accuracy


if __name__ == "__main__":
    # Run with C optimization
    classifier, accuracy = run_logistic_regression_experiment(
        C=1.0,
        penalty='l2',
        solver='lbfgs',
        optimize_C=True  # Set to True to find optimal C
    )
    print(f"\nLogistic Regression FINAL RESULT: {accuracy*100:.2f}% accuracy")