import os
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

class GaitClassifier:
    """
    Simple classifier for person identification from gait features.
    NOW WITH: Per-subject and per-clip analysis!
    """
    
    def __init__(self, classifier_type='random_forest'):
        """
        Args:
            classifier_type: 'random_forest' or 'svm'
        """
        self.classifier_type = classifier_type
        self.scaler = StandardScaler()
        
        if classifier_type == 'random_forest':
            self.model = RandomForestClassifier(
                n_estimators=50,      # Reduced from 100
                max_depth=4,          # Reduced from 10 - CRITICAL!
                min_samples_split=20, # NEW - prevents overfitting
                min_samples_leaf=10,  # NEW - prevents overfitting
                random_state=42,
                n_jobs=-1
            )
        elif classifier_type == 'svm':
            self.model = SVC(
                kernel='rbf',
                C=1.0,
                gamma='scale',
                random_state=42
            )
        else:
            raise ValueError(f"Unknown classifier: {classifier_type}")
    
    def load_data(self, feature_dir='features'):
        """
        Load gait features from multiple subjects and clips.
        Extracts metadata: subject_id, video_clip
        """
        all_data = []
        
        for filename in os.listdir(feature_dir):
            if filename.endswith('_gait_features.csv'):
                # Parse filename: person_subject1_clip1_clip_0000_gait_features.csv
                import re
                
                # Extract subject number
                subject_match = re.search(r'subject(\d+)', filename)
                if subject_match:
                    subject_id = f'subject{subject_match.group(1)}'
                else:
                    subject_id = filename.split('_')[0]
                
                # Extract clip number (e.g., clip1, clip2, clip3)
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
        
        # Combine all data
        combined_df = pd.concat(all_data, ignore_index=True)
        
        print(f"Loaded data from {len(all_data)} files")
        print(f"Total clips: {len(combined_df)}")
        print(f"Subjects: {sorted(combined_df['subject_id'].unique())}")
        print(f"Video clips per subject: {combined_df.groupby('subject_id')['video_clip'].nunique().to_dict()}")
        
        return combined_df
    
    def prepare_data(self, df):
        """
        Prepare features and labels for training.
        """
        # Separate features and labels
        feature_cols = [col for col in df.columns 
                       if col not in ['subject_id', 'video_clip', 'clip_id', 'source_file']]
        X = df[feature_cols]
        y = df['subject_id']
        
        # Handle any missing values
        X = X.fillna(0)
        
        print(f"\nFeature shape: {X.shape}")
        print(f"Number of subjects: {len(y.unique())}")
        
        return X, y
    
    def train(self, X_train, y_train, check_overfitting=True):
        """Train the classifier with overfitting detection."""
        # Normalize features
        X_train_scaled = self.scaler.fit_transform(X_train)
        
        print(f"\nTraining {self.classifier_type}...")
        self.model.fit(X_train_scaled, y_train)
        print("Training complete!")
        
        # Check for overfitting (NEW!)
        if check_overfitting:
            train_acc = self.model.score(X_train_scaled, y_train)
            print(f"\n  Train Accuracy: {train_acc*100:.2f}%")
            print("   (Will compare with test accuracy to detect overfitting)")
        
        # Show feature importance for Random Forest
        if self.classifier_type == 'random_forest':
            self._show_feature_importance(X_train)
    
    def evaluate(self, X_test, y_test, X_train=None, y_train=None):
        """Evaluate the classifier with overfitting detection."""
        X_test_scaled = self.scaler.transform(X_test)
        
        y_pred = self.model.predict(X_test_scaled)
        test_accuracy = accuracy_score(y_test, y_pred)
        
        print(f"\n{'='*50}")
        print(f"Test Accuracy: {test_accuracy*100:.2f}%")
        print(f"{'='*50}")
        
        # Overfitting check (NEW!)
        if X_train is not None and y_train is not None:
            X_train_scaled = self.scaler.transform(X_train)
            train_accuracy = accuracy_score(y_train, self.model.predict(X_train_scaled))
            
            print(f"\n{'='*70}")
            print("OVERFITTING/UNDERFITTING ANALYSIS")
            print(f"{'='*70}")
            print(f"Train Accuracy: {train_accuracy*100:.2f}%")
            print(f"Test Accuracy:  {test_accuracy*100:.2f}%")
            print(f"Difference:     {(train_accuracy - test_accuracy)*100:.2f}%")
            
            # Interpretation
            diff = (train_accuracy - test_accuracy) * 100
            print(f"{'='*70}\n")
        
        print("\nClassification Report:")
        print(classification_report(y_test, y_pred))
        
        # Confusion matrix
        self._plot_confusion_matrix(y_test, y_pred)
        
        return test_accuracy, y_pred
    
    def detailed_analysis(self, df):
        """
        NEW: Detailed per-subject and per-clip analysis.
        
        Returns:
            Dictionary with detailed results
        """
        print("\n" + "="*70)
        print("DETAILED PERFORMANCE ANALYSIS")
        print("="*70 + "\n")
        
        # Prepare data
        feature_cols = [col for col in df.columns 
                       if col not in ['subject_id', 'video_clip', 'clip_id', 'source_file']]
        
        X = df[feature_cols]
        y_subject = df['subject_id']
        y_clip = df['subject_id'] + '_' + df['video_clip']
        
        # Train/test split
        X_train, X_test, y_train, y_test, clip_train, clip_test = train_test_split(
            X, y_subject, y_clip, test_size=0.2, random_state=42, stratify=y_subject
        )
        
        # Scale
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        # Train
        print("Training classifier...")
        self.model.fit(X_train_scaled, y_train)
        
        # Predict
        y_pred = self.model.predict(X_test_scaled)
        overall_acc = accuracy_score(y_test, y_pred)
        
        print(f"Overall Accuracy: {overall_acc*100:.2f}%\n")
        
        # ============================================================
        # ANALYSIS 1: Per-Subject Accuracy
        # ============================================================
        print("="*70)
        print("ANALYSIS 1: PER-SUBJECT ACCURACY")
        print("="*70)
        
        subject_results = []
        
        for subject in sorted(y_test.unique()):
            mask = y_test == subject
            if np.sum(mask) > 0:
                acc = accuracy_score(y_test[mask], y_pred[mask])
                count = np.sum(mask)
                
                subject_results.append({
                    'Subject': subject,
                    'Accuracy (%)': acc * 100,
                    'Test Samples': count,
                    'Errors': int(count * (1 - acc))
                })
                
                print(f"  {subject:12s}: {acc*100:5.2f}% ({count} samples, {int(count*(1-acc))} errors)")
        
        df_subject_results = pd.DataFrame(subject_results)
        
        # ============================================================
        # ANALYSIS 2: Per-Clip Accuracy
        # ============================================================
        print("\n" + "="*70)
        print("ANALYSIS 2: PER-CLIP ACCURACY (Intra-Subject Consistency)")
        print("="*70)
        
        clip_results = []
        
        for subject in sorted(df['subject_id'].unique()):
            subject_clips = sorted(df[df['subject_id'] == subject]['video_clip'].unique())
            
            if len(subject_clips) > 1:
                print(f"\n{subject}:")
            
            for clip in subject_clips:
                # Find test samples for this specific clip
                mask = (y_test == subject) & (clip_test.str.endswith(clip))
                
                if np.sum(mask) > 0:
                    acc = accuracy_score(y_test[mask], y_pred[mask])
                    count = np.sum(mask)
                    
                    clip_results.append({
                        'Subject': subject,
                        'Clip': clip,
                        'Accuracy (%)': acc * 100,
                        'Test Samples': count,
                        'Errors': int(count * (1 - acc))
                    })
                    
                    if len(subject_clips) > 1:
                        print(f"  {clip:10s}: {acc*100:5.2f}% ({count} samples)")
        
        df_clip_results = pd.DataFrame(clip_results)
        
        # ============================================================
        # ANALYSIS 3: Confusion Matrix
        # ============================================================
        print("\n" + "="*70)
        print("ANALYSIS 3: INTER-SUBJECT CONFUSION")
        print("="*70 + "\n")
        
        cm = confusion_matrix(y_test, y_pred, labels=sorted(y_test.unique()))
        subjects = sorted(y_test.unique())
        
        print("Confusion pairs (Subject A → wrongly as Subject B):")
        for i, subj_a in enumerate(subjects):
            for j, subj_b in enumerate(subjects):
                if i != j and cm[i, j] > 0:
                    pct = cm[i, j] / np.sum(cm[i, :]) * 100
                    print(f"  {subj_a} → {subj_b}: {cm[i, j]} errors ({pct:.1f}%)")
        
        # ============================================================
        # Save Results
        # ============================================================
        Path('results').mkdir(exist_ok=True)
        
        df_subject_results.to_csv('results/per_subject_accuracy.csv', index=False)
        df_clip_results.to_csv('results/per_clip_accuracy.csv', index=False)
        
        print("\n Detailed results saved to results/ folder")
        
        # Create comprehensive visualization
        self._create_comparison_plots(
            df_subject_results, 
            df_clip_results, 
            cm, 
            subjects,
            overall_acc
        )
        
        return {
            'overall_accuracy': overall_acc,
            'subject_results': df_subject_results,
            'clip_results': df_clip_results,
            'confusion_matrix': cm
        }
    
    def _create_comparison_plots(self, df_subj, df_clip, cm, subjects, overall_acc):
        """Create comprehensive comparison visualization."""
        
        fig = plt.figure(figsize=(16, 12))
        gs = fig.add_gridspec(2, 2, hspace=0.3, wspace=0.3)
        
        # Plot 1: Per-subject accuracy bars
        ax1 = fig.add_subplot(gs[0, 0])
        bars = ax1.bar(df_subj['Subject'], df_subj['Accuracy (%)'], 
                      color='steelblue', alpha=0.8, edgecolor='black')
        ax1.axhline(y=overall_acc*100, color='red', linestyle='--', 
                   label=f'Overall: {overall_acc*100:.1f}%', linewidth=2)
        ax1.set_xlabel('Subject', fontsize=12, fontweight='bold')
        ax1.set_ylabel('Accuracy (%)', fontsize=12, fontweight='bold')
        ax1.set_title('Per-Subject Classification Accuracy', 
                     fontsize=14, fontweight='bold')
        ax1.set_ylim(0, 105)
        ax1.legend(fontsize=10)
        ax1.grid(axis='y', alpha=0.3)
        
        # Add value labels
        for bar in bars:
            height = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2., height + 1,
                    f'{height:.1f}%', ha='center', va='bottom', fontsize=10)
        
        # Plot 2: Per-clip heatmap
        ax2 = fig.add_subplot(gs[0, 1])
        
        if not df_clip.empty and len(df_clip['Clip'].unique()) > 1:
            pivot = df_clip.pivot(index='Subject', columns='Clip', values='Accuracy (%)')
            sns.heatmap(pivot, annot=True, fmt='.1f', cmap='RdYlGn', 
                       vmin=0, vmax=100, ax=ax2, 
                       cbar_kws={'label': 'Accuracy (%)'})
            ax2.set_title('Per-Clip Accuracy Heatmap\n(Shows Intra-Subject Consistency)', 
                         fontsize=14, fontweight='bold')
            ax2.set_xlabel('Video Clip', fontsize=12, fontweight='bold')
            ax2.set_ylabel('Subject', fontsize=12, fontweight='bold')
        else:
            ax2.text(0.5, 0.5, 'Per-clip analysis requires\nmultiple clips per subject', 
                    ha='center', va='center', fontsize=12)
            ax2.set_title('Per-Clip Accuracy Heatmap', fontsize=14, fontweight='bold')
        
        # Plot 3: Confusion matrix
        ax3 = fig.add_subplot(gs[1, 0])
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=subjects, yticklabels=subjects, ax=ax3,
                   cbar_kws={'label': 'Count'})
        ax3.set_title('Confusion Matrix\n(Inter-Subject Confusions)', 
                     fontsize=14, fontweight='bold')
        ax3.set_xlabel('Predicted', fontsize=12, fontweight='bold')
        ax3.set_ylabel('Actual', fontsize=12, fontweight='bold')
        
        # Plot 4: Sample distribution
        ax4 = fig.add_subplot(gs[1, 1])
        sample_counts = df_subj.set_index('Subject')['Test Samples']
        bars = ax4.bar(sample_counts.index, sample_counts.values, 
                      color='coral', alpha=0.8, edgecolor='black')
        ax4.set_xlabel('Subject', fontsize=12, fontweight='bold')
        ax4.set_ylabel('Number of Test Samples', fontsize=12, fontweight='bold')
        ax4.set_title('Test Sample Distribution', fontsize=14, fontweight='bold')
        ax4.grid(axis='y', alpha=0.3)
        
        # Add value labels
        for bar in bars:
            height = bar.get_height()
            ax4.text(bar.get_x() + bar.get_width()/2., height + 0.5,
                    f'{int(height)}', ha='center', va='bottom', fontsize=10)
        
        plt.savefig('results/comprehensive_analysis.png', dpi=300, bbox_inches='tight')
        print("\n Comprehensive analysis saved: results/comprehensive_analysis.png")
        plt.close()
    
    def _show_feature_importance(self, X, top_n=20):
        """Show most important features for Random Forest."""
        importances = self.model.feature_importances_
        indices = np.argsort(importances)[::-1][:top_n]
        
        print(f"\nTop {top_n} Most Important Features:")
        for i, idx in enumerate(indices, 1):
            print(f"{i}. {X.columns[idx]}: {importances[idx]:.4f}")
        
        # Plot
        plt.figure(figsize=(10, 6))
        plt.bar(range(top_n), importances[indices])
        plt.xticks(range(top_n), [X.columns[i] for i in indices], 
                  rotation=45, ha='right', fontsize=9)
        plt.xlabel('Feature', fontsize=12)
        plt.ylabel('Importance', fontsize=12)
        plt.title('Top Feature Importances', fontsize=14)
        plt.tight_layout()
        plt.savefig('results/feature_importance.png', dpi=300, bbox_inches='tight')
        print("Feature importance plot saved: results/feature_importance.png")
    
    def _plot_confusion_matrix(self, y_true, y_pred):
        """Plot confusion matrix."""
        cm = confusion_matrix(y_true, y_pred)
        
        plt.figure(figsize=(10, 8))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                    xticklabels=np.unique(y_true),
                    yticklabels=np.unique(y_true))
        plt.xlabel('Predicted', fontsize=12)
        plt.ylabel('Actual', fontsize=12)
        plt.title('Confusion Matrix', fontsize=14)
        plt.tight_layout()
        plt.savefig('results/confusion_matrix.png', dpi=300, bbox_inches='tight')
        print("Confusion matrix saved: results/confusion_matrix.png")
    
    def cross_validate(self, X, y, cv=5):
        """
        NEW: Perform k-fold cross-validation to detect overfitting.
        
        Args:
            X: Features
            y: Labels
            cv: Number of folds (default 5)
        
        Returns:
            Dictionary with CV results
        """
        from sklearn.model_selection import cross_val_score, cross_validate
        
        print("\n" + "="*70)
        print(f"CROSS-VALIDATION ({cv}-Fold)")
        print("="*70 + "\n")
        
        # Scale data
        X_scaled = self.scaler.fit_transform(X)
        
        # Perform cross-validation
        scoring = ['accuracy', 'precision_macro', 'recall_macro', 'f1_macro']
        cv_results = cross_validate(
            self.model, X_scaled, y, 
            cv=cv, 
            scoring=scoring,
            return_train_score=True,
            n_jobs=-1
        )
        
        # Calculate statistics
        results = {
            'train_acc_mean': np.mean(cv_results['train_accuracy']) * 100,
            'train_acc_std': np.std(cv_results['train_accuracy']) * 100,
            'test_acc_mean': np.mean(cv_results['test_accuracy']) * 100,
            'test_acc_std': np.std(cv_results['test_accuracy']) * 100,
            'train_scores': cv_results['train_accuracy'] * 100,
            'test_scores': cv_results['test_accuracy'] * 100
        }
        
        # Print results
        print(f"Training Accuracy:   {results['train_acc_mean']:.2f}% (±{results['train_acc_std']:.2f}%)")
        print(f"Validation Accuracy: {results['test_acc_mean']:.2f}% (±{results['test_acc_std']:.2f}%)")
        print(f"Difference:          {results['train_acc_mean'] - results['test_acc_mean']:.2f}%")
        
        # Individual fold results
        print(f"\nPer-Fold Results:")
        for i in range(cv):
            print(f"  Fold {i+1}: Train={results['train_scores'][i]:.2f}%, "
                  f"Val={results['test_scores'][i]:.2f}%")
        
        # Interpretation
        gap = results['train_acc_mean'] - results['test_acc_mean']
        std = results['test_acc_std']
        
        print(f"\n{'='*70}")
        print("CROSS-VALIDATION INTERPRETATION")
        print(f"{'='*70}\n")
        
        # Plot CV results
        self._plot_cv_results(results, cv)
        
        return results
    
    def _plot_cv_results(self, results, cv):
        """Plot cross-validation results."""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
        
        # Plot 1: Train vs Validation per fold
        folds = np.arange(1, cv + 1)
        
        ax1.plot(folds, results['train_scores'], 'o-', 
                label='Training', linewidth=2, markersize=8, color='blue')
        ax1.plot(folds, results['test_scores'], 's-', 
                label='Validation', linewidth=2, markersize=8, color='red')
        
        ax1.axhline(y=results['train_acc_mean'], color='blue', 
                   linestyle='--', alpha=0.5, label=f"Train Mean: {results['train_acc_mean']:.1f}%")
        ax1.axhline(y=results['test_acc_mean'], color='red', 
                   linestyle='--', alpha=0.5, label=f"Val Mean: {results['test_acc_mean']:.1f}%")
        
        ax1.fill_between(folds, 
                        results['test_acc_mean'] - results['test_acc_std'],
                        results['test_acc_mean'] + results['test_acc_std'],
                        alpha=0.2, color='red')
        
        ax1.set_xlabel('Fold', fontsize=12, fontweight='bold')
        ax1.set_ylabel('Accuracy (%)', fontsize=12, fontweight='bold')
        ax1.set_title('Cross-Validation: Train vs Validation Accuracy', 
                     fontsize=14, fontweight='bold')
        ax1.legend(fontsize=9)
        ax1.grid(True, alpha=0.3)
        ax1.set_xticks(folds)
        ax1.set_ylim(0, 105)
        
        # Plot 2: Overfitting gap per fold
        gaps = results['train_scores'] - results['test_scores']
        colors = ['red' if g > 10 else 'orange' if g > 5 else 'green' for g in gaps]
        
        bars = ax2.bar(folds, gaps, color=colors, alpha=0.7, edgecolor='black')
        ax2.axhline(y=0, color='black', linestyle='-', linewidth=1)
        ax2.axhline(y=10, color='red', linestyle='--', alpha=0.5, 
                   label='High overfitting (>10%)')
        ax2.axhline(y=5, color='orange', linestyle='--', alpha=0.5, 
                   label='Moderate (>5%)')
        
        ax2.set_xlabel('Fold', fontsize=12, fontweight='bold')
        ax2.set_ylabel('Train - Validation Gap (%)', fontsize=12, fontweight='bold')
        ax2.set_title('Overfitting Gap per Fold', fontsize=14, fontweight='bold')
        ax2.legend(fontsize=9)
        ax2.grid(True, alpha=0.3, axis='y')
        ax2.set_xticks(folds)
        
        # Add value labels on bars
        for i, (bar, gap) in enumerate(zip(bars, gaps)):
            height = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width()/2., height + 0.5,
                    f'{gap:.1f}%', ha='center', va='bottom', fontsize=9)
        
        plt.tight_layout()
        plt.savefig('results/cross_validation_analysis.png', dpi=300, bbox_inches='tight')
        print(" Cross-validation plot saved: results/cross_validation_analysis.png")
        plt.close()
    
    def plot_learning_curves(self, X, y, cv=5):
        """
        NEW: Plot learning curves to diagnose overfitting/underfitting.
        Shows how performance changes with training set size.
        """
        from sklearn.model_selection import learning_curve
        
        print("\n" + "="*70)
        print("LEARNING CURVE ANALYSIS")
        print("="*70 + "\n")
        
        X_scaled = self.scaler.fit_transform(X)
        
        # Define training set sizes to test
        train_sizes = np.linspace(0.1, 1.0, 10)
        train_sizes_abs, train_scores, val_scores = learning_curve(
            self.model, X_scaled, y,
            train_sizes=train_sizes,
            cv=cv,
            scoring='accuracy',
            n_jobs=-1,
            shuffle=True,
            random_state=42
        )
        
        # Calculate mean and std
        train_mean = np.mean(train_scores, axis=1) * 100
        train_std = np.std(train_scores, axis=1) * 100
        val_mean = np.mean(val_scores, axis=1) * 100
        val_std = np.std(val_scores, axis=1) * 100
        
        print(" Learning curves computed!\n")
        
        # Diagnosis
        final_gap = train_mean[-1] - val_mean[-1]
        val_trend = val_mean[-1] - val_mean[-3]  # Last 3 points trend
        
        print(f"{'='*70}")
        print("LEARNING CURVE DIAGNOSIS")
        print(f"{'='*70}")
        print(f"Final train accuracy: {train_mean[-1]:.2f}%")
        print(f"Final validation accuracy: {val_mean[-1]:.2f}%")
        print(f"Gap: {final_gap:.2f}%")
        print(f"Validation trend: {val_trend:+.2f}% (last 30% of data)")
        print(f"{'='*70}\n")
        
        # Plot
        self._plot_learning_curve(train_sizes_abs, train_mean, train_std, 
                                  val_mean, val_std)
    
    def _plot_learning_curve(self, train_sizes, train_mean, train_std, 
                            val_mean, val_std):
        """Plot learning curves."""
        plt.figure(figsize=(10, 6))
        
        # Training curve
        plt.plot(train_sizes, train_mean, 'o-', color='blue', 
                label='Training accuracy', linewidth=2, markersize=6)
        plt.fill_between(train_sizes, train_mean - train_std, train_mean + train_std,
                        alpha=0.2, color='blue')
        
        # Validation curve
        plt.plot(train_sizes, val_mean, 's-', color='red', 
                label='Validation accuracy', linewidth=2, markersize=6)
        plt.fill_between(train_sizes, val_mean - val_std, val_mean + val_std,
                        alpha=0.2, color='red')
        
        # Add annotations
        plt.axhline(y=90, color='green', linestyle='--', alpha=0.3, 
                   label='Target: 90%')
        
        # Gap annotation
        final_gap = train_mean[-1] - val_mean[-1]
        plt.annotate(f'Gap: {final_gap:.1f}%', 
                    xy=(train_sizes[-1], (train_mean[-1] + val_mean[-1])/2),
                    xytext=(train_sizes[-3], (train_mean[-1] + val_mean[-1])/2),
                    arrowprops=dict(arrowstyle='->', color='black', lw=1.5),
                    fontsize=11, fontweight='bold')
        
        plt.xlabel('Training Set Size (samples)', fontsize=12, fontweight='bold')
        plt.ylabel('Accuracy (%)', fontsize=12, fontweight='bold')
        plt.title('Learning Curves: Overfitting Diagnosis', 
                 fontsize=14, fontweight='bold')
        plt.legend(loc='lower right', fontsize=11)
        plt.grid(True, alpha=0.3)
        plt.ylim(0, 105)
        
        plt.tight_layout()
        plt.savefig('results/learning_curves.png', dpi=300, bbox_inches='tight')
        print(" Learning curves saved: results/learning_curves.png")
        plt.close()


def run_closed_set_experiment(feature_dir='features', run_full_analysis=True):
    """
    Run closed-set identification experiment with overfitting checks.
    
    Args:
        feature_dir: Directory with feature CSV files
        run_full_analysis: If True, runs cross-validation and learning curves
                          (takes 2-3 extra minutes but provides complete analysis)
    """
    print("="*70)
    print("CLOSED-SET IDENTIFICATION EXPERIMENT")
    print("="*70)
    
    # Initialize classifier
    classifier = GaitClassifier(classifier_type='random_forest')
    
    # Load data
    df = classifier.load_data(feature_dir)
    
    # Check if we have enough data for full analysis
    if len(df) < 50 and run_full_analysis:
        print("\n  Limited data detected. Skipping learning curves for speed.")
        print("   (Learning curves work best with 100+ samples)")
        run_full_analysis = False
    
    X, y = classifier.prepare_data(df)
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # Train with overfitting check
    classifier.train(X_train, y_train, check_overfitting=True)
    
    # Evaluate with overfitting analysis
    accuracy, predictions = classifier.evaluate(X_test, y_test, X_train, y_train)
    
    if run_full_analysis:
        
        # Cross-validation (detects overfitting across multiple splits)
        cv_results = classifier.cross_validate(X, y, cv=5)
        
        # Learning curves (shows if more data would help)
        classifier.plot_learning_curves(X, y, cv=5)
    else:
        cv_results = None
    
    # Run detailed per-subject/per-clip analysis
    print("\n Running detailed per-subject and per-clip analysis...")
    results = classifier.detailed_analysis(df)
    
    # Add overfitting metrics to results
    if cv_results:
        results['overfitting_analysis'] = {
            'train_test_gap': cv_results['train_acc_mean'] - cv_results['test_acc_mean'],
            'cv_std': cv_results['test_acc_std']
        }
    else:
        results['overfitting_analysis'] = None
    
    # Create summary report
    create_markdown_summary(results, run_full_analysis)
    
    return classifier, results['overall_accuracy']


def create_markdown_summary(results, include_cv=True):
    """Generate markdown summary for dissertation."""
    
    summary = f"""# Gait Recognition Performance Analysis

## Overall Performance
- **Overall Accuracy**: {results['overall_accuracy']*100:.2f}%
- **Number of Subjects**: {len(results['subject_results'])}
- **Total Test Samples**: {results['subject_results']['Test Samples'].sum()}

## Per-Subject Results

| Subject | Accuracy (%) | Test Samples | Errors |
|---------|--------------|--------------|--------|
"""
    
    for _, row in results['subject_results'].iterrows():
        summary += f"| {row['Subject']} | {row['Accuracy (%)']:.2f} | {row['Test Samples']} | {row['Errors']} |\n"
    
    if not results['clip_results'].empty:
        summary += f"""
## Per-Clip Results (Intra-Subject Analysis)

| Subject | Clip | Accuracy (%) | Test Samples | Errors |
|---------|------|--------------|--------------|--------|
"""
        
        for _, row in results['clip_results'].iterrows():
            summary += f"| {row['Subject']} | {row['Clip']} | {row['Accuracy (%)']:.2f} | {row['Test Samples']} | {row['Errors']} |\n"
    
    # Add overfitting analysis section
    if include_cv and results.get('overfitting_analysis'):
        ov_data = results['overfitting_analysis']
        if ov_data['train_test_gap'] is not None:
            summary += f"""
## Overfitting/Underfitting Analysis

### Cross-Validation Results
- **Train-Validation Gap**: {ov_data['train_test_gap']:.2f}%
- **Validation Std Dev**: ±{ov_data['cv_std']:.2f}%

### Interpretation
"""
            gap = ov_data['train_test_gap']
            if gap > 15:
                summary += """
**Status**:  HIGH OVERFITTING DETECTED

The model shows significant overfitting with a large gap between training and validation accuracy. This indicates the model is memorizing training data rather than learning generalizable patterns.

**Recommendations**:
- Collect more training data (more subjects or longer videos)
- Reduce model complexity (decrease max_depth)
- Increase regularization parameters
"""
            elif gap > 7:
                summary += """
**Status**:  MODERATE OVERFITTING

The model shows some overfitting but within acceptable ranges for biometric systems. The gap between training and validation is moderate.

**Recommendations**:
- Monitor performance with additional data
- Consider slight regularization adjustments
"""
            else:
                summary += """
**Status**:  GOOD GENERALIZATION

The model shows healthy generalization with minimal gap between training and validation accuracy. This indicates the model learns meaningful patterns rather than memorizing data.
"""
    
    summary += f"""
## Key Findings

1. **Inter-Subject Discrimination**: The classifier achieves **{results['overall_accuracy']*100:.2f}%** accuracy in distinguishing between different subjects.

2. **Subject-Specific Performance**: Performance varies across subjects, suggesting some individuals have more distinctive gait patterns.

3. **Model Generalization**: {'The model demonstrates good generalization to unseen data.' if include_cv and results.get('overfitting_analysis', {}).get('train_test_gap', 100) < 7 else 'Model performance should be monitored for overfitting.'}

4. **Privacy Implications**: The high accuracy confirms that sharing egocentric videos poses a privacy risk.

## Figures Generated

1. `comprehensive_analysis.png` - Per-subject and per-clip performance
2. `confusion_matrix.png` - Inter-subject confusion analysis
3. `feature_importance.png` - Most discriminative features
"""
    
    if include_cv:
        summary += """4. `cross_validation_analysis.png` - Overfitting detection across folds
5. `learning_curves.png` - Model performance vs training set size
"""
    
    Path('results').mkdir(exist_ok=True)
    with open('results/ANALYSIS_SUMMARY.md', 'w', encoding='utf-8') as f:
        f.write(summary)
    
    print("\n Markdown summary saved: results/ANALYSIS_SUMMARY.md")


if __name__ == "__main__":
    # Run closed-set experiment with full overfitting analysis
    classifier, accuracy = run_closed_set_experiment(run_full_analysis=True)
    
    print("\n" + "="*70)
    print(f"FINAL RESULT: {accuracy*100:.2f}% accuracy")
    print("="*70)
    