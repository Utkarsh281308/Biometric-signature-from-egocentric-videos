import os
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

class DecisionTreeGaitClassifier:
    """
    Decision Tree classifier for person identification from gait features.
    NOW WITH: Per-subject and per-clip analysis + Overfitting detection!
    """
    
    def __init__(self, max_depth=None, min_samples_split=2, min_samples_leaf=1, 
                 criterion='gini', max_features=None):
        """
        Args:
            max_depth: Maximum depth of tree (None = unlimited, PRONE TO OVERFITTING!)
            min_samples_split: Minimum samples required to split a node
            min_samples_leaf: Minimum samples required at leaf node
            criterion: Split quality measure ('gini' or 'entropy')
            max_features: Number of features to consider for best split
        """
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.criterion = criterion
        self.max_features = max_features
        self.scaler = StandardScaler()  # Optional for decision trees
        
        self.model = DecisionTreeClassifier(
            max_depth=max_depth,
            min_samples_split=min_samples_split,
            min_samples_leaf=min_samples_leaf,
            criterion=criterion,
            max_features=max_features,
            random_state=42
        )
        
        print(f"Initialized Decision Tree with max_depth={max_depth}, "
              f"min_samples_split={min_samples_split}, criterion={criterion}")
    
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
        """Train the Decision Tree classifier."""
        # Note: Decision trees don't require scaling, but we keep scaler for consistency
        X_train_scaled = self.scaler.fit_transform(X_train)
        
        print(f"\nTraining Decision Tree (max_depth={self.max_depth})...")
        self.model.fit(X_train, y_train)  # Use unscaled data for better interpretability
        print("Training complete!")
        
        if check_overfitting:
            train_acc = self.model.score(X_train, y_train)
            print(f"\n Train Accuracy: {train_acc*100:.2f}%")
            if train_acc > 0.98:
                print("     WARNING: Very high training accuracy suggests overfitting!")
                print("   Consider: reducing max_depth or increasing min_samples_split/leaf")
        
        # Tree statistics
        print(f"\nTree Statistics:")
        print(f"  Tree depth: {self.model.get_depth()}")
        print(f"  Number of leaves: {self.model.get_n_leaves()}")
        print(f"  Number of nodes: {self.model.tree_.node_count}")
        
        if self.max_depth is None or self.model.get_depth() >= 15:
            print(f"   Tree is very deep! High overfitting risk.")
    
    def evaluate(self, X_test, y_test, X_train=None, y_train=None):
        """Evaluate the classifier."""
        y_pred = self.model.predict(X_test)
        test_accuracy = accuracy_score(y_test, y_pred)
        
        print(f"\n{'='*50}")
        print(f"Test Accuracy: {test_accuracy*100:.2f}%")
        print(f"{'='*50}")
        
        if X_train is not None and y_train is not None:
            train_accuracy = accuracy_score(y_train, self.model.predict(X_train))
            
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
        plt.title(f'Decision Tree (depth={self.model.get_depth()}): Confusion Matrix', fontsize=14)
        plt.tight_layout()
        
        Path('results').mkdir(exist_ok=True)
        plt.savefig('results/decision_tree_confusion_matrix.png', dpi=300, bbox_inches='tight')
        print("Decision Tree confusion matrix saved: results/decision_tree_confusion_matrix.png")
        plt.close()
    
    def plot_feature_importance(self, X, top_n=20):
        """Show feature importance based on Gini importance or entropy."""
        importances = self.model.feature_importances_
        indices = np.argsort(importances)[::-1][:top_n]
        
        print(f"\n{'='*70}")
        print(f"Top {top_n} Most Important Features (by {self.criterion}):")
        print(f"{'='*70}")
        for i, idx in enumerate(indices, 1):
            print(f"{i:2d}. {X.columns[idx]:30s}: {importances[idx]:.4f}")
        
        # Plot
        plt.figure(figsize=(10, 6))
        plt.bar(range(top_n), importances[indices], color='forestgreen', alpha=0.8, edgecolor='black')
        plt.xticks(range(top_n), [X.columns[i] for i in indices], 
                  rotation=45, ha='right', fontsize=9)
        plt.xlabel('Feature', fontsize=12, fontweight='bold')
        plt.ylabel(f'Importance ({self.criterion})', fontsize=12, fontweight='bold')
        plt.title(f'Decision Tree: Top {top_n} Feature Importances', fontsize=14, fontweight='bold')
        plt.grid(axis='y', alpha=0.3)
        plt.tight_layout()
        
        Path('results').mkdir(exist_ok=True)
        plt.savefig('results/decision_tree_feature_importance.png', dpi=300, bbox_inches='tight')
        print("\n Feature importance plot saved: results/decision_tree_feature_importance.png")
        plt.close()
    
    def depth_analysis(self, X, y, depth_range=range(1, 21), cv=5):
        """
        Analyze different max_depth values to find optimal tree depth.
        Critical for preventing overfitting!
        """
        from sklearn.model_selection import cross_val_score
        
        print("\n" + "="*70)
        print("TREE DEPTH ANALYSIS (Finding Optimal max_depth)")
        print("="*70 + "\n")
        
        train_scores = []
        val_scores = []
        val_std = []
        tree_sizes = []
        
        for depth in depth_range:
            tree_temp = DecisionTreeClassifier(
                max_depth=depth,
                min_samples_split=self.min_samples_split,
                min_samples_leaf=self.min_samples_leaf,
                criterion=self.criterion,
                random_state=42
            )
            
            # Cross-validation scores
            cv_scores = cross_val_score(tree_temp, X, y, cv=cv, scoring='accuracy')
            
            # Training score and tree size
            tree_temp.fit(X, y)
            train_score = tree_temp.score(X, y)
            tree_size = tree_temp.get_n_leaves()
            
            train_scores.append(train_score)
            val_scores.append(cv_scores.mean())
            val_std.append(cv_scores.std())
            tree_sizes.append(tree_size)
            
            gap = (train_score - cv_scores.mean()) * 100
            print(f"depth={depth:2d}: Train={train_score*100:.2f}%, "
                  f"Val={cv_scores.mean()*100:.2f}% (±{cv_scores.std()*100:.2f}%), "
                  f"Gap={gap:5.2f}%, Leaves={tree_size}")
        
        optimal_idx = np.argmax(val_scores)
        optimal_depth = list(depth_range)[optimal_idx]
        
        print(f"\n Optimal max_depth = {optimal_depth} with {val_scores[optimal_idx]*100:.2f}% validation accuracy")
        print(f"  (Tree will have {tree_sizes[optimal_idx]} leaves)")
        
        # Plot
        self._plot_depth_analysis(list(depth_range), train_scores, val_scores, 
                                 val_std, tree_sizes, optimal_depth)
        
        return optimal_depth
    
    def _plot_depth_analysis(self, depth_range, train_scores, val_scores, val_std, 
                            tree_sizes, optimal_depth):
        """Plot depth analysis."""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
        
        # Plot 1: Accuracy vs depth
        train_pct = [s * 100 for s in train_scores]
        val_pct = [s * 100 for s in val_scores]
        std_pct = [s * 100 for s in val_std]
        
        ax1.plot(depth_range, train_pct, 'o-', linewidth=2, markersize=6, 
                color='blue', label='Training Accuracy')
        ax1.plot(depth_range, val_pct, 's-', linewidth=2, markersize=6, 
                color='red', label='Validation Accuracy')
        
        ax1.fill_between(depth_range, 
                        np.array(val_pct) - np.array(std_pct),
                        np.array(val_pct) + np.array(std_pct),
                        alpha=0.2, color='red')
        
        ax1.axvline(x=optimal_depth, color='green', linestyle='--', linewidth=2, 
                   label=f'Optimal depth={optimal_depth}')
        
        ax1.set_xlabel('Max Depth', fontsize=12, fontweight='bold')
        ax1.set_ylabel('Accuracy (%)', fontsize=12, fontweight='bold')
        ax1.set_title('Decision Tree: Accuracy vs Depth', fontsize=14, fontweight='bold')
        ax1.legend(fontsize=10)
        ax1.grid(True, alpha=0.3)
        ax1.set_xticks(depth_range[::2])
        
        # Plot 2: Tree size vs depth
        ax2.plot(depth_range, tree_sizes, 'o-', linewidth=2, markersize=6, color='purple')
        ax2.axvline(x=optimal_depth, color='green', linestyle='--', linewidth=2, 
                   label=f'Optimal depth={optimal_depth}')
        
        ax2.set_xlabel('Max Depth', fontsize=12, fontweight='bold')
        ax2.set_ylabel('Number of Leaves', fontsize=12, fontweight='bold')
        ax2.set_title('Decision Tree: Complexity vs Depth', fontsize=14, fontweight='bold')
        ax2.legend(fontsize=10)
        ax2.grid(True, alpha=0.3)
        ax2.set_xticks(depth_range[::2])
        
        plt.tight_layout()
        
        Path('results').mkdir(exist_ok=True)
        plt.savefig('results/decision_tree_depth_analysis.png', dpi=300, bbox_inches='tight')
        print("Depth analysis plot saved: results/decision_tree_depth_analysis.png")
        plt.close()


def run_decision_tree_experiment(feature_dir='features', max_depth=None, 
                                 min_samples_split=2, min_samples_leaf=1,
                                 criterion='gini', optimize_depth=False):
    """Run Decision Tree classification experiment."""
    print("="*70)
    print("DECISION TREE GAIT CLASSIFICATION EXPERIMENT")
    print("="*70)
    
    classifier = DecisionTreeGaitClassifier(
        max_depth=max_depth,
        min_samples_split=min_samples_split,
        min_samples_leaf=min_samples_leaf,
        criterion=criterion
    )
    
    df = classifier.load_data(feature_dir)
    X, y = classifier.prepare_data(df)
    
    # Optionally find optimal depth
    if optimize_depth:
        optimal_depth = classifier.depth_analysis(X, y, depth_range=range(1, 21))
        classifier = DecisionTreeGaitClassifier(
            max_depth=optimal_depth,
            min_samples_split=min_samples_split,
            min_samples_leaf=min_samples_leaf,
            criterion=criterion
        )
        print(f"\nUsing optimal max_depth={optimal_depth}")
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    classifier.train(X_train, y_train)
    accuracy, predictions = classifier.evaluate(X_test, y_test, X_train, y_train)
    
    # Show feature importance
    classifier.plot_feature_importance(X_train, top_n=20)
    
    return classifier, accuracy


if __name__ == "__main__":
    # Run with depth optimization
    # RECOMMENDED: Use max_depth constraint to prevent overfitting!
    classifier, accuracy = run_decision_tree_experiment(
        max_depth=10,  # Set to None for unlimited depth (NOT recommended)
        min_samples_split=10,  # Increase to prevent overfitting
        min_samples_leaf=5,    # Increase to prevent overfitting
        criterion='gini',
        optimize_depth=True  # Set to True to find optimal depth
    )
    print(f"\nDecision Tree FINAL RESULT: {accuracy*100:.2f}% accuracy")