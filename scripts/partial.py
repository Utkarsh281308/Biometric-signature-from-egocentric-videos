"""
EMERGENCY FIX: Correct the subject IDs in your existing CSV files and retrain.
Run this instead of the full pipeline!
"""

import pandas as pd
from pathlib import Path
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

def fix_subject_ids():
    """Fix the subject_id column in all CSV files."""
    
    print("="*70)
    print("FIXING SUBJECT IDs IN CSV FILES")
    print("="*70 + "\n")
    
    feature_dir = Path('features')
    
    if not feature_dir.exists():
        print("Error: gait_features folder not found!")
        return False
    
    csv_files = list(feature_dir.glob('*.csv'))
    
    if not csv_files:
        print("Error: No CSV files found!")
        return False
    
    print(f"Found {len(csv_files)} CSV files to fix...\n")
    
    fixed_count = 0
    
    for csv_file in csv_files:
        try:
            # Read CSV
            df = pd.read_csv(csv_file)
            
            if 'subject_id' not in df.columns:
                print(f"  Skipping {csv_file.name} (no subject_id column)")
                continue
            
            # Extract proper subject ID from filename
            # person_subject1_clip_0000_gait_features.csv → subject1
            # person_subject2_clip_0001_gait_features.csv → subject2
            
            filename = csv_file.stem
            
            # Method 1: Look for 'subject1' or 'subject2' in filename
            if 'subject1' in filename.lower():
                new_id = 'subject1'
            elif 'subject2' in filename.lower():
                new_id = 'subject2'
            elif 'subject3' in filename.lower():
                new_id = 'subject3'
            elif 'subject4' in filename.lower():
                new_id = 'subject4'
            else:
                # Fallback: try to parse from filename parts
                parts = filename.split('_')
                if len(parts) >= 2:
                    # person_subject1 or person_subject2
                    if 'subject' in parts[1]:
                        new_id = parts[1]
                    else:
                        new_id = parts[0]
                else:
                    new_id = parts[0]
            
            # Update all rows with the correct subject ID
            old_id = df['subject_id'].iloc[0] if len(df) > 0 else 'unknown'
            df['subject_id'] = new_id
            
            # Save back
            df.to_csv(csv_file, index=False)
            
            print(f"  ✓ {csv_file.name}")
            print(f"    Changed: '{old_id}' → '{new_id}'")
            
            fixed_count += 1
        
        except Exception as e:
            print(f"  ✗ Error fixing {csv_file.name}: {e}")
    
    print(f"\n✓ Fixed {fixed_count}/{len(csv_files)} files")
    return True


def train_classifier():
    """Train classifier with fixed data."""
    
    print("\n" + "="*70)
    print("TRAINING CLASSIFIER WITH CORRECTED DATA")
    print("="*70 + "\n")
    
    feature_dir = Path('features')
    
    # Load all CSVs
    all_data = []
    for csv_file in feature_dir.glob('*_gait_features.csv'):
        df = pd.read_csv(csv_file)
        all_data.append(df)
    
    if not all_data:
        print("Error: No feature files found!")
        return
    
    # Combine
    combined_df = pd.concat(all_data, ignore_index=True)
    
    print(f"Loaded {len(all_data)} files")
    print(f"Total clips: {len(combined_df)}")
    
    # Check subjects
    subjects = combined_df['subject_id'].unique()
    print(f"\nSubjects found: {subjects.tolist()}")
    print(f"Number of unique subjects: {len(subjects)}")
    
    if len(subjects) < 2:
        print("\n❌ ERROR: Still only 1 subject detected!")
        print("   Check the CSV files manually. The subject_id column should have different values.")
        
        # Show sample
        print("\nSample of subject_id values:")
        print(combined_df['subject_id'].value_counts())
        return
    
    # Show distribution
    print(f"\nClips per subject:")
    for subj in subjects:
        count = len(combined_df[combined_df['subject_id'] == subj])
        print(f"  {subj}: {count}")
    
    # Prepare data
    X = combined_df.drop(['subject_id', 'clip_id'], axis=1, errors='ignore')
    y = combined_df['subject_id']
    
    # Check for any remaining issues
    print(f"\nFeature matrix shape: {X.shape}")
    print(f"Labels shape: {y.shape}")
    
    # Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    print(f"\nTrain set: {len(X_train)} samples")
    print(f"Test set: {len(X_test)} samples")
    
    # Scale
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Train
    print("\nTraining Random Forest...")
    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=10,
        random_state=42,
        n_jobs=-1
    )
    model.fit(X_train_scaled, y_train)
    print("✓ Training complete!")
    
    # Predict
    y_pred = model.predict(X_test_scaled)
    
    # Evaluate
    accuracy = accuracy_score(y_test, y_pred)
    
    print("\n" + "="*70)
    print("RESULTS")
    print("="*70)
    print(f"\nTest Accuracy: {accuracy*100:.2f}%")
    print(f"\nClassification Report:")
    print(classification_report(y_test, y_pred))
    
    # Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=subjects, yticklabels=subjects)
    plt.xlabel('Predicted', fontsize=12)
    plt.ylabel('Actual', fontsize=12)
    plt.title(f'Confusion Matrix\nAccuracy: {accuracy*100:.2f}%', fontsize=14)
    plt.tight_layout()
    
    Path('results').mkdir(exist_ok=True)
    plt.savefig('results/confusion_matrix_fixed.png', dpi=300, bbox_inches='tight')
    print("\n✓ Confusion matrix saved: results/confusion_matrix_fixed.png")
    plt.close()
    
    # Feature Importance
    importances = model.feature_importances_
    indices = np.argsort(importances)[::-1][:20]
    
    print("\nTop 20 Most Important Features:")
    for i, idx in enumerate(indices, 1):
        print(f"{i:2d}. {X.columns[idx]}: {importances[idx]:.4f}")
    
    plt.figure(figsize=(12, 6))
    plt.bar(range(20), importances[indices])
    plt.xticks(range(20), [X.columns[i] for i in indices], 
               rotation=45, ha='right', fontsize=9)
    plt.xlabel('Feature', fontsize=12)
    plt.ylabel('Importance', fontsize=12)
    plt.title('Top 20 Feature Importances', fontsize=14)
    plt.tight_layout()
    plt.savefig('results/feature_importance_fixed.png', dpi=300, bbox_inches='tight')
    print("✓ Feature importance saved: results/feature_importance_fixed.png")
    plt.close()
    
    # Final summary
    print("\n" + "="*70)
    print("SUMMARY")
    print("="*70)
    print(f"""
Your Results:
  • Accuracy: {accuracy*100:.2f}%
  • Subjects: {len(subjects)}
  • Total clips: {len(combined_df)}
  • Features per clip: {X.shape[1]}

Paper's Results (for comparison):
  • Accuracy: 92.5%
  • Subjects: 32

✓ All results saved in results/ folder
    """)
    
    return accuracy


if __name__ == "__main__":
    print("""
    ╔══════════════════════════════════════════════════════════════════╗
    ║                                                                  ║
    ║              FIX SUBJECT IDs AND RETRAIN                        ║
    ║                                                                  ║
    ╚══════════════════════════════════════════════════════════════════╝
    """)
    
    # Step 1: Fix the CSVs
    success = fix_subject_ids()
    
    if not success:
        print("\nFailed to fix CSV files. Please check the gait_features folder.")
    else:
        # Step 2: Retrain
        train_classifier()