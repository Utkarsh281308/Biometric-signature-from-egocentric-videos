"""
Groups the 224 aggregated feature importances back to the 11 base descriptors
and the inter-cycle group, then plots a clean bar chart for the dissertation.
"""

import os
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler

# ── 1. Load all feature CSVs ────────────────────────────────────────────────
feature_dir = 'features'
all_data = []

for filename in os.listdir(feature_dir):
    if not filename.endswith('_gait_features.csv'):
        continue
    subject_match = re.search(r'subject(\d+)', filename)
    subject_id = f'subject{subject_match.group(1)}' if subject_match else 'unknown'
    df = pd.read_csv(os.path.join(feature_dir, filename))
    df['subject_id'] = subject_id
    all_data.append(df)

combined = pd.concat(all_data, ignore_index=True)

# ── 2. Prepare X, y ─────────────────────────────────────────────────────────
drop_cols = ['subject_id', 'video_clip', 'clip_id', 'source_file']
feature_cols = [c for c in combined.columns if c not in drop_cols]
X = combined[feature_cols].fillna(0)
y = combined['subject_id']

# ── 3. Train Random Forest (same settings as main classifier) ───────────────
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

rf = RandomForestClassifier(
    n_estimators=100,
    max_depth=4,
    min_samples_split=20,
    min_samples_leaf=10,
    random_state=42,
    n_jobs=-1
)
rf.fit(X_scaled, y)
importances = rf.feature_importances_

# ── 4. Map each column name → base descriptor ───────────────────────────────
# Column names look like: cycle0_mean_vx_mean, cycle2_std_vy_std,
#                         inter_cycle_vx_std, inter_cycle_vy_range, etc.

BASE_DESCRIPTORS = [
    'mean_vx', 'mean_vy',
    'median_vx', 'median_vy',
    'mean_magnitude', 'std_magnitude', 'max_magnitude',
    'std_vx', 'std_vy',
    'flow_asymmetry',
    'vertical_variance',
]

# Pretty labels matching the dissertation table
LABELS = {
    'mean_vx':          r'$\bar{v}_x$ (mean horiz. flow)',
    'mean_vy':          r'$\bar{v}_y$ (mean vert. flow)',
    'median_vx':        r'$\tilde{v}_x$ (median horiz.)',
    'median_vy':        r'$\tilde{v}_y$ (median vert.)',
    'mean_magnitude':   r'$\bar{m}$ (mean magnitude)',
    'std_magnitude':    r'$\sigma_m$ (std magnitude)',
    'max_magnitude':    r'$m_{\max}$ (max magnitude)',
    'std_vx':           r'$\sigma_{v_x}$ (std horiz.)',
    'std_vy':           r'$\sigma_{v_y}$ (std vert.)',
    'flow_asymmetry':   r'$A$ (L-R asymmetry)',
    'vertical_variance':r'$\mathrm{Var}(v_y)$ (vert. variance)',
    'inter_cycle':      r'$\psi$ (inter-cycle)',
}

grouped = {k: 0.0 for k in list(BASE_DESCRIPTORS) + ['inter_cycle']}

for col, imp in zip(feature_cols, importances):
    if col.startswith('inter_cycle'):
        grouped['inter_cycle'] += imp
    else:
        for base in BASE_DESCRIPTORS:
            if base in col:
                grouped[base] += imp
                break

# ── 5. Plot ──────────────────────────────────────────────────────────────────
keys   = list(grouped.keys())
values = [grouped[k] for k in keys]
labels = [LABELS[k] for k in keys]

# Sort descending
order  = np.argsort(values)[::-1]
keys   = [keys[i]   for i in order]
values = [values[i] for i in order]
labels = [labels[i] for i in order]

fig, ax = plt.subplots(figsize=(10, 5))
bars = ax.bar(range(len(keys)), values, color='steelblue', edgecolor='white')

ax.set_xticks(range(len(keys)))
ax.set_xticklabels(labels, rotation=40, ha='right', fontsize=10)
ax.set_ylabel('Summed Feature Importance', fontsize=12)
ax.set_title('Base Descriptor Importance (Random Forest, summed across cycles)',
             fontsize=13)
ax.yaxis.grid(True, alpha=0.3)
ax.set_axisbelow(True)

# Annotate bars with percentage
total = sum(values)
for bar, val in zip(bars, values):
    ax.text(bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.0005,
            f'{val/total*100:.1f}%',
            ha='center', va='bottom', fontsize=8)

plt.tight_layout()
Path('results').mkdir(exist_ok=True)
plt.savefig('results/base_feature_importance.png', dpi=300, bbox_inches='tight')
print("Saved: results/base_feature_importance.png")
plt.show()
