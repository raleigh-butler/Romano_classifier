#!/usr/bin/env python3
"""
Phase 4F: False Negative Penalty Analysis
Comprehensive analysis of different FN costs to understand clinical tradeoffs
Testing FN penalties from 1x to 10x to find optimal sensitivity/specificity balance
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, roc_auc_score, roc_curve, confusion_matrix
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import matplotlib.pyplot as plt
import json
import os
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

print("=" * 80)
print("PHASE 4F: FALSE NEGATIVE PENALTY ANALYSIS")
print("=" * 80)

results_dir = '/Users/raleigh/Desktop/FIG/Romano_classifier/phase4f_fn_penalty_results'
os.makedirs(results_dir, exist_ok=True)

# ============================================================================
# STEP 1: Load Data and Select Top 20 Features
# ============================================================================

def load_and_merge_16s(part1, part2):
    df1 = pd.read_csv(part1, sep='\t')
    df2 = pd.read_csv(part2, sep='\t')
    if not (df1['Sample_ID'] == df2['Sample_ID']).all():
        raise ValueError("16S Sample IDs don't match!")
    metadata_cols = ['Sample_ID', 'Study_2', 'PD_flag']
    feature_cols_2 = [col for col in df2.columns if col not in metadata_cols]
    merged = pd.concat([df1, df2[feature_cols_2]], axis=1)
    return merged

def add_phylogenetic_aggregates(data, taxonomy_file):
    taxonomy = pd.read_csv(taxonomy_file)
    feature_cols = [col for col in data.columns if col not in ['Sample_ID', 'Study_2', 'PD_flag']]
    aggregate_features = {}

    for level, col_name in [('Family', 'Family'), ('Order', 'Order'),
                             ('Class', 'Class'), ('Phylum', 'Phylum')]:
        for taxon in taxonomy[col_name].dropna().unique():
            if taxon in ['Unknown', '']:
                continue
            genera = ['g__' + name for name in taxonomy[taxonomy[col_name] == taxon]['Clean_Name'].tolist()]
            matching_cols = [col for col in feature_cols if col in genera]
            if len(matching_cols) > 0:
                aggregate_features[f'{level}_{taxon}'] = data[matching_cols].sum(axis=1)

    if len(aggregate_features) > 0:
        aggregates_df = pd.DataFrame(aggregate_features, index=data.index)
        data = pd.concat([data, aggregates_df], axis=1)
    return data

print("\nLoading data...")
base_16s = '/Users/raleigh/Desktop/FIG/Romano_classifier/16S/'
data_16s = load_and_merge_16s(
    base_16s + 'WR_16s_P1_romano_2025.tsv',
    base_16s + 'WR_16s_P2_romano_2025.tsv'
)
data_16s = add_phylogenetic_aggregates(
    data_16s,
    '/Users/raleigh/Desktop/FIG/Romano_part8/16s_comprehensive_taxonomy_mapping.csv'
)

# Get top 20 RF × Robustness features
biomarker_file = '/Users/raleigh/Desktop/FIG/Romano_part7/biomarker_metrics_16s.tsv'
biomarkers = pd.read_csv(biomarker_file, sep='\t')
robustness_scores = dict(zip(biomarkers['biomarker'], biomarkers['robustness']))

feature_cols = [col for col in data_16s.columns if col not in ['Sample_ID', 'Study_2', 'PD_flag']]
X = data_16s[feature_cols].values
y = data_16s['PD_flag'].values

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print("\nSelecting top 20 RF × Robustness features...")
rf_temp = RandomForestClassifier(
    n_estimators=200, max_depth=None, min_samples_leaf=5,
    max_features='sqrt', class_weight='balanced',
    random_state=42, n_jobs=-1
)
rf_temp.fit(X_train, y_train)
rf_importances = rf_temp.feature_importances_

def get_score_for_feature(feat, score_dict):
    feat_name = feat.replace('g__', '') if feat.startswith('g__') else feat
    return score_dict.get(feat_name, 0.0)

combined_scores = []
for feat, rf_imp in zip(feature_cols, rf_importances):
    wr = get_score_for_feature(feat, robustness_scores)
    combined = rf_imp * (1 + wr)
    combined_scores.append((feat, combined))

ranking = sorted(combined_scores, key=lambda x: x[1], reverse=True)
top_20_features = [f for f, _ in ranking[:20]]
top_20_indices = [feature_cols.index(f) for f in top_20_features]

X_train_20 = X_train[:, top_20_indices]
X_test_20 = X_test[:, top_20_indices]

print(f"✓ Selected top 20 features")

# ============================================================================
# STEP 2: Train Phase 4A Best Ensemble
# ============================================================================

print("\n" + "=" * 80)
print("TRAINING PHASE 4A ENSEMBLE (RF + GBC + LOGREG)")
print("=" * 80)

# Random Forest
rf = RandomForestClassifier(
    n_estimators=200, max_depth=None, min_samples_leaf=5,
    max_features='sqrt', class_weight='balanced',
    random_state=42, n_jobs=-1
)
rf.fit(X_train_20, y_train)
pred_rf = rf.predict_proba(X_test_20)[:, 1]

# Gradient Boosting
gbc = GradientBoostingClassifier(
    n_estimators=200, max_depth=6, learning_rate=0.1,
    subsample=0.8, random_state=42
)
gbc.fit(X_train_20, y_train)
pred_gbc = gbc.predict_proba(X_test_20)[:, 1]

# Logistic Regression
lr = LogisticRegression(max_iter=1000, class_weight='balanced', random_state=42)
lr.fit(X_train_20, y_train)
pred_lr = lr.predict_proba(X_test_20)[:, 1]

# Ensemble average
pred_ensemble = (pred_rf + pred_gbc + pred_lr) / 3

print("✓ Ensemble trained")

# ============================================================================
# STEP 3: Test Multiple FN Penalty Scenarios
# ============================================================================

print("\n" + "=" * 80)
print("TESTING FN PENALTY SCENARIOS")
print("=" * 80)

# Test FN penalties from 1x to 10x
fn_penalties = [1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0, 4.0, 5.0, 7.5, 10.0]

results = []

n_positive = np.sum(y_test == 1)  # True PD cases
n_negative = np.sum(y_test == 0)  # True HC cases

print(f"\nTest set: {len(y_test)} samples ({n_positive} PD, {n_negative} HC)")
print(f"\nTesting {len(fn_penalties)} different FN penalty scenarios...\n")

for fn_penalty in fn_penalties:
    # For each penalty, find optimal threshold
    fpr, tpr, thresholds = roc_curve(y_test, pred_ensemble)

    best_threshold = 0.5
    best_cost = float('inf')
    best_metrics = None

    for threshold in thresholds:
        pred = (pred_ensemble >= threshold).astype(int)
        cm = confusion_matrix(y_test, pred)
        tn, fp, fn, tp = cm.ravel()

        # Calculate cost
        cost = (fn * fn_penalty) + (fp * 1.0)

        if cost < best_cost:
            best_cost = cost
            best_threshold = threshold
            best_metrics = {
                'tn': int(tn),
                'fp': int(fp),
                'fn': int(fn),
                'tp': int(tp),
                'threshold': float(threshold),
                'sensitivity': tp / (tp + fn) if (tp + fn) > 0 else 0,
                'specificity': tn / (tn + fp) if (tn + fp) > 0 else 0,
                'ppv': tp / (tp + fp) if (tp + fp) > 0 else 0,  # Positive Predictive Value
                'npv': tn / (tn + fn) if (tn + fn) > 0 else 0,  # Negative Predictive Value
                'accuracy': (tp + tn) / (tp + tn + fp + fn)
            }

    # Calculate additional metrics
    missed_pd = best_metrics['fn']
    false_alarms = best_metrics['fp']

    results.append({
        'fn_penalty': fn_penalty,
        'threshold': best_metrics['threshold'],
        'accuracy': best_metrics['accuracy'],
        'sensitivity': best_metrics['sensitivity'],
        'specificity': best_metrics['specificity'],
        'ppv': best_metrics['ppv'],
        'npv': best_metrics['npv'],
        'tp': best_metrics['tp'],
        'tn': best_metrics['tn'],
        'fp': best_metrics['fp'],
        'fn': best_metrics['fn'],
        'missed_pd': missed_pd,
        'false_alarms': false_alarms,
        'missed_pd_pct': (missed_pd / n_positive) * 100,
        'false_alarm_pct': (false_alarms / n_negative) * 100
    })

# ============================================================================
# STEP 4: Display Results
# ============================================================================

print("\n" + "=" * 80)
print("FN PENALTY ANALYSIS RESULTS")
print("=" * 80)

print(f"\n{'FN':<8} {'Threshold':<12} {'Accuracy':<10} {'Sensitivity':<12} {'Specificity':<12} {'Missed PD':<12} {'False Alarms':<12}")
print(f"{'Penalty':<8} {'(cutoff)':<12} {'(overall)':<10} {'(catch PD)':<12} {'(catch HC)':<12} {'(of {n_positive})':<12} {'(of {n_negative})':<12}")
print("-" * 110)

for r in results:
    print(f"{r['fn_penalty']:<8.2f} {r['threshold']:<12.3f} {r['accuracy']*100:>8.1f}%  "
          f"{r['sensitivity']*100:>10.1f}%   {r['specificity']*100:>10.1f}%   "
          f"{r['missed_pd']:>4d} ({r['missed_pd_pct']:>5.1f}%)   "
          f"{r['false_alarms']:>4d} ({r['false_alarm_pct']:>5.1f}%)")

# ============================================================================
# STEP 5: Clinical Scenario Analysis
# ============================================================================

print("\n" + "=" * 80)
print("CLINICAL SCENARIO RECOMMENDATIONS")
print("=" * 80)

# Find specific scenarios
equal_cost = [r for r in results if r['fn_penalty'] == 1.0][0]
moderate_fn = [r for r in results if r['fn_penalty'] == 2.0][0]
high_fn = [r for r in results if r['fn_penalty'] == 5.0][0]
extreme_fn = [r for r in results if r['fn_penalty'] == 10.0][0]

print("\n1. BALANCED SCREENING (FN = FP)")
print(f"   Penalty: {equal_cost['fn_penalty']}x")
print(f"   Threshold: {equal_cost['threshold']:.3f}")
print(f"   Sensitivity: {equal_cost['sensitivity']*100:.1f}% (catches {equal_cost['tp']}/{n_positive} PD cases)")
print(f"   Specificity: {equal_cost['specificity']*100:.1f}% (correctly identifies {equal_cost['tn']}/{n_negative} HC)")
print(f"   ✓ Use when: Cost of missing PD = Cost of false alarm")

print("\n2. MODERATE SENSITIVITY (FN 2x worse)")
print(f"   Penalty: {moderate_fn['fn_penalty']}x")
print(f"   Threshold: {moderate_fn['threshold']:.3f}")
print(f"   Sensitivity: {moderate_fn['sensitivity']*100:.1f}% (catches {moderate_fn['tp']}/{n_positive} PD cases)")
print(f"   Specificity: {moderate_fn['specificity']*100:.1f}% (correctly identifies {moderate_fn['tn']}/{n_negative} HC)")
print(f"   Missed PD: {moderate_fn['missed_pd']} ({moderate_fn['missed_pd_pct']:.1f}%)")
print(f"   False alarms: {moderate_fn['false_alarms']} ({moderate_fn['false_alarm_pct']:.1f}%)")
print(f"   ✓ Use when: Early detection important, moderate false positives acceptable")

print("\n3. HIGH SENSITIVITY (FN 5x worse)")
print(f"   Penalty: {high_fn['fn_penalty']}x")
print(f"   Threshold: {high_fn['threshold']:.3f}")
print(f"   Sensitivity: {high_fn['sensitivity']*100:.1f}% (catches {high_fn['tp']}/{n_positive} PD cases)")
print(f"   Specificity: {high_fn['specificity']*100:.1f}% (correctly identifies {high_fn['tn']}/{n_negative} HC)")
print(f"   Missed PD: {high_fn['missed_pd']} ({high_fn['missed_pd_pct']:.1f}%)")
print(f"   False alarms: {high_fn['false_alarms']} ({high_fn['false_alarm_pct']:.1f}%)")
print(f"   ✓ Use when: Missing PD is costly, many false positives acceptable")

print("\n4. MAXIMUM SENSITIVITY (FN 10x worse)")
print(f"   Penalty: {extreme_fn['fn_penalty']}x")
print(f"   Threshold: {extreme_fn['threshold']:.3f}")
print(f"   Sensitivity: {extreme_fn['sensitivity']*100:.1f}% (catches {extreme_fn['tp']}/{n_positive} PD cases)")
print(f"   Specificity: {extreme_fn['specificity']*100:.1f}% (correctly identifies {extreme_fn['tn']}/{n_negative} HC)")
print(f"   Missed PD: {extreme_fn['missed_pd']} ({extreme_fn['missed_pd_pct']:.1f}%)")
print(f"   False alarms: {extreme_fn['false_alarms']} ({extreme_fn['false_alarm_pct']:.1f}%)")
print(f"   ✓ Use when: Catch nearly all PD, false positives will be confirmed with other tests")

# ============================================================================
# STEP 6: Create Visualization
# ============================================================================

print("\n" + "=" * 80)
print("CREATING VISUALIZATIONS")
print("=" * 80)

fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle('FN Penalty Analysis: Sensitivity vs Specificity Tradeoffs', fontsize=16, fontweight='bold')

fn_vals = [r['fn_penalty'] for r in results]
sens_vals = [r['sensitivity'] * 100 for r in results]
spec_vals = [r['specificity'] * 100 for r in results]
acc_vals = [r['accuracy'] * 100 for r in results]
missed_vals = [r['missed_pd'] for r in results]
fa_vals = [r['false_alarms'] for r in results]

# Plot 1: Sensitivity and Specificity vs FN Penalty
ax1 = axes[0, 0]
ax1.plot(fn_vals, sens_vals, 'b-o', linewidth=2, markersize=8, label='Sensitivity (Catch PD)')
ax1.plot(fn_vals, spec_vals, 'r-s', linewidth=2, markersize=8, label='Specificity (Catch HC)')
ax1.set_xlabel('FN Penalty (relative to FP)', fontsize=12)
ax1.set_ylabel('Percentage (%)', fontsize=12)
ax1.set_title('Sensitivity vs Specificity Tradeoff', fontsize=14, fontweight='bold')
ax1.legend(fontsize=10)
ax1.grid(True, alpha=0.3)
ax1.set_xscale('log')

# Plot 2: Accuracy vs FN Penalty
ax2 = axes[0, 1]
ax2.plot(fn_vals, acc_vals, 'g-o', linewidth=2, markersize=8)
ax2.set_xlabel('FN Penalty (relative to FP)', fontsize=12)
ax2.set_ylabel('Accuracy (%)', fontsize=12)
ax2.set_title('Overall Accuracy', fontsize=14, fontweight='bold')
ax2.grid(True, alpha=0.3)
ax2.set_xscale('log')
ax2.axhline(y=76.0, color='gray', linestyle='--', label='Phase 4A baseline (76%)')
ax2.legend(fontsize=10)

# Plot 3: Missed PD and False Alarms
ax3 = axes[1, 0]
ax3.plot(fn_vals, missed_vals, 'b-o', linewidth=2, markersize=8, label=f'Missed PD (of {n_positive})')
ax3.plot(fn_vals, fa_vals, 'r-s', linewidth=2, markersize=8, label=f'False Alarms (of {n_negative})')
ax3.set_xlabel('FN Penalty (relative to FP)', fontsize=12)
ax3.set_ylabel('Count', fontsize=12)
ax3.set_title('Missed Cases vs False Alarms', fontsize=14, fontweight='bold')
ax3.legend(fontsize=10)
ax3.grid(True, alpha=0.3)
ax3.set_xscale('log')

# Plot 4: Threshold vs FN Penalty
ax4 = axes[1, 1]
threshold_vals = [r['threshold'] for r in results]
ax4.plot(fn_vals, threshold_vals, 'purple', linewidth=2, marker='o', markersize=8)
ax4.set_xlabel('FN Penalty (relative to FP)', fontsize=12)
ax4.set_ylabel('Decision Threshold', fontsize=12)
ax4.set_title('Optimal Threshold Selection', fontsize=14, fontweight='bold')
ax4.grid(True, alpha=0.3)
ax4.set_xscale('log')
ax4.axhline(y=0.5, color='gray', linestyle='--', label='Default (0.5)')
ax4.legend(fontsize=10)

plt.tight_layout()

plot_file = os.path.join(results_dir, f'fn_penalty_analysis_{datetime.now().strftime("%Y%m%d_%H%M%S")}.png')
plt.savefig(plot_file, dpi=300, bbox_inches='tight')
print(f"✓ Visualization saved to: {plot_file}")

# ============================================================================
# STEP 7: Save Results
# ============================================================================

timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

output = {
    'timestamp': timestamp,
    'test_set_size': len(y_test),
    'n_positive': int(n_positive),
    'n_negative': int(n_negative),
    'scenarios': results,
    'recommendations': {
        'balanced': equal_cost,
        'moderate_sensitivity': moderate_fn,
        'high_sensitivity': high_fn,
        'maximum_sensitivity': extreme_fn
    }
}

json_file = os.path.join(results_dir, f'fn_penalty_results_{timestamp}.json')
with open(json_file, 'w') as f:
    json.dump(output, f, indent=2)

# Create detailed report
report_file = os.path.join(results_dir, f'fn_penalty_report_{timestamp}.txt')
with open(report_file, 'w') as f:
    f.write("=" * 80 + "\n")
    f.write("PHASE 4F: FALSE NEGATIVE PENALTY ANALYSIS - DETAILED REPORT\n")
    f.write("=" * 80 + "\n\n")

    f.write(f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
    f.write(f"Test set: {len(y_test)} samples ({n_positive} PD, {n_negative} HC)\n\n")

    f.write("=" * 80 + "\n")
    f.write("ALL SCENARIOS\n")
    f.write("=" * 80 + "\n\n")

    f.write(f"{'FN Penalty':<12} {'Threshold':<12} {'Accuracy':<10} {'Sensitivity':<12} {'Specificity':<12} {'Missed PD':<12} {'False Alarms':<12}\n")
    f.write("-" * 110 + "\n")

    for r in results:
        f.write(f"{r['fn_penalty']:<12.2f} {r['threshold']:<12.3f} {r['accuracy']*100:>8.1f}%  "
                f"{r['sensitivity']*100:>10.1f}%   {r['specificity']*100:>10.1f}%   "
                f"{r['missed_pd']:>4d} ({r['missed_pd_pct']:>5.1f}%)   "
                f"{r['false_alarms']:>4d} ({r['false_alarm_pct']:>5.1f}%)\n")

    f.write("\n" + "=" * 80 + "\n")
    f.write("CLINICAL RECOMMENDATIONS\n")
    f.write("=" * 80 + "\n\n")

    f.write("1. BALANCED SCREENING (FN = FP penalty)\n")
    f.write(f"   FN Penalty: {equal_cost['fn_penalty']}x\n")
    f.write(f"   Threshold: {equal_cost['threshold']:.3f}\n")
    f.write(f"   Sensitivity: {equal_cost['sensitivity']*100:.1f}%\n")
    f.write(f"   Specificity: {equal_cost['specificity']*100:.1f}%\n")
    f.write(f"   Accuracy: {equal_cost['accuracy']*100:.1f}%\n\n")

    f.write("2. MODERATE SENSITIVITY (FN 2x worse)\n")
    f.write(f"   FN Penalty: {moderate_fn['fn_penalty']}x\n")
    f.write(f"   Threshold: {moderate_fn['threshold']:.3f}\n")
    f.write(f"   Sensitivity: {moderate_fn['sensitivity']*100:.1f}%\n")
    f.write(f"   Specificity: {moderate_fn['specificity']*100:.1f}%\n")
    f.write(f"   Accuracy: {moderate_fn['accuracy']*100:.1f}%\n\n")

    f.write("3. HIGH SENSITIVITY (FN 5x worse)\n")
    f.write(f"   FN Penalty: {high_fn['fn_penalty']}x\n")
    f.write(f"   Threshold: {high_fn['threshold']:.3f}\n")
    f.write(f"   Sensitivity: {high_fn['sensitivity']*100:.1f}%\n")
    f.write(f"   Specificity: {high_fn['specificity']*100:.1f}%\n")
    f.write(f"   Accuracy: {high_fn['accuracy']*100:.1f}%\n\n")

    f.write("4. MAXIMUM SENSITIVITY (FN 10x worse)\n")
    f.write(f"   FN Penalty: {extreme_fn['fn_penalty']}x\n")
    f.write(f"   Threshold: {extreme_fn['threshold']:.3f}\n")
    f.write(f"   Sensitivity: {extreme_fn['sensitivity']*100:.1f}%\n")
    f.write(f"   Specificity: {extreme_fn['specificity']*100:.1f}%\n")
    f.write(f"   Accuracy: {extreme_fn['accuracy']*100:.1f}%\n")

print(f"✓ Results saved to: {json_file}")
print(f"✓ Report saved to: {report_file}")

print("\n" + "=" * 80)
print("PHASE 4F COMPLETE!")
print("=" * 80)

print("\n💡 KEY TAKEAWAY:")
print("   As FN penalty increases, the model becomes more sensitive (catches more PD)")
print("   but less specific (more false alarms). Choose based on clinical priorities!")
