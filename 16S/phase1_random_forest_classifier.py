#!/usr/bin/env python3
"""
Phase 1: Random Forest Classifier for 16S Data
Compare unweighted vs WIS/WES/WR weighted versions
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, LeaveOneGroupOut
from sklearn.metrics import accuracy_score, roc_auc_score, classification_report, confusion_matrix
import json
import os
from datetime import datetime

print("=" * 80)
print("PHASE 1: 16S RANDOM FOREST CLASSIFIER")
print("=" * 80)

# Create results directory
results_dir = '/Users/raleigh/Desktop/FIG/Romano_classifier/16S/phase1_results'
os.makedirs(results_dir, exist_ok=True)

# ============================================================================
# STEP 1: Load and Merge Data
# ============================================================================

def load_and_merge_16s(part1_file, part2_file, data_type):
    """Load and merge part1 and part2 16S files"""
    print(f"\nLoading {data_type} data...")

    part1 = pd.read_csv(part1_file, sep='\t')
    part2 = pd.read_csv(part2_file, sep='\t')

    print(f"  Part1: {part1.shape}")
    print(f"  Part2: {part2.shape}")

    # Verify sample order matches
    if not (part1['Sample_ID'] == part2['Sample_ID']).all():
        raise ValueError("Sample IDs don't match between part1 and part2!")

    # Merge: keep metadata from part1, add features from part2
    metadata_cols = ['Sample_ID', 'Study_2', 'PD_flag']
    part2_features = [col for col in part2.columns if col not in metadata_cols]

    merged = pd.concat([part1, part2[part2_features]], axis=1)

    print(f"  Merged: {merged.shape}")
    print(f"  Total features: {len(merged.columns) - 3}")

    return merged

# Load all versions
print("\n" + "=" * 80)
print("LOADING DATA")
print("=" * 80)

base_path = '/Users/raleigh/Desktop/FIG/Romano_classifier/16S/'

data_unweighted = load_and_merge_16s(
    base_path + '16s_comp_TP_P1_romano_2025.tsv',
    base_path + '16s_comp_TP_P2_romano_2025.tsv',
    'UNWEIGHTED'
)

data_wis = load_and_merge_16s(
    base_path + 'WIS_16s_P1_romano_2025.tsv',
    base_path + 'WIS_16s_P2_romano_2025.tsv',
    'WIS (Impact Score)'
)

data_wes = load_and_merge_16s(
    base_path + 'WES_16s_P1_romano_2025.tsv',
    base_path + 'WES_16s_P2_romano_2025.tsv',
    'WES (Effect Size)'
)

data_wr = load_and_merge_16s(
    base_path + 'WR_16s_P1_romano_2025.tsv',
    base_path + 'WR_16s_P2_romano_2025.tsv',
    'WR (Robustness)'
)

# ============================================================================
# STEP 2: Prepare Data for Modeling
# ============================================================================

def prepare_data(df):
    """Extract features, labels, and study groups"""
    X = df.drop(['Sample_ID', 'Study_2', 'PD_flag'], axis=1).values
    y = df['PD_flag'].values
    groups = df['Study_2'].values

    return X, y, groups

# ============================================================================
# STEP 3: Train and Evaluate Models
# ============================================================================

def train_and_evaluate(X, y, groups, model_name):
    """Train Random Forest and evaluate with both validation strategies"""

    print(f"\n{'=' * 80}")
    print(f"TRAINING: {model_name}")
    print(f"{'=' * 80}")

    results = {
        'model_name': model_name,
        'n_samples': len(y),
        'n_features': X.shape[1],
        'n_pd': int(np.sum(y)),
        'n_healthy': int(len(y) - np.sum(y)),
        'studies': list(np.unique(groups))
    }

    # Random Forest configuration
    rf = RandomForestClassifier(
        n_estimators=200,
        max_depth=None,
        min_samples_leaf=5,
        max_features='sqrt',
        class_weight='balanced',
        random_state=42,
        n_jobs=-1
    )

    # -------------------------------------------------------------------------
    # Within-Study Cross-Validation (5-fold stratified)
    # -------------------------------------------------------------------------
    print("\n--- Within-Study Cross-Validation (5-fold) ---")

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    cv_accuracies = []
    cv_aucs = []

    for fold_idx, (train_idx, test_idx) in enumerate(skf.split(X, y)):
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]

        rf.fit(X_train, y_train)
        y_pred = rf.predict(X_test)
        y_pred_proba = rf.predict_proba(X_test)[:, 1]

        acc = accuracy_score(y_test, y_pred)
        auc = roc_auc_score(y_test, y_pred_proba)

        cv_accuracies.append(acc)
        cv_aucs.append(auc)

        print(f"  Fold {fold_idx + 1}: Acc={acc:.4f}, AUC={auc:.4f}")

    results['within_study'] = {
        'mean_accuracy': float(np.mean(cv_accuracies)),
        'std_accuracy': float(np.std(cv_accuracies)),
        'mean_auc': float(np.mean(cv_aucs)),
        'std_auc': float(np.std(cv_aucs)),
        'fold_accuracies': [float(x) for x in cv_accuracies],
        'fold_aucs': [float(x) for x in cv_aucs]
    }

    print(f"\nWithin-Study Mean Accuracy: {results['within_study']['mean_accuracy']:.4f} ± {results['within_study']['std_accuracy']:.4f}")
    print(f"Within-Study Mean AUC: {results['within_study']['mean_auc']:.4f} ± {results['within_study']['std_auc']:.4f}")

    # -------------------------------------------------------------------------
    # Leave-One-Study-Out (LOSO) Validation
    # -------------------------------------------------------------------------
    print("\n--- Leave-One-Study-Out Validation ---")

    logo = LeaveOneGroupOut()

    loso_accuracies = []
    loso_aucs = []
    loso_study_results = []

    for train_idx, test_idx in logo.split(X, y, groups):
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]
        test_study = groups[test_idx][0]

        rf.fit(X_train, y_train)
        y_pred = rf.predict(X_test)
        y_pred_proba = rf.predict_proba(X_test)[:, 1]

        acc = accuracy_score(y_test, y_pred)
        auc = roc_auc_score(y_test, y_pred_proba)

        loso_accuracies.append(acc)
        loso_aucs.append(auc)

        loso_study_results.append({
            'study': test_study,
            'n_samples': int(len(y_test)),
            'n_pd': int(np.sum(y_test)),
            'n_healthy': int(len(y_test) - np.sum(y_test)),
            'accuracy': float(acc),
            'auc': float(auc)
        })

        print(f"  Left out {test_study}: Acc={acc:.4f}, AUC={auc:.4f} (n={len(y_test)})")

    results['loso'] = {
        'mean_accuracy': float(np.mean(loso_accuracies)),
        'std_accuracy': float(np.std(loso_accuracies)),
        'mean_auc': float(np.mean(loso_aucs)),
        'std_auc': float(np.std(loso_aucs)),
        'study_results': loso_study_results
    }

    print(f"\nLOSO Mean Accuracy: {results['loso']['mean_accuracy']:.4f} ± {results['loso']['std_accuracy']:.4f}")
    print(f"LOSO Mean AUC: {results['loso']['mean_auc']:.4f} ± {results['loso']['std_auc']:.4f}")

    # -------------------------------------------------------------------------
    # Generalization Gap
    # -------------------------------------------------------------------------
    gap = results['within_study']['mean_accuracy'] - results['loso']['mean_accuracy']
    results['generalization_gap'] = float(gap)

    print(f"\nGeneralization Gap: {gap:.4f} ({gap*100:.1f}%)")

    # -------------------------------------------------------------------------
    # Train final model on all data for feature importances
    # -------------------------------------------------------------------------
    print("\n--- Training final model on all data ---")
    rf.fit(X, y)

    # Get feature importances
    feature_names = [col for col in data_unweighted.columns if col not in ['Sample_ID', 'Study_2', 'PD_flag']]
    importances = rf.feature_importances_

    # Sort by importance
    indices = np.argsort(importances)[::-1]
    top_20 = [(feature_names[i], float(importances[i])) for i in indices[:20]]

    results['top_20_features'] = top_20

    print(f"\nTop 10 Important Features:")
    for i, (feature, importance) in enumerate(top_20[:10], 1):
        print(f"  {i}. {feature}: {importance:.6f}")

    return results

# ============================================================================
# STEP 4: Run All Models
# ============================================================================

print("\n" + "=" * 80)
print("TRAINING ALL MODELS")
print("=" * 80)

all_results = []

# Unweighted
X_unw, y_unw, groups_unw = prepare_data(data_unweighted)
results_unw = train_and_evaluate(X_unw, y_unw, groups_unw, "Unweighted (Baseline)")
all_results.append(results_unw)

# WIS
X_wis, y_wis, groups_wis = prepare_data(data_wis)
results_wis = train_and_evaluate(X_wis, y_wis, groups_wis, "WIS (Impact Score Weighted)")
all_results.append(results_wis)

# WES
X_wes, y_wes, groups_wes = prepare_data(data_wes)
results_wes = train_and_evaluate(X_wes, y_wes, groups_wes, "WES (Effect Size Weighted)")
all_results.append(results_wes)

# WR
X_wr, y_wr, groups_wr = prepare_data(data_wr)
results_wr = train_and_evaluate(X_wr, y_wr, groups_wr, "WR (Robustness Weighted)")
all_results.append(results_wr)

# ============================================================================
# STEP 5: Generate Comparison Report
# ============================================================================

print("\n" + "=" * 80)
print("COMPARISON SUMMARY")
print("=" * 80)

print("\n{:<30} {:>12} {:>12} {:>12} {:>12}".format(
    "Model", "Within-Study", "LOSO", "Gap", "LOSO AUC"
))
print("-" * 80)

for result in all_results:
    print("{:<30} {:>11.1f}% {:>11.1f}% {:>11.1f}% {:>12.4f}".format(
        result['model_name'],
        result['within_study']['mean_accuracy'] * 100,
        result['loso']['mean_accuracy'] * 100,
        result['generalization_gap'] * 100,
        result['loso']['mean_auc']
    ))

# Find best model
best_loso = max(all_results, key=lambda x: x['loso']['mean_accuracy'])
best_gap = min(all_results, key=lambda x: x['generalization_gap'])

print(f"\n✓ Best LOSO Accuracy: {best_loso['model_name']} ({best_loso['loso']['mean_accuracy']*100:.1f}%)")
print(f"✓ Smallest Gen. Gap: {best_gap['model_name']} ({best_gap['generalization_gap']*100:.1f}%)")

# ============================================================================
# STEP 6: Save Results
# ============================================================================

timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

# Save JSON results
json_file = os.path.join(results_dir, f'phase1_results_{timestamp}.json')
with open(json_file, 'w') as f:
    json.dump(all_results, f, indent=2)

print(f"\n✓ Results saved to: {json_file}")

# Save summary report
report_file = os.path.join(results_dir, f'phase1_summary_{timestamp}.txt')
with open(report_file, 'w') as f:
    f.write("=" * 80 + "\n")
    f.write("PHASE 1: 16S RANDOM FOREST CLASSIFIER - SUMMARY REPORT\n")
    f.write("=" * 80 + "\n\n")

    f.write(f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
    f.write(f"Dataset: 16S genus-level data\n")
    f.write(f"Samples: 1,290 (7 studies)\n")
    f.write(f"Features: ~1,293 bacterial genera\n\n")

    f.write("=" * 80 + "\n")
    f.write("COMPARISON RESULTS\n")
    f.write("=" * 80 + "\n\n")

    f.write("{:<30} {:>12} {:>12} {:>12} {:>12}\n".format(
        "Model", "Within-Study", "LOSO", "Gap", "LOSO AUC"
    ))
    f.write("-" * 80 + "\n")

    for result in all_results:
        f.write("{:<30} {:>11.1f}% {:>11.1f}% {:>11.1f}% {:>12.4f}\n".format(
            result['model_name'],
            result['within_study']['mean_accuracy'] * 100,
            result['loso']['mean_accuracy'] * 100,
            result['generalization_gap'] * 100,
            result['loso']['mean_auc']
        ))

    f.write("\n" + "=" * 80 + "\n")
    f.write("KEY FINDINGS\n")
    f.write("=" * 80 + "\n\n")

    f.write(f"Best LOSO Accuracy: {best_loso['model_name']}\n")
    f.write(f"  - Accuracy: {best_loso['loso']['mean_accuracy']*100:.1f}%\n")
    f.write(f"  - AUC: {best_loso['loso']['mean_auc']:.4f}\n\n")

    f.write(f"Smallest Generalization Gap: {best_gap['model_name']}\n")
    f.write(f"  - Gap: {best_gap['generalization_gap']*100:.1f}%\n\n")

    f.write("=" * 80 + "\n")
    f.write("DETAILED LOSO RESULTS BY STUDY\n")
    f.write("=" * 80 + "\n\n")

    for result in all_results:
        f.write(f"\n{result['model_name']}:\n")
        f.write("-" * 40 + "\n")
        for study_result in result['loso']['study_results']:
            f.write(f"  {study_result['study']:<20} Acc: {study_result['accuracy']*100:>5.1f}% "
                   f"AUC: {study_result['auc']:.4f} (n={study_result['n_samples']})\n")

print(f"✓ Summary report saved to: {report_file}")

print("\n" + "=" * 80)
print("PHASE 1 COMPLETE!")
print("=" * 80)
