#!/usr/bin/env python3
"""
Phase 3: Feature Selection Experiments
Test different feature selection strategies:
1. Pure RF importance-based selection
2. RF importance + WR biomarker scores
3. RF importance + WES biomarker scores
4. RF importance + WIS biomarker scores
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, roc_auc_score, confusion_matrix
import json
import os
from datetime import datetime

print("=" * 80)
print("PHASE 3: FEATURE SELECTION EXPERIMENTS")
print("=" * 80)

# Create results directory
results_dir = '/Users/raleigh/Desktop/FIG/Romano_classifier/phase3_feature_selection_results'
os.makedirs(results_dir, exist_ok=True)

# ============================================================================
# STEP 1: Load 16S Data with Phylogenetic Aggregates
# ============================================================================

def load_and_merge_16s(part1, part2):
    """Load and merge 16S parts"""
    print("\nLoading 16S data...")

    df1 = pd.read_csv(part1, sep='\t')
    df2 = pd.read_csv(part2, sep='\t')

    if not (df1['Sample_ID'] == df2['Sample_ID']).all():
        raise ValueError("16S Sample IDs don't match!")

    metadata_cols = ['Sample_ID', 'Study_2', 'PD_flag']
    feature_cols_2 = [col for col in df2.columns if col not in metadata_cols]
    merged = pd.concat([df1, df2[feature_cols_2]], axis=1)

    print(f"  16S merged: {merged.shape[0]} samples × {len(merged.columns) - 3} features")
    return merged

def add_phylogenetic_aggregates(data, taxonomy_file):
    """Add phylogenetic aggregates"""
    print("\n  Adding phylogenetic aggregates...")

    taxonomy = pd.read_csv(taxonomy_file)
    feature_cols = [col for col in data.columns if col not in ['Sample_ID', 'Study_2', 'PD_flag']]

    aggregates_added = 0
    aggregate_features = {}

    # Family level
    for family in taxonomy['Family'].dropna().unique():
        if family in ['Unknown', '']:
            continue
        # Add g__ prefix to match feature column names
        genera_in_family = ['g__' + name for name in taxonomy[taxonomy['Family'] == family]['Clean_Name'].tolist()]
        matching_cols = [col for col in feature_cols if col in genera_in_family]
        if len(matching_cols) > 0:
            aggregate_features[f'Family_{family}'] = data[matching_cols].sum(axis=1)
            aggregates_added += 1

    # Order level
    for order in taxonomy['Order'].dropna().unique():
        if order in ['Unknown', '']:
            continue
        genera_in_order = ['g__' + name for name in taxonomy[taxonomy['Order'] == order]['Clean_Name'].tolist()]
        matching_cols = [col for col in feature_cols if col in genera_in_order]
        if len(matching_cols) > 0:
            aggregate_features[f'Order_{order}'] = data[matching_cols].sum(axis=1)
            aggregates_added += 1

    # Class level
    for cls in taxonomy['Class'].dropna().unique():
        if cls in ['Unknown', '']:
            continue
        genera_in_class = ['g__' + name for name in taxonomy[taxonomy['Class'] == cls]['Clean_Name'].tolist()]
        matching_cols = [col for col in feature_cols if col in genera_in_class]
        if len(matching_cols) > 0:
            aggregate_features[f'Class_{cls}'] = data[matching_cols].sum(axis=1)
            aggregates_added += 1

    # Phylum level
    for phylum in taxonomy['Phylum'].dropna().unique():
        if phylum in ['Unknown', '']:
            continue
        genera_in_phylum = ['g__' + name for name in taxonomy[taxonomy['Phylum'] == phylum]['Clean_Name'].tolist()]
        matching_cols = [col for col in feature_cols if col in genera_in_phylum]
        if len(matching_cols) > 0:
            aggregate_features[f'Phylum_{phylum}'] = data[matching_cols].sum(axis=1)
            aggregates_added += 1

    if aggregates_added > 0:
        aggregates_df = pd.DataFrame(aggregate_features, index=data.index)
        data = pd.concat([data, aggregates_df], axis=1)

    print(f"  Added {aggregates_added} phylogenetic aggregates")
    return data, aggregates_added

print("\n" + "=" * 80)
print("LOADING DATA")
print("=" * 80)

base_16s = '/Users/raleigh/Desktop/FIG/Romano_classifier/16S/'
data_16s = load_and_merge_16s(
    base_16s + 'WR_16s_P1_romano_2025.tsv',
    base_16s + 'WR_16s_P2_romano_2025.tsv'
)

data_16s, aggregates_added = add_phylogenetic_aggregates(
    data_16s,
    '/Users/raleigh/Desktop/FIG/Romano_part8/16s_comprehensive_taxonomy_mapping.csv'
)

# ============================================================================
# STEP 2: Load Biomarker Metrics (WR, WES, WIS)
# ============================================================================

print("\n" + "=" * 80)
print("LOADING BIOMARKER METRICS")
print("=" * 80)

biomarker_file = '/Users/raleigh/Desktop/FIG/Romano_part7/biomarker_metrics_16s.tsv'
biomarkers = pd.read_csv(biomarker_file, sep='\t')

print(f"\nLoaded {len(biomarkers)} biomarker scores")
print(f"Metrics: {[col for col in biomarkers.columns if col != 'biomarker']}")

# Create lookup dictionaries for each weighting scheme
# WR = Robustness, WES = Effect Size (avg_shap), WIS = Impact Score
wr_scores = dict(zip(biomarkers['biomarker'], biomarkers['robustness']))
wes_scores = dict(zip(biomarkers['biomarker'], biomarkers['avg_shap']))
wis_scores = dict(zip(biomarkers['biomarker'], biomarkers['impact_score']))

print(f"  WR scores: {len(wr_scores)} markers")
print(f"  WES scores: {len(wes_scores)} markers")
print(f"  WIS scores: {len(wis_scores)} markers")

# ============================================================================
# STEP 3: Train/Test Split
# ============================================================================

print("\n" + "=" * 80)
print("CREATING TRAIN/TEST SPLIT")
print("=" * 80)

feature_cols = [col for col in data_16s.columns if col not in ['Sample_ID', 'Study_2', 'PD_flag']]
X = data_16s[feature_cols].values
y = data_16s['PD_flag'].values

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"\nTrain: {len(y_train)} samples | Test: {len(y_test)} samples")
print(f"Features: {len(feature_cols)}")

# ============================================================================
# STEP 4: Train Initial RF to Get Feature Importances
# ============================================================================

print("\n" + "=" * 80)
print("TRAINING INITIAL RF FOR FEATURE IMPORTANCES")
print("=" * 80)

rf_initial = RandomForestClassifier(
    n_estimators=200,
    max_depth=None,
    min_samples_leaf=5,
    max_features='sqrt',
    class_weight='balanced',
    random_state=42,
    n_jobs=-1
)

rf_initial.fit(X_train, y_train)
feature_importances = rf_initial.feature_importances_

print("✓ Initial model trained")

# Baseline performance (all features)
y_test_pred = rf_initial.predict(X_test)
y_test_pred_proba = rf_initial.predict_proba(X_test)[:, 1]
baseline_acc = accuracy_score(y_test, y_test_pred)
baseline_auc = roc_auc_score(y_test, y_test_pred_proba)

print(f"\nBaseline (all {len(feature_cols)} features):")
print(f"  Accuracy: {baseline_acc:.4f} ({baseline_acc*100:.1f}%)")
print(f"  AUC: {baseline_auc:.4f}")

# ============================================================================
# STEP 5: Feature Selection Experiments
# ============================================================================

print("\n" + "=" * 80)
print("FEATURE SELECTION EXPERIMENTS")
print("=" * 80)

# Test different numbers of features
feature_counts = [20, 50, 100, 200, 500, 1000]

results = {
    'baseline': {
        'n_features': len(feature_cols),
        'accuracy': float(baseline_acc),
        'auc': float(baseline_auc)
    },
    'experiments': []
}

# ============================================================================
# Experiment 1: Pure RF Importance
# ============================================================================

print("\n" + "=" * 80)
print("EXPERIMENT 1: PURE RF IMPORTANCE")
print("=" * 80)

for n_features in feature_counts:
    if n_features >= len(feature_cols):
        continue

    print(f"\n--- Testing top {n_features} features (RF importance only) ---")

    # Rank features by RF importance
    feature_ranking = sorted(
        zip(feature_cols, feature_importances),
        key=lambda x: x[1],
        reverse=True
    )

    top_features = [f for f, _ in feature_ranking[:n_features]]
    top_indices = [feature_cols.index(f) for f in top_features]

    # Train with selected features
    X_train_selected = X_train[:, top_indices]
    X_test_selected = X_test[:, top_indices]

    rf = RandomForestClassifier(
        n_estimators=200,
        max_depth=None,
        min_samples_leaf=5,
        max_features='sqrt',
        class_weight='balanced',
        random_state=42,
        n_jobs=-1
    )

    rf.fit(X_train_selected, y_train)
    y_pred = rf.predict(X_test_selected)
    y_pred_proba = rf.predict_proba(X_test_selected)[:, 1]

    acc = accuracy_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_pred_proba)

    print(f"  Accuracy: {acc:.4f} ({acc*100:.1f}%) | Change: {(acc-baseline_acc)*100:+.1f}%")
    print(f"  AUC: {auc:.4f} | Change: {(auc-baseline_auc):+.4f}")

    results['experiments'].append({
        'method': 'RF_importance',
        'n_features': n_features,
        'accuracy': float(acc),
        'auc': float(auc),
        'acc_change': float(acc - baseline_acc),
        'auc_change': float(auc - baseline_auc)
    })

# ============================================================================
# Experiment 2: RF Importance × WR
# ============================================================================

print("\n" + "=" * 80)
print("EXPERIMENT 2: RF IMPORTANCE × WR")
print("=" * 80)

for n_features in feature_counts:
    if n_features >= len(feature_cols):
        continue

    print(f"\n--- Testing top {n_features} features (RF × WR) ---")

    # Combine RF importance with WR scores
    combined_scores = []
    for feat, imp in zip(feature_cols, feature_importances):
        # Strip g__ prefix if present for matching
        feat_name = feat.replace('g__', '') if feat.startswith('g__') else feat
        wr = wr_scores.get(feat_name, 0.0)  # Default to 0 if not in biomarkers (e.g., phylo aggregates)
        combined = imp * (1 + wr)  # Multiply importance by (1 + WR score)
        combined_scores.append((feat, combined, imp, wr))

    # Rank by combined score
    feature_ranking = sorted(combined_scores, key=lambda x: x[1], reverse=True)

    top_features = [f for f, _, _, _ in feature_ranking[:n_features]]
    top_indices = [feature_cols.index(f) for f in top_features]

    # Train with selected features
    X_train_selected = X_train[:, top_indices]
    X_test_selected = X_test[:, top_indices]

    rf = RandomForestClassifier(
        n_estimators=200,
        max_depth=None,
        min_samples_leaf=5,
        max_features='sqrt',
        class_weight='balanced',
        random_state=42,
        n_jobs=-1
    )

    rf.fit(X_train_selected, y_train)
    y_pred = rf.predict(X_test_selected)
    y_pred_proba = rf.predict_proba(X_test_selected)[:, 1]

    acc = accuracy_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_pred_proba)

    print(f"  Accuracy: {acc:.4f} ({acc*100:.1f}%) | Change: {(acc-baseline_acc)*100:+.1f}%")
    print(f"  AUC: {auc:.4f} | Change: {(auc-baseline_auc):+.4f}")

    results['experiments'].append({
        'method': 'RF_x_WR',
        'n_features': n_features,
        'accuracy': float(acc),
        'auc': float(auc),
        'acc_change': float(acc - baseline_acc),
        'auc_change': float(auc - baseline_auc)
    })

# ============================================================================
# Experiment 3: RF Importance × WES
# ============================================================================

print("\n" + "=" * 80)
print("EXPERIMENT 3: RF IMPORTANCE × WES")
print("=" * 80)

for n_features in feature_counts:
    if n_features >= len(feature_cols):
        continue

    print(f"\n--- Testing top {n_features} features (RF × WES) ---")

    # Combine RF importance with WES scores
    combined_scores = []
    for feat, imp in zip(feature_cols, feature_importances):
        feat_name = feat.replace('g__', '') if feat.startswith('g__') else feat
        wes = wes_scores.get(feat_name, 0.0)
        combined = imp * (1 + wes)
        combined_scores.append((feat, combined, imp, wes))

    feature_ranking = sorted(combined_scores, key=lambda x: x[1], reverse=True)

    top_features = [f for f, _, _, _ in feature_ranking[:n_features]]
    top_indices = [feature_cols.index(f) for f in top_features]

    X_train_selected = X_train[:, top_indices]
    X_test_selected = X_test[:, top_indices]

    rf = RandomForestClassifier(
        n_estimators=200,
        max_depth=None,
        min_samples_leaf=5,
        max_features='sqrt',
        class_weight='balanced',
        random_state=42,
        n_jobs=-1
    )

    rf.fit(X_train_selected, y_train)
    y_pred = rf.predict(X_test_selected)
    y_pred_proba = rf.predict_proba(X_test_selected)[:, 1]

    acc = accuracy_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_pred_proba)

    print(f"  Accuracy: {acc:.4f} ({acc*100:.1f}%) | Change: {(acc-baseline_acc)*100:+.1f}%")
    print(f"  AUC: {auc:.4f} | Change: {(auc-baseline_auc):+.4f}")

    results['experiments'].append({
        'method': 'RF_x_WES',
        'n_features': n_features,
        'accuracy': float(acc),
        'auc': float(auc),
        'acc_change': float(acc - baseline_acc),
        'auc_change': float(auc - baseline_auc)
    })

# ============================================================================
# Experiment 4: RF Importance × WIS
# ============================================================================

print("\n" + "=" * 80)
print("EXPERIMENT 4: RF IMPORTANCE × WIS")
print("=" * 80)

for n_features in feature_counts:
    if n_features >= len(feature_cols):
        continue

    print(f"\n--- Testing top {n_features} features (RF × WIS) ---")

    # Combine RF importance with WIS scores
    combined_scores = []
    for feat, imp in zip(feature_cols, feature_importances):
        feat_name = feat.replace('g__', '') if feat.startswith('g__') else feat
        wis = wis_scores.get(feat_name, 0.0)
        combined = imp * (1 + wis)
        combined_scores.append((feat, combined, imp, wis))

    feature_ranking = sorted(combined_scores, key=lambda x: x[1], reverse=True)

    top_features = [f for f, _, _, _ in feature_ranking[:n_features]]
    top_indices = [feature_cols.index(f) for f in top_features]

    X_train_selected = X_train[:, top_indices]
    X_test_selected = X_test[:, top_indices]

    rf = RandomForestClassifier(
        n_estimators=200,
        max_depth=None,
        min_samples_leaf=5,
        max_features='sqrt',
        class_weight='balanced',
        random_state=42,
        n_jobs=-1
    )

    rf.fit(X_train_selected, y_train)
    y_pred = rf.predict(X_test_selected)
    y_pred_proba = rf.predict_proba(X_test_selected)[:, 1]

    acc = accuracy_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_pred_proba)

    print(f"  Accuracy: {acc:.4f} ({acc*100:.1f}%) | Change: {(acc-baseline_acc)*100:+.1f}%")
    print(f"  AUC: {auc:.4f} | Change: {(auc-baseline_auc):+.4f}")

    results['experiments'].append({
        'method': 'RF_x_WIS',
        'n_features': n_features,
        'accuracy': float(acc),
        'auc': float(auc),
        'acc_change': float(acc - baseline_acc),
        'auc_change': float(auc - baseline_auc)
    })

# ============================================================================
# STEP 6: Summary and Save Results
# ============================================================================

print("\n" + "=" * 80)
print("SUMMARY: BEST PERFORMING METHODS")
print("=" * 80)

# Find best by accuracy
best_acc = max(results['experiments'], key=lambda x: x['accuracy'])
print(f"\nBest Accuracy:")
print(f"  Method: {best_acc['method']}")
print(f"  Features: {best_acc['n_features']}")
print(f"  Accuracy: {best_acc['accuracy']:.4f} ({best_acc['accuracy']*100:.1f}%)")
print(f"  Improvement: {best_acc['acc_change']*100:+.1f}% over baseline")

# Find best by AUC
best_auc = max(results['experiments'], key=lambda x: x['auc'])
print(f"\nBest AUC:")
print(f"  Method: {best_auc['method']}")
print(f"  Features: {best_auc['n_features']}")
print(f"  AUC: {best_auc['auc']:.4f}")
print(f"  Improvement: {best_auc['auc_change']:+.4f} over baseline")

# Summary by method
print("\n" + "=" * 80)
print("SUMMARY BY METHOD (Best accuracy for each)")
print("=" * 80)

for method in ['RF_importance', 'RF_x_WR', 'RF_x_WES', 'RF_x_WIS']:
    method_results = [r for r in results['experiments'] if r['method'] == method]
    if method_results:
        best_method = max(method_results, key=lambda x: x['accuracy'])
        print(f"\n{method}:")
        print(f"  Best with {best_method['n_features']} features")
        print(f"  Accuracy: {best_method['accuracy']:.4f} ({best_method['acc_change']*100:+.1f}%)")
        print(f"  AUC: {best_method['auc']:.4f} ({best_method['auc_change']:+.4f})")

# Save results
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
json_file = os.path.join(results_dir, f'feature_selection_results_{timestamp}.json')
with open(json_file, 'w') as f:
    json.dump(results, f, indent=2)

print(f"\n✓ Results saved to: {json_file}")

# Create detailed report
report_file = os.path.join(results_dir, f'feature_selection_summary_{timestamp}.txt')
with open(report_file, 'w') as f:
    f.write("=" * 80 + "\n")
    f.write("PHASE 3: FEATURE SELECTION EXPERIMENTS - SUMMARY\n")
    f.write("=" * 80 + "\n\n")

    f.write(f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
    f.write(f"Baseline (all {len(feature_cols)} features): {baseline_acc:.4f} accuracy, {baseline_auc:.4f} AUC\n\n")

    f.write("=" * 80 + "\n")
    f.write("RESULTS BY METHOD AND FEATURE COUNT\n")
    f.write("=" * 80 + "\n\n")

    for method in ['RF_importance', 'RF_x_WR', 'RF_x_WES', 'RF_x_WIS']:
        f.write(f"\n{method}\n")
        f.write("-" * 80 + "\n")
        f.write(f"{'N Features':<12} {'Accuracy':<12} {'AUC':<12} {'Acc Change':<12} {'AUC Change':<12}\n")
        f.write("-" * 80 + "\n")

        method_results = [r for r in results['experiments'] if r['method'] == method]
        method_results = sorted(method_results, key=lambda x: x['n_features'])

        for r in method_results:
            f.write(f"{r['n_features']:<12} {r['accuracy']:<12.4f} {r['auc']:<12.4f} "
                   f"{r['acc_change']*100:+11.1f}% {r['auc_change']:+11.4f}\n")

    f.write("\n" + "=" * 80 + "\n")
    f.write("BEST RESULTS\n")
    f.write("=" * 80 + "\n\n")

    f.write(f"Best Accuracy: {best_acc['method']} with {best_acc['n_features']} features\n")
    f.write(f"  Accuracy: {best_acc['accuracy']:.4f} ({best_acc['acc_change']*100:+.1f}%)\n")
    f.write(f"  AUC: {best_acc['auc']:.4f}\n\n")

    f.write(f"Best AUC: {best_auc['method']} with {best_auc['n_features']} features\n")
    f.write(f"  Accuracy: {best_auc['accuracy']:.4f}\n")
    f.write(f"  AUC: {best_auc['auc']:.4f} ({best_auc['auc_change']:+.4f})\n")

print(f"✓ Summary saved to: {report_file}")

print("\n" + "=" * 80)
print("PHASE 3: FEATURE SELECTION COMPLETE!")
print("=" * 80)
