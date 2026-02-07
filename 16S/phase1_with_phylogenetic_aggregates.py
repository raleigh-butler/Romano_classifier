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
from scipy.stats import mannwhitneyu
import json
import os
from datetime import datetime

print("=" * 80)
print("PHASE 1: 16S RANDOM FOREST CLASSIFIER WITH PHYLOGENETIC AGGREGATES")
print("=" * 80)

# Create results directory
results_dir = '/Users/raleigh/Desktop/FIG/Romano_classifier/16S/phase1_phylo_results'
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

def add_phylogenetic_aggregates(data, taxonomy_file):
    """
    Add family, order, class, and phylum level aggregate features
    """
    print(f"\n  Adding phylogenetic aggregates...")

    # Load taxonomy mapping
    taxonomy = pd.read_csv(taxonomy_file)

    # Get list of genus columns in data (those starting with g__)
    genus_cols = [col for col in data.columns if col.startswith('g__')]

    # Create mapping from g__GenusName to GenusName for lookup
    genus_to_clean = {}
    for col in genus_cols:
        clean_name = col.replace('g__', '')
        genus_to_clean[col] = clean_name

    aggregates_added = 0

    # Family-level aggregates
    for family in taxonomy['Family'].dropna().unique():
        if family == 'Unknown' or family == '':
            continue

        # Find all genera in this family
        genera_in_family = taxonomy[taxonomy['Family'] == family]['Clean_Name'].tolist()

        # Find corresponding columns in data
        matching_cols = [f'g__{g}' for g in genera_in_family if f'g__{g}' in genus_cols]

        if len(matching_cols) > 0:
            data[f'Family_{family}'] = data[matching_cols].sum(axis=1)
            aggregates_added += 1

    # Order-level aggregates
    for order in taxonomy['Order'].dropna().unique():
        if order == 'Unknown' or order == '':
            continue

        genera_in_order = taxonomy[taxonomy['Order'] == order]['Clean_Name'].tolist()
        matching_cols = [f'g__{g}' for g in genera_in_order if f'g__{g}' in genus_cols]

        if len(matching_cols) > 0:
            data[f'Order_{order}'] = data[matching_cols].sum(axis=1)
            aggregates_added += 1

    # Class-level aggregates
    for cls in taxonomy['Class'].dropna().unique():
        if cls == 'Unknown' or cls == '':
            continue

        genera_in_class = taxonomy[taxonomy['Class'] == cls]['Clean_Name'].tolist()
        matching_cols = [f'g__{g}' for g in genera_in_class if f'g__{g}' in genus_cols]

        if len(matching_cols) > 0:
            data[f'Class_{cls}'] = data[matching_cols].sum(axis=1)
            aggregates_added += 1

    # Phylum-level aggregates
    for phylum in taxonomy['Phylum'].dropna().unique():
        if phylum == 'Unknown' or phylum == '':
            continue

        genera_in_phylum = taxonomy[taxonomy['Phylum'] == phylum]['Clean_Name'].tolist()
        matching_cols = [f'g__{g}' for g in genera_in_phylum if f'g__{g}' in genus_cols]

        if len(matching_cols) > 0:
            data[f'Phylum_{phylum}'] = data[matching_cols].sum(axis=1)
            aggregates_added += 1

    print(f"  Added {aggregates_added} phylogenetic aggregate features")
    print(f"  Total features now: {len(data.columns) - 3}")  # minus metadata

    return data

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
# STEP 1B: Add Phylogenetic Aggregates
# ============================================================================

print("\n" + "=" * 80)
print("ADDING PHYLOGENETIC AGGREGATES")
print("=" * 80)

taxonomy_file = base_path + '16s_comprehensive_taxonomy_mapping.csv'

print("\nProcessing UNWEIGHTED data...")
data_unweighted = add_phylogenetic_aggregates(data_unweighted, taxonomy_file)

print("\nProcessing WIS data...")
data_wis = add_phylogenetic_aggregates(data_wis, taxonomy_file)

print("\nProcessing WES data...")
data_wes = add_phylogenetic_aggregates(data_wes, taxonomy_file)

print("\nProcessing WR data...")
data_wr = add_phylogenetic_aggregates(data_wr, taxonomy_file)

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
# STEP 2B: Analyze PD vs HC Directionality
# ============================================================================

def analyze_feature_directionality(df, feature_names, p_threshold=0.05):
    """
    Calculate PD vs HC associations for all features
    Returns directionality information for each feature
    """
    print("\n--- Analyzing Feature Directionality (PD vs HC) ---")

    # Get PD and HC sample indices
    pd_samples = df[df['PD_flag'] == 1].index
    hc_samples = df[df['PD_flag'] == 0].index

    feature_directionality = {}

    for feature in feature_names:
        if feature in df.columns:
            pd_values = df.loc[pd_samples, feature].values
            hc_values = df.loc[hc_samples, feature].values

            # Calculate means
            pd_mean = np.mean(pd_values)
            hc_mean = np.mean(hc_values)

            # Mann-Whitney U test
            try:
                stat, p_value = mannwhitneyu(pd_values, hc_values, alternative='two-sided')

                # Effect size
                effect_size = pd_mean - hc_mean
                fold_change = pd_mean / hc_mean if hc_mean > 0 else 0

                # Determine direction
                if p_value < p_threshold:
                    if effect_size > 0:
                        direction = 'PD_elevated'
                        symbol = '↑'
                    else:
                        direction = 'HC_elevated'
                        symbol = '↓'
                else:
                    direction = 'not_significant'
                    symbol = '='

                feature_directionality[feature] = {
                    'pd_mean': float(pd_mean),
                    'hc_mean': float(hc_mean),
                    'effect_size': float(effect_size),
                    'fold_change': float(fold_change),
                    'p_value': float(p_value),
                    'direction': direction,
                    'symbol': symbol
                }
            except:
                feature_directionality[feature] = {
                    'pd_mean': float(pd_mean),
                    'hc_mean': float(hc_mean),
                    'effect_size': 0.0,
                    'fold_change': 0.0,
                    'p_value': 1.0,
                    'direction': 'error',
                    'symbol': '?'
                }

    # Count significant associations
    pd_elevated = sum(1 for f in feature_directionality.values() if f['direction'] == 'PD_elevated')
    hc_elevated = sum(1 for f in feature_directionality.values() if f['direction'] == 'HC_elevated')
    not_sig = sum(1 for f in feature_directionality.values() if f['direction'] == 'not_significant')

    print(f"  Analyzed {len(feature_directionality)} features")
    print(f"  - PD-elevated (p<{p_threshold}): {pd_elevated}")
    print(f"  - HC-elevated (p<{p_threshold}): {hc_elevated}")
    print(f"  - Not significant: {not_sig}")

    return feature_directionality

# ============================================================================
# STEP 3: Train and Evaluate Models
# ============================================================================

def train_and_evaluate(X, y, groups, model_name, df=None):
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
    feature_names = [col for col in df.columns if col not in ['Sample_ID', 'Study_2', 'PD_flag']]
    importances = rf.feature_importances_

    # Sort by importance
    indices = np.argsort(importances)[::-1]

    # -------------------------------------------------------------------------
    # Analyze PD vs HC directionality
    # -------------------------------------------------------------------------
    directionality = analyze_feature_directionality(df, feature_names, p_threshold=0.05)

    # Combine feature importance with directionality
    top_20_with_direction = []
    for i in indices[:20]:
        feature = feature_names[i]
        importance = float(importances[i])
        dir_info = directionality.get(feature, {})

        top_20_with_direction.append({
            'feature': feature,
            'importance': importance,
            'direction': dir_info.get('direction', 'unknown'),
            'symbol': dir_info.get('symbol', '?'),
            'pd_mean': dir_info.get('pd_mean', 0.0),
            'hc_mean': dir_info.get('hc_mean', 0.0),
            'p_value': dir_info.get('p_value', 1.0),
            'effect_size': dir_info.get('effect_size', 0.0)
        })

    results['top_20_features'] = top_20_with_direction
    results['feature_directionality_summary'] = {
        'pd_elevated': sum(1 for f in directionality.values() if f['direction'] == 'PD_elevated'),
        'hc_elevated': sum(1 for f in directionality.values() if f['direction'] == 'HC_elevated'),
        'not_significant': sum(1 for f in directionality.values() if f['direction'] == 'not_significant')
    }

    print(f"\nTop 10 Important Features with PD/HC Direction:")
    for i, item in enumerate(top_20_with_direction[:10], 1):
        print(f"  {i}. {item['symbol']} {item['feature']}: {item['importance']:.6f} ({item['direction']})")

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
results_unw = train_and_evaluate(X_unw, y_unw, groups_unw, "Unweighted (Baseline)", df=data_unweighted)
all_results.append(results_unw)

# WIS
X_wis, y_wis, groups_wis = prepare_data(data_wis)
results_wis = train_and_evaluate(X_wis, y_wis, groups_wis, "WIS (Impact Score Weighted)", df=data_wis)
all_results.append(results_wis)

# WES
X_wes, y_wes, groups_wes = prepare_data(data_wes)
results_wes = train_and_evaluate(X_wes, y_wes, groups_wes, "WES (Effect Size Weighted)", df=data_wes)
all_results.append(results_wes)

# WR
X_wr, y_wr, groups_wr = prepare_data(data_wr)
results_wr = train_and_evaluate(X_wr, y_wr, groups_wr, "WR (Robustness Weighted)", df=data_wr)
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
json_file = os.path.join(results_dir, f'phase1_phylo_results_{timestamp}.json')
with open(json_file, 'w') as f:
    json.dump(all_results, f, indent=2)

print(f"\n✓ Results saved to: {json_file}")

# Save summary report
report_file = os.path.join(results_dir, f'phase1_phylo_summary_{timestamp}.txt')
with open(report_file, 'w') as f:
    f.write("=" * 80 + "\n")
    f.write("PHASE 1: 16S RF CLASSIFIER WITH PHYLOGENETIC AGGREGATES - SUMMARY\n")
    f.write("=" * 80 + "\n\n")

    f.write(f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
    f.write(f"Dataset: 16S genus-level data WITH phylogenetic aggregates\n")
    f.write(f"Samples: 1,290 (7 studies)\n")
    f.write(f"Features: ~1,293 genera + Family/Order/Class/Phylum aggregates\n\n")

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

    f.write("\n" + "=" * 80 + "\n")
    f.write("TOP FEATURES WITH PD/HC DIRECTIONALITY\n")
    f.write("=" * 80 + "\n\n")

    for result in all_results:
        f.write(f"\n{result['model_name']}:\n")
        f.write("-" * 80 + "\n")
        f.write(f"{'Rank':<6} {'Dir':<4} {'Feature':<40} {'Importance':<12} {'P-value':<10}\n")
        f.write("-" * 80 + "\n")

        for i, feat in enumerate(result['top_20_features'][:15], 1):
            dir_str = "PD↑" if feat['direction'] == 'PD_elevated' else "HC↑" if feat['direction'] == 'HC_elevated' else "n.s."
            f.write(f"{i:<6} {dir_str:<4} {feat['feature']:<40} {feat['importance']:<12.6f} {feat['p_value']:<10.4f}\n")

        # Add summary
        f.write(f"\nDirectionality Summary:\n")
        f.write(f"  PD-elevated features: {result['feature_directionality_summary']['pd_elevated']}\n")
        f.write(f"  HC-elevated features: {result['feature_directionality_summary']['hc_elevated']}\n")
        f.write(f"  Not significant: {result['feature_directionality_summary']['not_significant']}\n")

print(f"✓ Summary report saved to: {report_file}")

print("\n" + "=" * 80)
print("PHASE 1 WITH PHYLOGENETIC AGGREGATES COMPLETE!")
print("=" * 80)
