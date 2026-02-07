#!/usr/bin/env python3
"""
Phase 2: Combined 16S + SMG Random Forest Classifier
Merge features from both 16S and SMG data for improved prediction
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, roc_auc_score, classification_report, confusion_matrix
from scipy.stats import mannwhitneyu
import json
import os
from datetime import datetime

print("=" * 80)
print("PHASE 2: COMBINED 16S + SMG CLASSIFIER")
print("=" * 80)

# Create results directory
results_dir = '/Users/raleigh/Desktop/FIG/Romano_classifier/phase2_combined_results'
os.makedirs(results_dir, exist_ok=True)

# ============================================================================
# STEP 1: Load 16S Data
# ============================================================================

def load_and_merge_16s(part1_file, part2_file):
    """Load and merge 16S part1 and part2"""
    print(f"\nLoading 16S data...")

    part1 = pd.read_csv(part1_file, sep='\t')
    part2 = pd.read_csv(part2_file, sep='\t')

    # Verify sample order matches
    if not (part1['Sample_ID'] == part2['Sample_ID']).all():
        raise ValueError("16S Sample IDs don't match between part1 and part2!")

    # Merge: keep metadata from part1, add features from part2
    metadata_cols = ['Sample_ID', 'Study_2', 'PD_flag']
    part2_features = [col for col in part2.columns if col not in metadata_cols]

    merged = pd.concat([part1, part2[part2_features]], axis=1)

    print(f"  16S: {merged.shape[0]} samples × {len(merged.columns) - 3} features")

    return merged

def load_and_merge_smg(part_files):
    """Load and merge SMG parts 1-5"""
    print(f"\nLoading SMG data...")

    parts = []
    for i, file in enumerate(part_files, 1):
        part = pd.read_csv(file, sep='\t')
        parts.append(part)
        print(f"  Part {i}: {part.shape}")

    # Verify all parts have same Sample_IDs
    sample_ids = parts[0]['Sample_ID']
    for i, part in enumerate(parts[1:], 2):
        if not (sample_ids == part['Sample_ID']).all():
            raise ValueError(f"SMG Sample IDs don't match in part {i}!")

    # Merge all parts
    metadata_cols = ['Sample_ID', 'Study', 'PD_flag']

    # Start with part1 (has metadata)
    merged = parts[0].copy()

    # Add features from other parts
    for i, part in enumerate(parts[1:], 2):
        feature_cols = [col for col in part.columns if col not in metadata_cols]
        merged = pd.concat([merged, part[feature_cols]], axis=1)

    # Rename Study to Study_2 for consistency with 16S
    if 'Study' in merged.columns:
        merged.rename(columns={'Study': 'Study_2'}, inplace=True)

    print(f"  SMG merged: {merged.shape[0]} samples × {len(merged.columns) - 3} features")

    return merged

print("\n" + "=" * 80)
print("LOADING DATA")
print("=" * 80)

# Load 16S data (WR - best performer from Phase 1)
base_16s = '/Users/raleigh/Desktop/FIG/Romano_classifier/16S/'
data_16s = load_and_merge_16s(
    base_16s + 'WR_16s_P1_romano_2025.tsv',
    base_16s + 'WR_16s_P2_romano_2025.tsv'
)

# Load SMG data (WR)
base_smg = '/Users/raleigh/Desktop/FIG/Romano_part8/Data/'
data_smg = load_and_merge_smg([
    base_smg + 'WR_smg_P1_romano_2025.tsv',
    base_smg + 'WR_smg_P2_romano_2025.tsv',
    base_smg + 'WR_smg_P3_romano_2025.tsv',
    base_smg + 'WR_smg_P4_romano_2025.tsv',
    base_smg + 'WR_smg_P5_romano_2025.tsv'
])

# ============================================================================
# STEP 2: Add Phylogenetic Aggregates to 16S
# ============================================================================

def add_phylogenetic_aggregates(data, taxonomy_file, data_type):
    """Add phylogenetic aggregates"""
    print(f"\n  Adding phylogenetic aggregates to {data_type}...")

    taxonomy = pd.read_csv(taxonomy_file)

    # Get genus columns
    if data_type == '16S':
        genus_cols = [col for col in data.columns if col.startswith('g__')]
    else:  # SMG
        genus_cols = [col for col in data.columns if '_[' in col or col.startswith('g__')]

    aggregates_added = 0

    # Family-level
    for family in taxonomy['Family'].dropna().unique():
        if family in ['Unknown', '']:
            continue
        genera = taxonomy[taxonomy['Family'] == family]['Clean_Name'].tolist()

        if data_type == '16S':
            matching = [f'g__{g}' for g in genera if f'g__{g}' in genus_cols]
        else:
            matching = [col for col in genus_cols for g in genera if g in col]

        if len(matching) > 0:
            data[f'Family_{family}'] = data[matching].sum(axis=1)
            aggregates_added += 1

    # Order-level
    for order in taxonomy['Order'].dropna().unique():
        if order in ['Unknown', '']:
            continue
        genera = taxonomy[taxonomy['Order'] == order]['Clean_Name'].tolist()

        if data_type == '16S':
            matching = [f'g__{g}' for g in genera if f'g__{g}' in genus_cols]
        else:
            matching = [col for col in genus_cols for g in genera if g in col]

        if len(matching) > 0:
            data[f'Order_{order}'] = data[matching].sum(axis=1)
            aggregates_added += 1

    # Class-level
    for cls in taxonomy['Class'].dropna().unique():
        if cls in ['Unknown', '']:
            continue
        genera = taxonomy[taxonomy['Class'] == cls]['Clean_Name'].tolist()

        if data_type == '16S':
            matching = [f'g__{g}' for g in genera if f'g__{g}' in genus_cols]
        else:
            matching = [col for col in genus_cols for g in genera if g in col]

        if len(matching) > 0:
            data[f'Class_{cls}'] = data[matching].sum(axis=1)
            aggregates_added += 1

    # Phylum-level
    for phylum in taxonomy['Phylum'].dropna().unique():
        if phylum in ['Unknown', '']:
            continue
        genera = taxonomy[taxonomy['Phylum'] == phylum]['Clean_Name'].tolist()

        if data_type == '16S':
            matching = [f'g__{g}' for g in genera if f'g__{g}' in genus_cols]
        else:
            matching = [col for col in genus_cols for g in genera if g in col]

        if len(matching) > 0:
            data[f'Phylum_{phylum}'] = data[matching].sum(axis=1)
            aggregates_added += 1

    print(f"  Added {aggregates_added} phylogenetic aggregates")
    print(f"  Total features: {len(data.columns) - 3}")

    return data

print("\n" + "=" * 80)
print("ADDING PHYLOGENETIC AGGREGATES")
print("=" * 80)

data_16s = add_phylogenetic_aggregates(
    data_16s,
    base_16s + '16s_comprehensive_taxonomy_mapping.csv',
    '16S'
)

data_smg = add_phylogenetic_aggregates(
    data_smg,
    '/Users/raleigh/Desktop/FIG/Romano_part8/smg_comprehensive_taxonomy_mapping.csv',
    'SMG'
)

# ============================================================================
# STEP 3: Merge 16S and SMG on Common Samples
# ============================================================================

print("\n" + "=" * 80)
print("MERGING 16S AND SMG DATA")
print("=" * 80)

# Find common samples
common_samples = set(data_16s['Sample_ID']).intersection(set(data_smg['Sample_ID']))
print(f"\nCommon samples: {len(common_samples)}")
print(f"  16S only: {len(data_16s) - len(common_samples)}")
print(f"  SMG only: {len(data_smg) - len(common_samples)}")

# Filter to common samples
data_16s_common = data_16s[data_16s['Sample_ID'].isin(common_samples)].copy()
data_smg_common = data_smg[data_smg['Sample_ID'].isin(common_samples)].copy()

# Sort by Sample_ID for consistent merge
data_16s_common = data_16s_common.sort_values('Sample_ID').reset_index(drop=True)
data_smg_common = data_smg_common.sort_values('Sample_ID').reset_index(drop=True)

# Verify order matches
if not (data_16s_common['Sample_ID'] == data_smg_common['Sample_ID']).all():
    raise ValueError("Sample order mismatch after sorting!")

# Get feature columns (exclude metadata)
features_16s = [col for col in data_16s_common.columns if col not in ['Sample_ID', 'Study_2', 'PD_flag']]
features_smg = [col for col in data_smg_common.columns if col not in ['Sample_ID', 'Study_2', 'PD_flag']]

# Rename features to avoid collisions
data_16s_features = data_16s_common[features_16s].copy()
data_16s_features.columns = ['16S_' + col for col in features_16s]

data_smg_features = data_smg_common[features_smg].copy()
data_smg_features.columns = ['SMG_' + col for col in features_smg]

# Merge: metadata + 16S features + SMG features
data_combined = pd.concat([
    data_16s_common[['Sample_ID', 'Study_2', 'PD_flag']],
    data_16s_features,
    data_smg_features
], axis=1)

print(f"\nCombined dataset:")
print(f"  Samples: {len(data_combined)}")
print(f"  16S features: {len(features_16s)}")
print(f"  SMG features: {len(features_smg)}")
print(f"  Total features: {len(features_16s) + len(features_smg)}")

# Check class balance
pd_count = data_combined['PD_flag'].sum()
hc_count = len(data_combined) - pd_count
print(f"  PD: {pd_count} ({pd_count/len(data_combined)*100:.1f}%)")
print(f"  HC: {hc_count} ({hc_count/len(data_combined)*100:.1f}%)")

# ============================================================================
# STEP 4: Train/Test Split
# ============================================================================

print("\n" + "=" * 80)
print("CREATING TRAIN/TEST SPLIT")
print("=" * 80)

feature_cols = [col for col in data_combined.columns if col not in ['Sample_ID', 'Study_2', 'PD_flag']]
X = data_combined[feature_cols].values
y = data_combined['PD_flag'].values
sample_ids = data_combined['Sample_ID'].values
studies = data_combined['Study_2'].values

# 80/20 split
X_train, X_test, y_train, y_test, idx_train, idx_test = train_test_split(
    X, y, np.arange(len(y)),
    test_size=0.2,
    random_state=42,
    stratify=y
)

train_sample_ids = sample_ids[idx_train]
test_sample_ids = sample_ids[idx_test]

print(f"\nTrain set: {len(y_train)} samples")
print(f"  PD: {np.sum(y_train)} ({np.sum(y_train)/len(y_train)*100:.1f}%)")
print(f"  HC: {len(y_train) - np.sum(y_train)} ({(len(y_train) - np.sum(y_train))/len(y_train)*100:.1f}%)")

print(f"\nTest set: {len(y_test)} samples")
print(f"  True PD: {np.sum(y_test)} ({np.sum(y_test)/len(y_test)*100:.1f}%)")
print(f"  True HC: {len(y_test) - np.sum(y_test)} ({(len(y_test) - np.sum(y_test))/len(y_test)*100:.1f}%)")

# ============================================================================
# STEP 5: Train Random Forest
# ============================================================================

print("\n" + "=" * 80)
print("TRAINING RANDOM FOREST ON COMBINED 16S + SMG DATA")
print("=" * 80)

rf = RandomForestClassifier(
    n_estimators=200,
    max_depth=None,
    min_samples_leaf=5,
    max_features='sqrt',
    class_weight='balanced',
    random_state=42,
    n_jobs=-1
)

print("\nTraining model...")
rf.fit(X_train, y_train)
print("✓ Model trained")

# Training performance
y_train_pred = rf.predict(X_train)
y_train_pred_proba = rf.predict_proba(X_train)[:, 1]
train_acc = accuracy_score(y_train, y_train_pred)
train_auc = roc_auc_score(y_train, y_train_pred_proba)

print(f"\nTraining Set Performance:")
print(f"  Accuracy: {train_acc:.4f} ({train_acc*100:.1f}%)")
print(f"  AUC: {train_auc:.4f}")

# ============================================================================
# STEP 6: Test Set Prediction
# ============================================================================

print("\n" + "=" * 80)
print("PREDICTING ON TEST SET")
print("=" * 80)

y_test_pred = rf.predict(X_test)
y_test_pred_proba = rf.predict_proba(X_test)[:, 1]

test_acc = accuracy_score(y_test, y_test_pred)
test_auc = roc_auc_score(y_test, y_test_pred_proba)

print(f"\nTest Set Performance:")
print(f"  Accuracy: {test_acc:.4f} ({test_acc*100:.1f}%)")
print(f"  AUC: {test_auc:.4f}")

# Confusion matrix
cm = confusion_matrix(y_test, y_test_pred)
tn, fp, fn, tp = cm.ravel()

print(f"\nConfusion Matrix:")
print(f"                 Predicted HC    Predicted PD")
print(f"  True HC        {tn:>12}    {fp:>12}")
print(f"  True PD        {fn:>12}    {tp:>12}")

print(f"\nDetailed Metrics:")
print(f"  Sensitivity: {tp/(tp+fn):.4f}")
print(f"  Specificity: {tn/(tn+fp):.4f}")
print(f"  Precision: {tp/(tp+fp):.4f}")

# ============================================================================
# STEP 7: Feature Importance Analysis
# ============================================================================

print("\n" + "=" * 80)
print("ANALYZING FEATURE IMPORTANCES")
print("=" * 80)

importances = rf.feature_importances_
indices = np.argsort(importances)[::-1]

# Get top 20 features
top_20_features = []
for i in indices[:20]:
    feature = feature_cols[i]
    importance = float(importances[i])

    # Determine source
    if feature.startswith('16S_'):
        source = '16S'
        clean_name = feature.replace('16S_', '')
    else:
        source = 'SMG'
        clean_name = feature.replace('SMG_', '')

    top_20_features.append({
        'rank': len(top_20_features) + 1,
        'feature': clean_name,
        'source': source,
        'importance': importance
    })

print(f"\nTop 20 Features:")
print(f"{'Rank':<6} {'Source':<6} {'Feature':<50} {'Importance':<12}")
print("-" * 80)
for feat in top_20_features:
    print(f"{feat['rank']:<6} {feat['source']:<6} {feat['feature']:<50} {feat['importance']:<12.6f}")

# Count source distribution in top features
source_counts = {'16S': 0, 'SMG': 0}
for feat in top_20_features:
    source_counts[feat['source']] += 1

print(f"\nTop 20 Feature Sources:")
print(f"  16S: {source_counts['16S']}")
print(f"  SMG: {source_counts['SMG']}")

# ============================================================================
# STEP 8: Comparison with 16S-Only Baseline
# ============================================================================

print("\n" + "=" * 80)
print("COMPARISON: COMBINED vs 16S-ONLY")
print("=" * 80)

# Note: This is approximate comparison - would need same exact samples for perfect comparison
print(f"\n16S-Only (Phase 1 train/test split):")
print(f"  Test Accuracy: 73.3%")
print(f"  Test AUC: 0.8302")

print(f"\nCombined 16S + SMG (this run):")
print(f"  Test Accuracy: {test_acc*100:.1f}%")
print(f"  Test AUC: {test_auc:.4f}")

improvement_acc = test_acc - 0.733
improvement_auc = test_auc - 0.8302

print(f"\nImprovement:")
print(f"  Accuracy: {improvement_acc*100:+.1f} percentage points")
print(f"  AUC: {improvement_auc:+.4f}")

if improvement_acc > 0:
    print(f"\n✓ Combined model is BETTER by {improvement_acc*100:.1f}%")
elif improvement_acc < -0.02:
    print(f"\n✗ Combined model is WORSE by {abs(improvement_acc)*100:.1f}%")
else:
    print(f"\n= Combined model is SIMILAR (difference < 2%)")

# ============================================================================
# STEP 9: Save Results
# ============================================================================

timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

# Save test predictions
test_results = pd.DataFrame({
    'Sample_ID': test_sample_ids,
    'True_Status': ['PD' if y == 1 else 'HC' for y in y_test],
    'Predicted_Status': ['PD' if y == 1 else 'HC' for y in y_test_pred],
    'Predicted_Probability_PD': y_test_pred_proba,
    'Correct': y_test == y_test_pred
})

predictions_file = os.path.join(results_dir, f'combined_predictions_{timestamp}.tsv')
test_results.to_csv(predictions_file, sep='\t', index=False)
print(f"\n✓ Predictions saved to: {predictions_file}")

# Save results JSON
results = {
    'timestamp': timestamp,
    'model': 'Combined 16S + SMG (WR weighting + phylogenetic aggregates)',
    'data': {
        'n_samples': int(len(data_combined)),
        'n_16s_features': len(features_16s),
        'n_smg_features': len(features_smg),
        'n_total_features': len(feature_cols)
    },
    'train_set': {
        'n_samples': int(len(y_train)),
        'accuracy': float(train_acc),
        'auc': float(train_auc)
    },
    'test_set': {
        'n_samples': int(len(y_test)),
        'accuracy': float(test_acc),
        'auc': float(test_auc),
        'sensitivity': float(tp/(tp+fn)),
        'specificity': float(tn/(tn+fp)),
        'precision': float(tp/(tp+fp)),
        'confusion_matrix': {
            'tn': int(tn), 'fp': int(fp),
            'fn': int(fn), 'tp': int(tp)
        }
    },
    'comparison_to_16s_only': {
        'baseline_accuracy': 0.733,
        'baseline_auc': 0.8302,
        'improvement_accuracy': float(improvement_acc),
        'improvement_auc': float(improvement_auc)
    },
    'top_20_features': top_20_features
}

json_file = os.path.join(results_dir, f'combined_results_{timestamp}.json')
with open(json_file, 'w') as f:
    json.dump(results, f, indent=2)

print(f"✓ Results saved to: {json_file}")

# Summary report
report_file = os.path.join(results_dir, f'combined_summary_{timestamp}.txt')
with open(report_file, 'w') as f:
    f.write("=" * 80 + "\n")
    f.write("PHASE 2: COMBINED 16S + SMG CLASSIFIER - SUMMARY\n")
    f.write("=" * 80 + "\n\n")

    f.write(f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
    f.write(f"Model: Random Forest with WR weighting + phylogenetic aggregates\n")
    f.write(f"Data: Combined 16S + SMG (common samples only)\n\n")

    f.write(f"Dataset:\n")
    f.write(f"  Total samples: {len(data_combined)}\n")
    f.write(f"  16S features: {len(features_16s)}\n")
    f.write(f"  SMG features: {len(features_smg)}\n")
    f.write(f"  Total features: {len(feature_cols)}\n\n")

    f.write("=" * 80 + "\n")
    f.write("TEST SET PERFORMANCE\n")
    f.write("=" * 80 + "\n\n")

    f.write(f"Accuracy: {test_acc:.4f} ({test_acc*100:.1f}%)\n")
    f.write(f"AUC: {test_auc:.4f}\n\n")

    f.write(f"Confusion Matrix:\n")
    f.write(f"                 Predicted HC    Predicted PD\n")
    f.write(f"  True HC        {tn:>12}    {fp:>12}\n")
    f.write(f"  True PD        {fn:>12}    {tp:>12}\n\n")

    f.write(f"Sensitivity: {tp/(tp+fn):.4f}\n")
    f.write(f"Specificity: {tn/(tn+fp):.4f}\n")
    f.write(f"Precision: {tp/(tp+fp):.4f}\n\n")

    f.write("=" * 80 + "\n")
    f.write("COMPARISON TO 16S-ONLY BASELINE\n")
    f.write("=" * 80 + "\n\n")

    f.write(f"16S-Only (Phase 1): 73.3% accuracy, 0.8302 AUC\n")
    f.write(f"Combined 16S+SMG:    {test_acc*100:.1f}% accuracy, {test_auc:.4f} AUC\n")
    f.write(f"Improvement:        {improvement_acc*100:+.1f} percentage points, {improvement_auc:+.4f} AUC\n\n")

    f.write("=" * 80 + "\n")
    f.write("TOP 20 FEATURES\n")
    f.write("=" * 80 + "\n\n")

    f.write(f"{'Rank':<6} {'Source':<6} {'Feature':<50} {'Importance':<12}\n")
    f.write("-" * 80 + "\n")
    for feat in top_20_features:
        f.write(f"{feat['rank']:<6} {feat['source']:<6} {feat['feature']:<50} {feat['importance']:<12.6f}\n")

    f.write(f"\nTop 20 breakdown: {source_counts['16S']} from 16S, {source_counts['SMG']} from SMG\n")

print(f"✓ Summary saved to: {report_file}")

print("\n" + "=" * 80)
print("PHASE 2: COMBINED 16S + SMG ANALYSIS COMPLETE!")
print("=" * 80)
print(f"\nFinal Result: {test_acc*100:.1f}% accuracy on test set")
print(f"Improvement over 16S-only: {improvement_acc*100:+.1f} percentage points")
