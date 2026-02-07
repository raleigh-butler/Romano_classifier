#!/usr/bin/env python3
"""
Phase 2: SMG (Shotgun Metagenomics) Random Forest Classifier
with Phylogenetic Aggregates and Directionality Analysis
Compare SMG performance to 16S baseline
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
print("PHASE 2: SMG CLASSIFIER WITH PHYLOGENETIC AGGREGATES")
print("=" * 80)

# Create results directory
results_dir = '/Users/raleigh/Desktop/FIG/Romano_classifier/phase2_smg_results'
os.makedirs(results_dir, exist_ok=True)

# ============================================================================
# STEP 1: Load SMG Data
# ============================================================================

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

    # Rename Study to Study_2 for consistency
    if 'Study' in merged.columns:
        merged.rename(columns={'Study': 'Study_2'}, inplace=True)

    print(f"  SMG merged: {merged.shape[0]} samples × {len(merged.columns) - 3} features")

    return merged

print("\n" + "=" * 80)
print("LOADING DATA")
print("=" * 80)

base_smg = '/Users/raleigh/Desktop/FIG/Romano_part8/Data/'
data_smg = load_and_merge_smg([
    base_smg + 'WR_smg_P1_romano_2025.tsv',
    base_smg + 'WR_smg_P2_romano_2025.tsv',
    base_smg + 'WR_smg_P3_romano_2025.tsv',
    base_smg + 'WR_smg_P4_romano_2025.tsv',
    base_smg + 'WR_smg_P5_romano_2025.tsv'
])

# ============================================================================
# STEP 2: Add Phylogenetic Aggregates to SMG
# ============================================================================

def add_phylogenetic_aggregates_smg(data, taxonomy_file):
    """Add phylogenetic aggregates to SMG data"""
    print(f"\n  Adding phylogenetic aggregates to SMG...")

    taxonomy = pd.read_csv(taxonomy_file)

    # Get feature columns (species-level markers)
    feature_cols = [col for col in data.columns if col not in ['Sample_ID', 'Study_2', 'PD_flag']]

    print(f"  Starting features: {len(feature_cols)}")

    aggregates_added = 0
    aggregate_features = {}

    # Family-level aggregates
    print(f"  Building Family-level aggregates...")
    for family in taxonomy['Family'].dropna().unique():
        if family in ['Unknown', '']:
            continue

        # Get all genera in this family
        genera_in_family = taxonomy[taxonomy['Family'] == family]['Clean_Name'].tolist()

        # Find matching feature columns (species contain genus name)
        matching_cols = []
        for col in feature_cols:
            for genus in genera_in_family:
                if genus in col:
                    matching_cols.append(col)
                    break

        if len(matching_cols) > 0:
            aggregate_features[f'Family_{family}'] = data[matching_cols].sum(axis=1)
            aggregates_added += 1

    # Order-level aggregates
    print(f"  Building Order-level aggregates...")
    for order in taxonomy['Order'].dropna().unique():
        if order in ['Unknown', '']:
            continue

        genera_in_order = taxonomy[taxonomy['Order'] == order]['Clean_Name'].tolist()

        matching_cols = []
        for col in feature_cols:
            for genus in genera_in_order:
                if genus in col:
                    matching_cols.append(col)
                    break

        if len(matching_cols) > 0:
            aggregate_features[f'Order_{order}'] = data[matching_cols].sum(axis=1)
            aggregates_added += 1

    # Class-level aggregates
    print(f"  Building Class-level aggregates...")
    for cls in taxonomy['Class'].dropna().unique():
        if cls in ['Unknown', '']:
            continue

        genera_in_class = taxonomy[taxonomy['Class'] == cls]['Clean_Name'].tolist()

        matching_cols = []
        for col in feature_cols:
            for genus in genera_in_class:
                if genus in col:
                    matching_cols.append(col)
                    break

        if len(matching_cols) > 0:
            aggregate_features[f'Class_{cls}'] = data[matching_cols].sum(axis=1)
            aggregates_added += 1

    # Phylum-level aggregates
    print(f"  Building Phylum-level aggregates...")
    for phylum in taxonomy['Phylum'].dropna().unique():
        if phylum in ['Unknown', '']:
            continue

        genera_in_phylum = taxonomy[taxonomy['Phylum'] == phylum]['Clean_Name'].tolist()

        matching_cols = []
        for col in feature_cols:
            for genus in genera_in_phylum:
                if genus in col:
                    matching_cols.append(col)
                    break

        if len(matching_cols) > 0:
            aggregate_features[f'Phylum_{phylum}'] = data[matching_cols].sum(axis=1)
            aggregates_added += 1

    # Add all aggregates to dataframe at once (more efficient)
    if aggregates_added > 0:
        aggregates_df = pd.DataFrame(aggregate_features, index=data.index)
        data = pd.concat([data, aggregates_df], axis=1)

    print(f"  Added {aggregates_added} phylogenetic aggregates")
    print(f"  Total features: {len(data.columns) - 3}")

    return data, aggregates_added

print("\n" + "=" * 80)
print("ADDING PHYLOGENETIC AGGREGATES")
print("=" * 80)

data_smg, aggregates_added = add_phylogenetic_aggregates_smg(
    data_smg,
    '/Users/raleigh/Desktop/FIG/Romano_part8/smg_comprehensive_taxonomy_mapping.csv'
)

# ============================================================================
# STEP 3: Train/Test Split
# ============================================================================

print("\n" + "=" * 80)
print("CREATING TRAIN/TEST SPLIT")
print("=" * 80)

feature_cols = [col for col in data_smg.columns if col not in ['Sample_ID', 'Study_2', 'PD_flag']]
X = data_smg[feature_cols].values
y = data_smg['PD_flag'].values
sample_ids = data_smg['Sample_ID'].values
studies = data_smg['Study_2'].values

# 80/20 split
X_train, X_test, y_train, y_test, idx_train, idx_test = train_test_split(
    X, y, np.arange(len(y)),
    test_size=0.2,
    random_state=42,
    stratify=y
)

train_sample_ids = sample_ids[idx_train]
test_sample_ids = sample_ids[idx_test]
train_studies = studies[idx_train]
test_studies = studies[idx_test]

print(f"\nTrain set: {len(y_train)} samples")
print(f"  - PD: {np.sum(y_train)} ({np.sum(y_train)/len(y_train)*100:.1f}%)")
print(f"  - HC: {len(y_train) - np.sum(y_train)} ({(len(y_train) - np.sum(y_train))/len(y_train)*100:.1f}%)")
print(f"  - Studies: {', '.join(np.unique(train_studies))}")

print(f"\nTest set: {len(y_test)} samples (TREATED AS UNKNOWN)")
print(f"  - True PD: {np.sum(y_test)} ({np.sum(y_test)/len(y_test)*100:.1f}%)")
print(f"  - True HC: {len(y_test) - np.sum(y_test)} ({(len(y_test) - np.sum(y_test))/len(y_test)*100:.1f}%)")
print(f"  - Studies: {', '.join(np.unique(test_studies))}")

# ============================================================================
# STEP 4: Train Random Forest
# ============================================================================

print("\n" + "=" * 80)
print("TRAINING RANDOM FOREST ON SMG DATA")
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

print(f"\nTraining Set Performance (sanity check):")
print(f"  Accuracy: {train_acc:.4f} ({train_acc*100:.1f}%)")
print(f"  AUC: {train_auc:.4f}")

# ============================================================================
# STEP 5: Test Set Prediction
# ============================================================================

print("\n" + "=" * 80)
print("PREDICTING ON TEST SET")
print("=" * 80)

print("\nMaking predictions on test set...")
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
print(f"  True Positives (correctly predicted PD): {tp}")
print(f"  True Negatives (correctly predicted HC): {tn}")
print(f"  False Positives (HC predicted as PD): {fp}")
print(f"  False Negatives (PD predicted as HC): {fn}")
print(f"  Sensitivity (True Positive Rate): {tp/(tp+fn):.4f}")
print(f"  Specificity (True Negative Rate): {tn/(tn+fp):.4f}")
print(f"  Precision (Positive Predictive Value): {tp/(tp+fp):.4f}")

# Confidence levels
test_results = pd.DataFrame({
    'Sample_ID': test_sample_ids,
    'Study': test_studies,
    'True_Status': ['PD' if y == 1 else 'HC' for y in y_test],
    'Predicted_Status': ['PD' if y == 1 else 'HC' for y in y_test_pred],
    'Predicted_Probability_PD': y_test_pred_proba,
    'Correct': y_test == y_test_pred
})

test_results['Confidence'] = test_results['Predicted_Probability_PD'].apply(
    lambda p: 'High' if (p > 0.7 or p < 0.3) else 'Medium' if (p > 0.6 or p < 0.4) else 'Low'
)

print(f"\nPrediction Accuracy by Confidence Level:")
for conf in ['High', 'Medium', 'Low']:
    subset = test_results[test_results['Confidence'] == conf]
    if len(subset) > 0:
        acc = subset['Correct'].sum() / len(subset)
        print(f"  {conf:<10}: {acc:.4f} ({acc*100:.1f}%) - {len(subset)} samples")

# ============================================================================
# STEP 6: Feature Importance Analysis with Directionality
# ============================================================================

print("\n" + "=" * 80)
print("ANALYZING FEATURE IMPORTANCES")
print("=" * 80)

importances = rf.feature_importances_
indices = np.argsort(importances)[::-1]

# Calculate directionality on TRAINING set
print("\nCalculating PD vs HC directionality on training set...")

train_df = pd.DataFrame(X_train, columns=feature_cols)
train_df['PD_flag'] = y_train

pd_samples = train_df[train_df['PD_flag'] == 1].index
hc_samples = train_df[train_df['PD_flag'] == 0].index

feature_info = []

for i in indices[:20]:
    feature = feature_cols[i]
    importance = float(importances[i])

    # Calculate directionality
    pd_values = train_df.loc[pd_samples, feature].values
    hc_values = train_df.loc[hc_samples, feature].values

    pd_mean = np.mean(pd_values)
    hc_mean = np.mean(hc_values)

    try:
        stat, p_value = mannwhitneyu(pd_values, hc_values, alternative='two-sided')
        effect_size = pd_mean - hc_mean

        if p_value < 0.05:
            direction = 'PD_elevated' if effect_size > 0 else 'HC_elevated'
            symbol = '↑' if effect_size > 0 else '↓'
        else:
            direction = 'not_significant'
            symbol = '='
    except:
        p_value = 1.0
        direction = 'error'
        symbol = '?'

    feature_info.append({
        'feature': feature,
        'importance': importance,
        'direction': direction,
        'symbol': symbol,
        'p_value': p_value,
        'pd_mean': float(pd_mean),
        'hc_mean': float(hc_mean)
    })

print(f"\nTop 20 Features with PD/HC Direction:")
print(f"{'Rank':<6} {'Dir':<4} {'Feature':<60} {'Importance':<12} {'P-value':<10}")
print("-" * 100)
for i, feat in enumerate(feature_info, 1):
    dir_str = "PD↑" if feat['direction'] == 'PD_elevated' else "HC↑" if feat['direction'] == 'HC_elevated' else "n.s."
    # Truncate long feature names
    feat_name = feat['feature'][:58] if len(feat['feature']) > 58 else feat['feature']
    print(f"{i:<6} {dir_str:<4} {feat_name:<60} {feat['importance']:<12.6f} {feat['p_value']:<10.4f}")

# Count phylogenetic vs species-level features
phylo_count = sum(1 for f in feature_info if any(x in f['feature'] for x in ['Family_', 'Order_', 'Class_', 'Phylum_']))
species_count = len(feature_info) - phylo_count

print(f"\nTop 20 Feature Breakdown:")
print(f"  Phylogenetic aggregates: {phylo_count}")
print(f"  Species-level features: {species_count}")

# ============================================================================
# STEP 7: Compare to 16S Baseline
# ============================================================================

print("\n" + "=" * 80)
print("COMPARISON: SMG vs 16S BASELINE")
print("=" * 80)

print(f"\n16S (Phase 1 with phylogenetic aggregates):")
print(f"  Samples: 1,290")
print(f"  Features: ~1,718 (genera + aggregates)")
print(f"  Test Accuracy: 73.3%")
print(f"  Test AUC: 0.8302")

print(f"\nSMG (this run with phylogenetic aggregates):")
print(f"  Samples: {len(data_smg)}")
print(f"  Features: {len(feature_cols)} (species + aggregates)")
print(f"  Test Accuracy: {test_acc*100:.1f}%")
print(f"  Test AUC: {test_auc:.4f}")

improvement_acc = test_acc - 0.733
improvement_auc = test_auc - 0.8302

print(f"\nDifference (SMG - 16S):")
print(f"  Accuracy: {improvement_acc*100:+.1f} percentage points")
print(f"  AUC: {improvement_auc:+.4f}")

if improvement_acc > 0.02:
    print(f"\n✓ SMG is BETTER by {improvement_acc*100:.1f}%")
elif improvement_acc < -0.02:
    print(f"\n✗ SMG is WORSE by {abs(improvement_acc)*100:.1f}%")
else:
    print(f"\n= SMG and 16S are SIMILAR (difference < 2%)")

# ============================================================================
# STEP 8: Save Results
# ============================================================================

timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

# Save test predictions
predictions_file = os.path.join(results_dir, f'smg_predictions_{timestamp}.tsv')
test_results.to_csv(predictions_file, sep='\t', index=False)
print(f"\n✓ Predictions saved to: {predictions_file}")

# Save results JSON
results = {
    'timestamp': timestamp,
    'model': 'SMG (Shotgun Metagenomics) - WR weighting + phylogenetic aggregates',
    'data': {
        'n_samples': int(len(data_smg)),
        'n_features': len(feature_cols),
        'n_phylogenetic_aggregates': aggregates_added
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
    'comparison_to_16s': {
        'baseline_16s_accuracy': 0.733,
        'baseline_16s_auc': 0.8302,
        'improvement_accuracy': float(improvement_acc),
        'improvement_auc': float(improvement_auc)
    },
    'top_20_features': feature_info
}

json_file = os.path.join(results_dir, f'smg_results_{timestamp}.json')
with open(json_file, 'w') as f:
    json.dump(results, f, indent=2)

print(f"✓ Results saved to: {json_file}")

# Summary report
report_file = os.path.join(results_dir, f'smg_summary_{timestamp}.txt')
with open(report_file, 'w') as f:
    f.write("=" * 80 + "\n")
    f.write("PHASE 2: SMG CLASSIFIER WITH PHYLOGENETIC AGGREGATES - SUMMARY\n")
    f.write("=" * 80 + "\n\n")

    f.write(f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
    f.write(f"Model: Random Forest (WR weighting + phylogenetic aggregates)\n")
    f.write(f"Data: Shotgun Metagenomics (species-level)\n\n")

    f.write(f"Dataset:\n")
    f.write(f"  Total samples: {len(data_smg)}\n")
    f.write(f"  Total features: {len(feature_cols)}\n")
    f.write(f"  Phylogenetic aggregates added: {aggregates_added}\n\n")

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
    f.write("COMPARISON TO 16S BASELINE\n")
    f.write("=" * 80 + "\n\n")

    f.write(f"16S (Phase 1):  73.3% accuracy, 0.8302 AUC\n")
    f.write(f"SMG (this run): {test_acc*100:.1f}% accuracy, {test_auc:.4f} AUC\n")
    f.write(f"Difference:     {improvement_acc*100:+.1f} percentage points, {improvement_auc:+.4f} AUC\n\n")

    f.write("=" * 80 + "\n")
    f.write("TOP 20 FEATURES WITH PD/HC DIRECTIONALITY\n")
    f.write("=" * 80 + "\n\n")

    f.write(f"{'Rank':<6} {'Dir':<4} {'Feature':<60} {'Importance':<12} {'P-value':<10}\n")
    f.write("-" * 100 + "\n")
    for i, feat in enumerate(feature_info, 1):
        dir_str = "PD↑" if feat['direction'] == 'PD_elevated' else "HC↑" if feat['direction'] == 'HC_elevated' else "n.s."
        feat_name = feat['feature'][:58] if len(feat['feature']) > 58 else feat['feature']
        f.write(f"{i:<6} {dir_str:<4} {feat_name:<60} {feat['importance']:<12.6f} {feat['p_value']:<10.4f}\n")

    f.write(f"\nTop 20 breakdown: {phylo_count} phylogenetic aggregates, {species_count} species-level\n")

print(f"✓ Summary saved to: {report_file}")

print("\n" + "=" * 80)
print("PHASE 2: SMG CLASSIFIER COMPLETE!")
print("=" * 80)
print(f"\nFinal Result: {test_acc*100:.1f}% accuracy on SMG test set")
print(f"Comparison to 16S: {improvement_acc*100:+.1f} percentage points")
