#!/usr/bin/env python3
"""
Phase 1: Random Forest Classifier with Train/Test Split
Train on one set, predict disease status on unseen test set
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
print("PHASE 1: TRAIN/TEST SPLIT - BLIND PREDICTION OF DISEASE STATUS")
print("=" * 80)

# Create results directory
results_dir = '/Users/raleigh/Desktop/FIG/Romano_classifier/16S/phase1_train_test_results'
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
    """Add family, order, class, and phylum level aggregate features"""
    print(f"\n  Adding phylogenetic aggregates...")

    # Load taxonomy mapping
    taxonomy = pd.read_csv(taxonomy_file)

    # Get list of genus columns in data
    genus_cols = [col for col in data.columns if col.startswith('g__')]

    aggregates_added = 0

    # Family-level aggregates
    for family in taxonomy['Family'].dropna().unique():
        if family == 'Unknown' or family == '':
            continue
        genera_in_family = taxonomy[taxonomy['Family'] == family]['Clean_Name'].tolist()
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
    print(f"  Total features now: {len(data.columns) - 3}")

    return data

# Load data
print("\n" + "=" * 80)
print("LOADING DATA")
print("=" * 80)

base_path = '/Users/raleigh/Desktop/FIG/Romano_classifier/16S/'

# Using WR (Robustness Weighted) - best performer from Phase 1
data = load_and_merge_16s(
    base_path + 'WR_16s_P1_romano_2025.tsv',
    base_path + 'WR_16s_P2_romano_2025.tsv',
    'WR (Robustness Weighted)'
)

# Add phylogenetic aggregates
print("\n" + "=" * 80)
print("ADDING PHYLOGENETIC AGGREGATES")
print("=" * 80)

taxonomy_file = base_path + '16s_comprehensive_taxonomy_mapping.csv'
data = add_phylogenetic_aggregates(data, taxonomy_file)

# ============================================================================
# STEP 2: Split into Train and Test Sets
# ============================================================================

print("\n" + "=" * 80)
print("CREATING TRAIN/TEST SPLIT")
print("=" * 80)

# Extract features and labels
feature_cols = [col for col in data.columns if col not in ['Sample_ID', 'Study_2', 'PD_flag']]
X = data[feature_cols].values
y = data['PD_flag'].values
sample_ids = data['Sample_ID'].values
studies = data['Study_2'].values

# Stratified split: 80% train, 20% test
X_train, X_test, y_train, y_test, idx_train, idx_test = train_test_split(
    X, y, np.arange(len(y)),
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Get sample IDs and studies for train/test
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
# STEP 3: Train Random Forest on Training Set
# ============================================================================

print("\n" + "=" * 80)
print("TRAINING RANDOM FOREST ON TRAINING SET")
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

# Evaluate on training set (sanity check)
y_train_pred = rf.predict(X_train)
y_train_pred_proba = rf.predict_proba(X_train)[:, 1]
train_acc = accuracy_score(y_train, y_train_pred)
train_auc = roc_auc_score(y_train, y_train_pred_proba)

print(f"\nTraining Set Performance (sanity check):")
print(f"  Accuracy: {train_acc:.4f} ({train_acc*100:.1f}%)")
print(f"  AUC: {train_auc:.4f}")

# ============================================================================
# STEP 4: Predict on Test Set (Blind Prediction)
# ============================================================================

print("\n" + "=" * 80)
print("PREDICTING DISEASE STATUS ON TEST SET")
print("=" * 80)

print("\nMaking predictions on test set (simulating unknown disease status)...")
y_test_pred = rf.predict(X_test)
y_test_pred_proba = rf.predict_proba(X_test)[:, 1]

# Evaluate predictions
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

# ============================================================================
# STEP 5: Analyze Feature Importances with Directionality
# ============================================================================

print("\n" + "=" * 80)
print("ANALYZING FEATURE IMPORTANCES")
print("=" * 80)

# Get feature importances
importances = rf.feature_importances_
indices = np.argsort(importances)[::-1]

# Calculate directionality on TRAINING set only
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
print(f"{'Rank':<6} {'Dir':<4} {'Feature':<40} {'Importance':<12} {'P-value':<10}")
print("-" * 80)
for i, feat in enumerate(feature_info, 1):
    dir_str = "PD↑" if feat['direction'] == 'PD_elevated' else "HC↑" if feat['direction'] == 'HC_elevated' else "n.s."
    print(f"{i:<6} {dir_str:<4} {feat['feature']:<40} {feat['importance']:<12.6f} {feat['p_value']:<10.4f}")

# ============================================================================
# STEP 6: Create Detailed Test Set Results
# ============================================================================

print("\n" + "=" * 80)
print("CREATING DETAILED TEST SET PREDICTIONS")
print("=" * 80)

# Create detailed test results
test_results = pd.DataFrame({
    'Sample_ID': test_sample_ids,
    'Study': test_studies,
    'True_Status': ['PD' if y == 1 else 'HC' for y in y_test],
    'Predicted_Status': ['PD' if y == 1 else 'HC' for y in y_test_pred],
    'Predicted_Probability_PD': y_test_pred_proba,
    'Correct': y_test == y_test_pred
})

# Add confidence level
test_results['Confidence'] = test_results['Predicted_Probability_PD'].apply(
    lambda p: 'High' if (p > 0.7 or p < 0.3) else 'Medium' if (p > 0.6 or p < 0.4) else 'Low'
)

# Count correct predictions by confidence
print(f"\nPrediction Accuracy by Confidence Level:")
for conf in ['High', 'Medium', 'Low']:
    subset = test_results[test_results['Confidence'] == conf]
    if len(subset) > 0:
        acc = subset['Correct'].sum() / len(subset)
        print(f"  {conf:<10}: {acc:.4f} ({acc*100:.1f}%) - {len(subset)} samples")

# Show misclassified samples
misclassified = test_results[~test_results['Correct']]
print(f"\nMisclassified Samples: {len(misclassified)}/{len(test_results)}")
print(f"  False Positives (HC predicted as PD): {len(misclassified[misclassified['True_Status'] == 'HC'])}")
print(f"  False Negatives (PD predicted as HC): {len(misclassified[misclassified['True_Status'] == 'PD'])}")

# ============================================================================
# STEP 7: Save Results
# ============================================================================

timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

# Save test predictions
predictions_file = os.path.join(results_dir, f'test_predictions_{timestamp}.tsv')
test_results.to_csv(predictions_file, sep='\t', index=False)
print(f"\n✓ Test predictions saved to: {predictions_file}")

# Save summary results
results = {
    'timestamp': timestamp,
    'model': 'WR (Robustness Weighted) with Phylogenetic Aggregates',
    'n_features': len(feature_cols),
    'train_set': {
        'n_samples': int(len(y_train)),
        'n_pd': int(np.sum(y_train)),
        'n_hc': int(len(y_train) - np.sum(y_train)),
        'accuracy': float(train_acc),
        'auc': float(train_auc)
    },
    'test_set': {
        'n_samples': int(len(y_test)),
        'n_pd': int(np.sum(y_test)),
        'n_hc': int(len(y_test) - np.sum(y_test)),
        'accuracy': float(test_acc),
        'auc': float(test_auc),
        'confusion_matrix': {
            'true_negatives': int(tn),
            'false_positives': int(fp),
            'false_negatives': int(fn),
            'true_positives': int(tp)
        },
        'sensitivity': float(tp/(tp+fn)),
        'specificity': float(tn/(tn+fp)),
        'precision': float(tp/(tp+fp))
    },
    'top_20_features': feature_info
}

json_file = os.path.join(results_dir, f'train_test_results_{timestamp}.json')
with open(json_file, 'w') as f:
    json.dump(results, f, indent=2)

print(f"✓ Results saved to: {json_file}")

# Save summary report
report_file = os.path.join(results_dir, f'train_test_summary_{timestamp}.txt')
with open(report_file, 'w') as f:
    f.write("=" * 80 + "\n")
    f.write("PHASE 1: TRAIN/TEST SPLIT - BLIND DISEASE PREDICTION\n")
    f.write("=" * 80 + "\n\n")

    f.write(f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
    f.write(f"Model: WR (Robustness Weighted) with Phylogenetic Aggregates\n")
    f.write(f"Features: {len(feature_cols)} (genera + phylogenetic aggregates)\n\n")

    f.write("=" * 80 + "\n")
    f.write("TRAINING SET\n")
    f.write("=" * 80 + "\n\n")
    f.write(f"Samples: {len(y_train)}\n")
    f.write(f"  - PD: {np.sum(y_train)} ({np.sum(y_train)/len(y_train)*100:.1f}%)\n")
    f.write(f"  - HC: {len(y_train) - np.sum(y_train)} ({(len(y_train) - np.sum(y_train))/len(y_train)*100:.1f}%)\n\n")
    f.write(f"Performance:\n")
    f.write(f"  - Accuracy: {train_acc:.4f} ({train_acc*100:.1f}%)\n")
    f.write(f"  - AUC: {train_auc:.4f}\n\n")

    f.write("=" * 80 + "\n")
    f.write("TEST SET (BLIND PREDICTION)\n")
    f.write("=" * 80 + "\n\n")
    f.write(f"Samples: {len(y_test)}\n")
    f.write(f"  - True PD: {np.sum(y_test)} ({np.sum(y_test)/len(y_test)*100:.1f}%)\n")
    f.write(f"  - True HC: {len(y_test) - np.sum(y_test)} ({(len(y_test) - np.sum(y_test))/len(y_test)*100:.1f}%)\n\n")
    f.write(f"Performance:\n")
    f.write(f"  - Accuracy: {test_acc:.4f} ({test_acc*100:.1f}%)\n")
    f.write(f"  - AUC: {test_auc:.4f}\n\n")

    f.write("Confusion Matrix:\n")
    f.write(f"                 Predicted HC    Predicted PD\n")
    f.write(f"  True HC        {tn:>12}    {fp:>12}\n")
    f.write(f"  True PD        {fn:>12}    {tp:>12}\n\n")

    f.write("Detailed Metrics:\n")
    f.write(f"  - Sensitivity (True Positive Rate): {tp/(tp+fn):.4f}\n")
    f.write(f"  - Specificity (True Negative Rate): {tn/(tn+fp):.4f}\n")
    f.write(f"  - Precision (Positive Predictive Value): {tp/(tp+fp):.4f}\n\n")

    f.write("=" * 80 + "\n")
    f.write("TOP 20 FEATURES WITH PD/HC DIRECTIONALITY\n")
    f.write("=" * 80 + "\n\n")
    f.write(f"{'Rank':<6} {'Dir':<4} {'Feature':<40} {'Importance':<12} {'P-value':<10}\n")
    f.write("-" * 80 + "\n")

    for i, feat in enumerate(feature_info, 1):
        dir_str = "PD↑" if feat['direction'] == 'PD_elevated' else "HC↑" if feat['direction'] == 'HC_elevated' else "n.s."
        f.write(f"{i:<6} {dir_str:<4} {feat['feature']:<40} {feat['importance']:<12.6f} {feat['p_value']:<10.4f}\n")

print(f"✓ Summary report saved to: {report_file}")

print("\n" + "=" * 80)
print("TRAIN/TEST SPLIT ANALYSIS COMPLETE!")
print("=" * 80)
print(f"\nKey Result: {test_acc*100:.1f}% accuracy on blind test set")
print(f"This model could correctly predict disease status for {int(test_acc*len(y_test))}/{len(y_test)} unseen samples")
