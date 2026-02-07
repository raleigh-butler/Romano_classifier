#!/usr/bin/env python3
"""
Phase 4C: Comprehensive Combinations Test
Test all combinations of:
- Selection: RF × [Robustness, Impact_Score, Effect_Size]
- Weighting: [None, Robustness, Impact_Score, Effect_Size]

Total: 12 combinations
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, roc_auc_score, roc_curve
import json
import os
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

print("=" * 80)
print("PHASE 4C: COMPREHENSIVE COMBINATIONS TEST")
print("=" * 80)

results_dir = '/Users/raleigh/Desktop/FIG/Romano_classifier/phase4c_combinations_results'
os.makedirs(results_dir, exist_ok=True)

# ============================================================================
# STEP 1: Load Data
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

# Load biomarker metrics
biomarker_file = '/Users/raleigh/Desktop/FIG/Romano_part7/biomarker_metrics_16s.tsv'
biomarkers = pd.read_csv(biomarker_file, sep='\t')

# Create lookup dictionaries
robustness_scores = dict(zip(biomarkers['biomarker'], biomarkers['robustness']))
impact_scores = dict(zip(biomarkers['biomarker'], biomarkers['impact_score']))
effect_scores = dict(zip(biomarkers['biomarker'], biomarkers['avg_shap']))

print(f"✓ Loaded {len(data_16s)} samples")

# Train/test split
feature_cols = [col for col in data_16s.columns if col not in ['Sample_ID', 'Study_2', 'PD_flag']]
X = data_16s[feature_cols].values
y = data_16s['PD_flag'].values

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"✓ Train: {len(y_train)} samples | Test: {len(y_test)} samples")

# ============================================================================
# STEP 2: Calculate RF Importances (once)
# ============================================================================

print("\nCalculating RF importances...")
rf_temp = RandomForestClassifier(
    n_estimators=200, max_depth=None, min_samples_leaf=5,
    max_features='sqrt', class_weight='balanced',
    random_state=42, n_jobs=-1
)
rf_temp.fit(X_train, y_train)
rf_importances = rf_temp.feature_importances_
print("✓ RF importances calculated")

# ============================================================================
# STEP 3: Helper Functions
# ============================================================================

def get_score_for_feature(feat, score_dict):
    """Get score for feature, handling g__ prefix"""
    feat_name = feat.replace('g__', '') if feat.startswith('g__') else feat
    return score_dict.get(feat_name, 0.0)

def select_top_features(rf_importances, feature_cols, score_dict, n_features=20):
    """Select top N features using RF × score"""
    combined_scores = []
    for feat, rf_imp in zip(feature_cols, rf_importances):
        score = get_score_for_feature(feat, score_dict)
        combined = rf_imp * (1 + score)
        combined_scores.append((feat, combined))

    ranking = sorted(combined_scores, key=lambda x: x[1], reverse=True)
    top_features = [f for f, _ in ranking[:n_features]]
    return top_features

def apply_weights(X, feature_cols, selected_features, weight_dict):
    """Apply weights to selected features"""
    if weight_dict is None:
        return X  # No weighting

    X_weighted = X.copy()
    for i, feat in enumerate(feature_cols):
        if feat in selected_features:
            weight = get_score_for_feature(feat, weight_dict)
            # Normalize weight to avoid extreme values
            # Use (1 + weight) to ensure positive values
            X_weighted[:, i] = X_weighted[:, i] * (1 + weight)

    return X_weighted

def train_ensemble(X_tr, X_te, y_tr, y_te):
    """Train 3-model ensemble and return optimized accuracy"""
    # Random Forest
    rf = RandomForestClassifier(
        n_estimators=200, max_depth=None, min_samples_leaf=5,
        max_features='sqrt', class_weight='balanced',
        random_state=42, n_jobs=-1
    )
    rf.fit(X_tr, y_tr)
    pred_rf = rf.predict_proba(X_te)[:, 1]

    # Gradient Boosting
    gbc = GradientBoostingClassifier(
        n_estimators=200, max_depth=6, learning_rate=0.1,
        subsample=0.8, random_state=42
    )
    gbc.fit(X_tr, y_tr)
    pred_gbc = gbc.predict_proba(X_te)[:, 1]

    # Logistic Regression
    lr = LogisticRegression(max_iter=1000, class_weight='balanced', random_state=42)
    lr.fit(X_tr, y_tr)
    pred_lr = lr.predict_proba(X_te)[:, 1]

    # Ensemble (average)
    pred_ensemble = (pred_rf + pred_gbc + pred_lr) / 3

    # Optimize threshold
    fpr, tpr, thresholds = roc_curve(y_te, pred_ensemble)
    youden_j = tpr - fpr
    best_threshold = thresholds[np.argmax(youden_j)]

    pred_optimized = (pred_ensemble >= best_threshold).astype(int)
    acc_optimized = accuracy_score(y_te, pred_optimized)
    auc_score = roc_auc_score(y_te, pred_ensemble)

    return acc_optimized, auc_score, best_threshold

# ============================================================================
# STEP 4: Test All Combinations
# ============================================================================

print("\n" + "=" * 80)
print("TESTING ALL COMBINATIONS")
print("=" * 80)

selection_methods = {
    'RF_x_Robustness': robustness_scores,
    'RF_x_ImpactScore': impact_scores,
    'RF_x_EffectSize': effect_scores
}

weighting_methods = {
    'No_Weight': None,
    'Weight_Robustness': robustness_scores,
    'Weight_ImpactScore': impact_scores,
    'Weight_EffectSize': effect_scores
}

results = []
combo_num = 0
total_combos = len(selection_methods) * len(weighting_methods)

for selection_name, selection_dict in selection_methods.items():
    # Select top 20 features
    top_20 = select_top_features(rf_importances, feature_cols, selection_dict, n_features=20)
    top_20_indices = [feature_cols.index(f) for f in top_20]

    X_train_selected = X_train[:, top_20_indices]
    X_test_selected = X_test[:, top_20_indices]

    for weight_name, weight_dict in weighting_methods.items():
        combo_num += 1
        print(f"\n[{combo_num}/{total_combos}] Selection: {selection_name} | Weighting: {weight_name}")

        # Apply weights
        selected_feature_names = [feature_cols[i] for i in top_20_indices]

        if weight_dict is None:
            X_train_weighted = X_train_selected
            X_test_weighted = X_test_selected
        else:
            # Apply weights to selected features
            X_train_weighted = X_train_selected.copy()
            X_test_weighted = X_test_selected.copy()

            for i, feat in enumerate(selected_feature_names):
                weight = get_score_for_feature(feat, weight_dict)
                X_train_weighted[:, i] = X_train_weighted[:, i] * (1 + weight)
                X_test_weighted[:, i] = X_test_weighted[:, i] * (1 + weight)

        # Train ensemble
        acc, auc, threshold = train_ensemble(X_train_weighted, X_test_weighted, y_train, y_test)

        print(f"  Accuracy: {acc:.4f} ({acc*100:.1f}%) | AUC: {auc:.4f} | Threshold: {threshold:.3f}")

        results.append({
            'selection': selection_name,
            'weighting': weight_name,
            'accuracy': float(acc),
            'auc': float(auc),
            'threshold': float(threshold),
            'top_20_features': top_20
        })

# ============================================================================
# STEP 5: Analysis and Ranking
# ============================================================================

print("\n" + "=" * 80)
print("RESULTS SUMMARY")
print("=" * 80)

# Sort by accuracy
results_sorted = sorted(results, key=lambda x: x['accuracy'], reverse=True)

print("\nTop 10 Combinations by Accuracy:")
print("-" * 80)
print(f"{'Rank':<6} {'Selection':<20} {'Weighting':<20} {'Accuracy':<12} {'AUC':<10}")
print("-" * 80)

for i, result in enumerate(results_sorted[:10], 1):
    print(f"{i:<6} {result['selection']:<20} {result['weighting']:<20} "
          f"{result['accuracy']:.4f}      {result['auc']:.4f}")

# Best result
best = results_sorted[0]
baseline = 0.7326
improvement = (best['accuracy'] - baseline) * 100

print("\n" + "=" * 80)
print("BEST COMBINATION")
print("=" * 80)
print(f"Selection:   {best['selection']}")
print(f"Weighting:   {best['weighting']}")
print(f"Accuracy:    {best['accuracy']:.4f} ({best['accuracy']*100:.1f}%)")
print(f"AUC:         {best['auc']:.4f}")
print(f"Threshold:   {best['threshold']:.3f}")
print(f"\nImprovement: {improvement:+.1f}% vs baseline (73.3%)")

# Analysis by selection method
print("\n" + "=" * 80)
print("ANALYSIS BY SELECTION METHOD")
print("=" * 80)

for selection_name in selection_methods.keys():
    sel_results = [r for r in results if r['selection'] == selection_name]
    avg_acc = np.mean([r['accuracy'] for r in sel_results])
    best_acc = max([r['accuracy'] for r in sel_results])
    best_weight = [r['weighting'] for r in sel_results if r['accuracy'] == best_acc][0]

    print(f"\n{selection_name}:")
    print(f"  Average accuracy: {avg_acc:.4f}")
    print(f"  Best accuracy:    {best_acc:.4f} (with {best_weight})")

# Analysis by weighting method
print("\n" + "=" * 80)
print("ANALYSIS BY WEIGHTING METHOD")
print("=" * 80)

for weight_name in weighting_methods.keys():
    weight_results = [r for r in results if r['weighting'] == weight_name]
    avg_acc = np.mean([r['accuracy'] for r in weight_results])
    best_acc = max([r['accuracy'] for r in weight_results])
    best_sel = [r['selection'] for r in weight_results if r['accuracy'] == best_acc][0]

    print(f"\n{weight_name}:")
    print(f"  Average accuracy: {avg_acc:.4f}")
    print(f"  Best accuracy:    {best_acc:.4f} (with {best_sel})")

# ============================================================================
# STEP 6: Save Results
# ============================================================================

timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

output = {
    'timestamp': timestamp,
    'baseline_accuracy': baseline,
    'phase4a_accuracy': 0.7597,
    'all_results': results,
    'best_combination': best,
    'improvement_vs_baseline': float(improvement)
}

json_file = os.path.join(results_dir, f'combinations_results_{timestamp}.json')
with open(json_file, 'w') as f:
    json.dump(output, f, indent=2)

print(f"\n✓ Results saved to: {json_file}")

# Create detailed report
report_file = os.path.join(results_dir, f'combinations_report_{timestamp}.txt')
with open(report_file, 'w') as f:
    f.write("=" * 80 + "\n")
    f.write("PHASE 4C: COMPREHENSIVE COMBINATIONS TEST - REPORT\n")
    f.write("=" * 80 + "\n\n")

    f.write(f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
    f.write(f"Total combinations tested: {len(results)}\n\n")

    f.write("=" * 80 + "\n")
    f.write("TOP 10 COMBINATIONS\n")
    f.write("=" * 80 + "\n\n")

    for i, result in enumerate(results_sorted[:10], 1):
        f.write(f"{i}. {result['selection']} + {result['weighting']}\n")
        f.write(f"   Accuracy: {result['accuracy']:.4f} ({result['accuracy']*100:.1f}%)\n")
        f.write(f"   AUC: {result['auc']:.4f}\n\n")

    f.write("=" * 80 + "\n")
    f.write("BEST COMBINATION\n")
    f.write("=" * 80 + "\n\n")
    f.write(f"Selection: {best['selection']}\n")
    f.write(f"Weighting: {best['weighting']}\n")
    f.write(f"Accuracy:  {best['accuracy']:.4f} ({best['accuracy']*100:.1f}%)\n")
    f.write(f"AUC:       {best['auc']:.4f}\n")
    f.write(f"Threshold: {best['threshold']:.3f}\n\n")
    f.write(f"Baseline (Phase 1):  73.3%\n")
    f.write(f"Phase 4A:            76.0%\n")
    f.write(f"Phase 4C (best):     {best['accuracy']*100:.1f}%\n")
    f.write(f"Improvement:         {improvement:+.1f}%\n")

print(f"✓ Report saved to: {report_file}")

print("\n" + "=" * 80)
print("PHASE 4C COMPLETE!")
print("=" * 80)
print(f"\n🏆 Best: {best['accuracy']*100:.1f}% accuracy")
print(f"📈 {improvement:+.1f}% vs baseline")
