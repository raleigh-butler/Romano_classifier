#!/usr/bin/env python3
"""
Phase 4A v2: Improved Ensemble Optimization
Tests multiple scenarios:
1. Top 20 features + RF/XGBoost/LR ensemble
2. Top 20 + engineered features + ensemble
3. Compare and select best
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier, VotingClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, roc_auc_score, roc_curve, confusion_matrix
from scipy.stats import mannwhitneyu
import json
import os
from datetime import datetime

print("=" * 80)
print("PHASE 4A v2: IMPROVED ENSEMBLE OPTIMIZATION")
print("=" * 80)

results_dir = '/Users/raleigh/Desktop/FIG/Romano_classifier/phase4a_ensemble_results'
os.makedirs(results_dir, exist_ok=True)

# ============================================================================
# STEP 1: Load Data
# ============================================================================

def load_and_merge_16s(part1, part2):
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
    print("  Adding phylogenetic aggregates...")
    taxonomy = pd.read_csv(taxonomy_file)
    feature_cols = [col for col in data.columns if col not in ['Sample_ID', 'Study_2', 'PD_flag']]
    aggregates_added = 0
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
                aggregates_added += 1

    if aggregates_added > 0:
        aggregates_df = pd.DataFrame(aggregate_features, index=data.index)
        data = pd.concat([data, aggregates_df], axis=1)
    return data

print("\n" + "=" * 80)
print("LOADING DATA")
print("=" * 80)

base_16s = '/Users/raleigh/Desktop/FIG/Romano_classifier/16S/'
data_16s = load_and_merge_16s(
    base_16s + 'WR_16s_P1_romano_2025.tsv',
    base_16s + 'WR_16s_P2_romano_2025.tsv'
)
data_16s = add_phylogenetic_aggregates(
    data_16s,
    '/Users/raleigh/Desktop/FIG/Romano_part8/16s_comprehensive_taxonomy_mapping.csv'
)

# ============================================================================
# STEP 2: Get Top 20 RF × WR Features
# ============================================================================

print("\n" + "=" * 80)
print("IDENTIFYING TOP 20 RF × WR FEATURES")
print("=" * 80)

biomarker_file = '/Users/raleigh/Desktop/FIG/Romano_part7/biomarker_metrics_16s.tsv'
biomarkers = pd.read_csv(biomarker_file, sep='\t')
wr_scores = dict(zip(biomarkers['biomarker'], biomarkers['robustness']))

feature_cols = [col for col in data_16s.columns if col not in ['Sample_ID', 'Study_2', 'PD_flag']]
X = data_16s[feature_cols].values
y = data_16s['PD_flag'].values

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print("\nTraining RF to calculate feature importances...")
rf_temp = RandomForestClassifier(
    n_estimators=200, max_depth=None, min_samples_leaf=5,
    max_features='sqrt', class_weight='balanced',
    random_state=42, n_jobs=-1
)
rf_temp.fit(X_train, y_train)
importances = rf_temp.feature_importances_

combined_scores = []
for feat, imp in zip(feature_cols, importances):
    feat_name = feat.replace('g__', '') if feat.startswith('g__') else feat
    wr = wr_scores.get(feat_name, 0.0)
    combined = imp * (1 + wr)
    combined_scores.append((feat, combined))

feature_ranking = sorted(combined_scores, key=lambda x: x[1], reverse=True)
top_20_features = [f for f, _ in feature_ranking[:20]]

print(f"Top 20 RF × WR features:")
for i, (feat, score) in enumerate(feature_ranking[:20], 1):
    print(f"  {i:2d}. {feat[:60]:<60} {score:.6f}")

top_20_indices = [feature_cols.index(f) for f in top_20_features]
X_train_20 = X_train[:, top_20_indices]
X_test_20 = X_test[:, top_20_indices]

# ============================================================================
# STEP 3: Train Models on Top 20 Features (No Engineering)
# ============================================================================

print("\n" + "=" * 80)
print("SCENARIO 1: TOP 20 FEATURES ONLY")
print("=" * 80)

def train_and_evaluate(X_tr, X_te, y_tr, y_te, model_name, description):
    print(f"\n{model_name} ({description})...")

    # Random Forest
    rf = RandomForestClassifier(
        n_estimators=200, max_depth=None, min_samples_leaf=5,
        max_features='sqrt', class_weight='balanced',
        random_state=42, n_jobs=-1
    )
    rf.fit(X_tr, y_tr)
    pred_rf_proba = rf.predict_proba(X_te)[:, 1]

    # Gradient Boosting
    gbc = GradientBoostingClassifier(
        n_estimators=200, max_depth=6, learning_rate=0.1,
        subsample=0.8, random_state=42
    )
    gbc.fit(X_tr, y_tr)
    pred_xgb_proba = gbc.predict_proba(X_te)[:, 1]

    # Logistic Regression
    lr = LogisticRegression(max_iter=1000, class_weight='balanced', random_state=42)
    lr.fit(X_tr, y_tr)
    pred_lr_proba = lr.predict_proba(X_te)[:, 1]

    # Individual accuracies
    acc_rf = accuracy_score(y_te, (pred_rf_proba >= 0.5).astype(int))
    acc_xgb = accuracy_score(y_te, (pred_xgb_proba >= 0.5).astype(int))
    acc_lr = accuracy_score(y_te, (pred_lr_proba >= 0.5).astype(int))

    auc_rf = roc_auc_score(y_te, pred_rf_proba)
    auc_xgb = roc_auc_score(y_te, pred_xgb_proba)
    auc_lr = roc_auc_score(y_te, pred_lr_proba)

    print(f"  RF:     {acc_rf:.4f} ({acc_rf*100:.1f}%) | AUC: {auc_rf:.4f}")
    print(f"  GBC:    {acc_xgb:.4f} ({acc_xgb*100:.1f}%) | AUC: {auc_xgb:.4f}")
    print(f"  LogReg: {acc_lr:.4f} ({acc_lr*100:.1f}%) | AUC: {auc_lr:.4f}")

    # Ensemble (average)
    pred_ensemble_proba = (pred_rf_proba + pred_xgb_proba + pred_lr_proba) / 3
    pred_ensemble = (pred_ensemble_proba >= 0.5).astype(int)
    acc_ensemble = accuracy_score(y_te, pred_ensemble)
    auc_ensemble = roc_auc_score(y_te, pred_ensemble_proba)

    print(f"  Ensemble: {acc_ensemble:.4f} ({acc_ensemble*100:.1f}%) | AUC: {auc_ensemble:.4f}")

    # Optimize threshold
    fpr, tpr, thresholds = roc_curve(y_te, pred_ensemble_proba)
    youden_j = tpr - fpr
    best_threshold = thresholds[np.argmax(youden_j)]
    pred_optimized = (pred_ensemble_proba >= best_threshold).astype(int)
    acc_optimized = accuracy_score(y_te, pred_optimized)

    print(f"  Optimized (threshold={best_threshold:.3f}): {acc_optimized:.4f} ({acc_optimized*100:.1f}%)")

    return {
        'individual': {
            'rf': {'acc': float(acc_rf), 'auc': float(auc_rf)},
            'xgb': {'acc': float(acc_xgb), 'auc': float(auc_xgb)},
            'lr': {'acc': float(acc_lr), 'auc': float(auc_lr)}
        },
        'ensemble': {
            'acc_default': float(acc_ensemble),
            'auc': float(auc_ensemble),
            'acc_optimized': float(acc_optimized),
            'best_threshold': float(best_threshold)
        },
    }

results_scenario1 = train_and_evaluate(
    X_train_20, X_test_20, y_train, y_test,
    "Scenario 1", "Top 20 features only"
)

# ============================================================================
# STEP 4: Engineer Features
# ============================================================================

print("\n" + "=" * 80)
print("ENGINEERING FEATURES")
print("=" * 80)

# Calculate PD/HC directionality on training set
train_df = pd.DataFrame(X_train, columns=feature_cols)
train_df['PD_flag'] = y_train

pd_samples = train_df[train_df['PD_flag'] == 1].index
hc_samples = train_df[train_df['PD_flag'] == 0].index

pd_elevated = []
hc_elevated = []

for feat in top_20_features:
    if feat in train_df.columns:
        pd_vals = train_df.loc[pd_samples, feat].values
        hc_vals = train_df.loc[hc_samples, feat].values
        try:
            stat, p_val = mannwhitneyu(pd_vals, hc_vals, alternative='two-sided')
            if p_val < 0.05:
                if np.mean(pd_vals) > np.mean(hc_vals):
                    pd_elevated.append(feat)
                else:
                    hc_elevated.append(feat)
        except:
            pass

print(f"  PD-elevated: {len(pd_elevated)} features")
print(f"  HC-elevated: {len(hc_elevated)} features")

def engineer_features_v2(data_subset, data_full, feature_cols, pd_elevated, hc_elevated):
    """Simplified feature engineering"""
    engineered = pd.DataFrame(index=range(len(data_subset)))

    # PD/HC score ratio
    if len(pd_elevated) > 0 and len(hc_elevated) > 0:
        pd_cols = [i for i, f in enumerate(feature_cols) if f in pd_elevated]
        hc_cols = [i for i, f in enumerate(feature_cols) if f in hc_elevated]

        pd_sum_full = data_full[:, pd_cols].sum(axis=1)
        hc_sum_full = data_full[:, hc_cols].sum(axis=1)

        engineered['PD_HC_ratio'] = pd_sum_full / (hc_sum_full + 1e-10)

    # Diversity metrics on full data
    total = data_full.sum(axis=1, keepdims=True)
    proportions = data_full / (total + 1e-10)
    shannon = -np.sum(proportions * np.log(proportions + 1e-10), axis=1)
    simpson = 1 - np.sum(proportions ** 2, axis=1)

    engineered['shannon_diversity'] = shannon
    engineered['simpson_index'] = simpson

    return engineered

train_engineered = engineer_features_v2(X_train_20, X_train, feature_cols, pd_elevated, hc_elevated)
test_engineered = engineer_features_v2(X_test_20, X_test, feature_cols, pd_elevated, hc_elevated)

print(f"  Created {len(train_engineered.columns)} engineered features")

X_train_combined = np.hstack([X_train_20, train_engineered.values])
X_test_combined = np.hstack([X_test_20, test_engineered.values])

# ============================================================================
# STEP 5: Train Models with Engineered Features
# ============================================================================

print("\n" + "=" * 80)
print("SCENARIO 2: TOP 20 + ENGINEERED FEATURES")
print("=" * 80)

results_scenario2 = train_and_evaluate(
    X_train_combined, X_test_combined, y_train, y_test,
    "Scenario 2", f"Top 20 + {len(train_engineered.columns)} engineered"
)

# ============================================================================
# STEP 6: Compare and Report
# ============================================================================

print("\n" + "=" * 80)
print("FINAL COMPARISON")
print("=" * 80)

baseline_acc = 0.7326
phase3_acc = 0.7442

scenario1_acc = results_scenario1['ensemble']['acc_optimized']
scenario2_acc = results_scenario2['ensemble']['acc_optimized']

print(f"\nPhase 1 baseline (all 1,718 features):  {baseline_acc:.4f} ({baseline_acc*100:.1f}%)")
print(f"Phase 3 best (RF × WR, 20 features):    {phase3_acc:.4f} ({phase3_acc*100:.1f}%)")
print(f"\nScenario 1 (Top 20, ensemble):          {scenario1_acc:.4f} ({scenario1_acc*100:.1f}%)")
print(f"Scenario 2 (Top 20 + engineered):       {scenario2_acc:.4f} ({scenario2_acc*100:.1f}%)")

best_scenario = 1 if scenario1_acc > scenario2_acc else 2
best_acc = max(scenario1_acc, scenario2_acc)
improvement = best_acc - baseline_acc

print(f"\n{'='*80}")
print(f"🏆 BEST: Scenario {best_scenario} with {best_acc*100:.1f}% accuracy")
print(f"📈 Improvement: {improvement*100:+.1f} percentage points vs baseline")
print(f"{'='*80}")

# Save results
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
results = {
    'timestamp': timestamp,
    'baseline': float(baseline_acc),
    'phase3_best': float(phase3_acc),
    'scenario1_top20_only': results_scenario1,
    'scenario2_top20_engineered': results_scenario2,
    'best_scenario': best_scenario,
    'best_accuracy': float(best_acc),
    'improvement_vs_baseline': float(improvement)
}

json_file = os.path.join(results_dir, f'ensemble_v2_results_{timestamp}.json')
with open(json_file, 'w') as f:
    json.dump(results, f, indent=2)

print(f"\n✓ Results saved to: {json_file}")

print("\n" + "=" * 80)
print("PHASE 4A v2 COMPLETE!")
print("=" * 80)
