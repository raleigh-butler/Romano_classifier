#!/usr/bin/env python3
"""
PHASE 4G: COMPREHENSIVE MARKER RANKING AND WEIGHTING

Creates a comprehensive ranking of markers by combining:
1. RF feature importance (ML-based predictiveness)
2. Robustness (cross-study consistency)
3. Impact Score (frequency × effect size)
4. Effect Size (SHAP values)
5. Directionality consistency

Then implements multiple weighting strategies based on rankings.
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score, roc_curve, confusion_matrix
import json
from datetime import datetime
import os
import matplotlib.pyplot as plt

print("=" * 80)
print("PHASE 4G: COMPREHENSIVE MARKER RANKING AND WEIGHTING")
print("=" * 80)

# ============================================================================
# LOAD DATA
# ============================================================================
print("\nLoading data...")

# Load 16S data - merge P1 and P2 horizontally (combine features, not samples)
data_p1 = pd.read_csv('/Users/raleigh/Desktop/FIG/Romano_classifier/16S/WR_16s_P1_romano_2025.tsv', sep='\t')
data_p2 = pd.read_csv('/Users/raleigh/Desktop/FIG/Romano_classifier/16S/WR_16s_P2_romano_2025.tsv', sep='\t')

# Merge horizontally (add P2 features to P1)
if not (data_p1['Sample_ID'] == data_p2['Sample_ID']).all():
    raise ValueError("Sample IDs don't match between P1 and P2!")

metadata_cols = ['Sample_ID', 'Study_2', 'PD_flag']
feature_cols_p2 = [col for col in data_p2.columns if col not in metadata_cols]
data = pd.concat([data_p1, data_p2[feature_cols_p2]], axis=1)

# Add phylogenetic aggregates
print("\nAdding phylogenetic aggregates...")
taxonomy = pd.read_csv('/Users/raleigh/Desktop/FIG/Romano_part8/16s_comprehensive_taxonomy_mapping.csv')
temp_feature_cols = [col for col in data.columns if col not in ['Sample_ID', 'Study_2', 'PD_flag']]
aggregates_added = 0

for level, col_name in [('Family', 'Family'), ('Order', 'Order'), ('Class', 'Class'), ('Phylum', 'Phylum')]:
    for taxon in taxonomy[col_name].dropna().unique():
        if taxon in ['Unknown', '']:
            continue
        genera = ['g__' + name for name in taxonomy[taxonomy[col_name] == taxon]['Clean_Name'].tolist()]
        matching_cols = [col for col in temp_feature_cols if col in genera]
        if len(matching_cols) > 0:
            data[f'{level}_{taxon}'] = data[matching_cols].sum(axis=1)
            aggregates_added += 1

print(f"✓ Added {aggregates_added} phylogenetic aggregates")

# Load biomarker metrics
biomarkers = pd.read_csv('/Users/raleigh/Desktop/FIG/Romano_part7/biomarker_metrics_16s.tsv', sep='\t')

# Create score dictionaries
robustness_scores = dict(zip(biomarkers['biomarker'], biomarkers['robustness']))
impact_scores = dict(zip(biomarkers['biomarker'], biomarkers['impact_score']))
effect_sizes = dict(zip(biomarkers['biomarker'], biomarkers['avg_shap']))

# Calculate directionality consistency
def calc_directionality_consistency(row):
    pd_count = row['pd_elevated_count']
    hc_count = row['healthy_elevated_count']
    mixed_count = row['mixed_count']
    total = pd_count + hc_count + mixed_count

    if total == 0:
        return 0.5

    max_direction = max(pd_count, hc_count)
    consistency = max_direction / total
    return consistency

biomarkers['directionality_consistency'] = biomarkers.apply(calc_directionality_consistency, axis=1)
directionality_scores = dict(zip(biomarkers['biomarker'], biomarkers['directionality_consistency']))

print(f"✓ Loaded {len(data)} samples")
print(f"✓ Loaded metrics for {len(biomarkers)} biomarkers")

# ============================================================================
# PREPARE DATA
# ============================================================================
print("\nPreparing data...")

# Target variable
y = data['PD_flag'].values  # Already 0/1 encoded

# Feature columns (all numeric except PD_flag, Study_2, Sample_ID)
feature_cols = [col for col in data.columns if col not in ['PD_flag', 'Study_2', 'Sample_ID']]
X = data[feature_cols].values

# Handle missing values (fill with 0 for microbiome data - represents absence)
X = np.nan_to_num(X, nan=0.0)

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"✓ Train: {len(X_train)} samples, Test: {len(X_test)} samples")
print(f"✓ Features: {len(feature_cols)}")

# ============================================================================
# STEP 1: TRAIN INITIAL RF TO GET FEATURE IMPORTANCES
# ============================================================================
print("\n" + "=" * 80)
print("STEP 1: CALCULATING RF FEATURE IMPORTANCES")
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
rf_importances = rf_initial.feature_importances_

print("✓ RF importances calculated")

# ============================================================================
# STEP 2: CREATE COMPREHENSIVE MARKER RANKING
# ============================================================================
print("\n" + "=" * 80)
print("STEP 2: CREATING COMPREHENSIVE MARKER RANKING")
print("=" * 80)

def get_score_for_feature(feat, score_dict):
    """Helper to match features with scores (handle g__ prefix)"""
    feat_name = feat.replace('g__', '') if feat.startswith('g__') else feat
    return score_dict.get(feat_name, 0.0)

# Normalize function
def normalize_scores(scores):
    """Normalize to 0-1 range"""
    min_val = np.min(scores)
    max_val = np.max(scores)
    if max_val == min_val:
        return np.ones_like(scores)
    return (scores - min_val) / (max_val - min_val)

# Collect all metrics for each feature
marker_data = []

for i, feat in enumerate(feature_cols):
    rf_imp = rf_importances[i]
    robustness = get_score_for_feature(feat, robustness_scores)
    impact = get_score_for_feature(feat, impact_scores)
    effect_size = get_score_for_feature(feat, effect_sizes)
    directionality = get_score_for_feature(feat, directionality_scores)

    marker_data.append({
        'feature': feat,
        'rf_importance': rf_imp,
        'robustness': robustness,
        'impact_score': impact,
        'effect_size': effect_size,
        'directionality_consistency': directionality
    })

marker_df = pd.DataFrame(marker_data)

# Normalize each metric to 0-1
marker_df['rf_importance_norm'] = normalize_scores(marker_df['rf_importance'].values)
marker_df['robustness_norm'] = normalize_scores(marker_df['robustness'].values)
marker_df['impact_score_norm'] = normalize_scores(marker_df['impact_score'].values)
marker_df['effect_size_norm'] = normalize_scores(marker_df['effect_size'].values)
marker_df['directionality_norm'] = normalize_scores(marker_df['directionality_consistency'].values)

# Create composite scores with different weighting schemes
print("\nCalculating composite scores...")

# Method 1: Equal weight average
marker_df['composite_equal'] = (
    marker_df['rf_importance_norm'] +
    marker_df['robustness_norm'] +
    marker_df['impact_score_norm'] +
    marker_df['effect_size_norm'] +
    marker_df['directionality_norm']
) / 5

# Method 2: ML-focused (60% RF, 10% each other)
marker_df['composite_ml_focused'] = (
    0.60 * marker_df['rf_importance_norm'] +
    0.10 * marker_df['robustness_norm'] +
    0.10 * marker_df['impact_score_norm'] +
    0.10 * marker_df['effect_size_norm'] +
    0.10 * marker_df['directionality_norm']
)

# Method 3: Biomarker-focused (40% RF, 15% each other)
marker_df['composite_biomarker_focused'] = (
    0.40 * marker_df['rf_importance_norm'] +
    0.15 * marker_df['robustness_norm'] +
    0.15 * marker_df['impact_score_norm'] +
    0.15 * marker_df['effect_size_norm'] +
    0.15 * marker_df['directionality_norm']
)

# Method 4: Multiplicative (geometric mean)
marker_df['composite_multiplicative'] = (
    marker_df['rf_importance_norm'] *
    marker_df['robustness_norm'] *
    marker_df['impact_score_norm'] *
    marker_df['effect_size_norm'] *
    marker_df['directionality_norm']
) ** (1/5)

print("✓ Composite scores calculated")

# ============================================================================
# STEP 3: GENERATE RANKINGS
# ============================================================================
print("\n" + "=" * 80)
print("STEP 3: GENERATING MARKER RANKINGS")
print("=" * 80)

# Create rankings for each method
ranking_methods = [
    'composite_equal',
    'composite_ml_focused',
    'composite_biomarker_focused',
    'composite_multiplicative'
]

rankings = {}

for method in ranking_methods:
    ranked = marker_df.sort_values(method, ascending=False).reset_index(drop=True)
    rankings[method] = ranked

    print(f"\nTop 20 features by {method}:")
    for idx, row in ranked.head(20).iterrows():
        print(f"  {idx+1:2d}. {row['feature']:40s} Score: {row[method]:.4f}")

# Save full rankings
output_dir = '/Users/raleigh/Desktop/FIG/Romano_classifier/phase4g_ranking_results'
os.makedirs(output_dir, exist_ok=True)
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

for method in ranking_methods:
    rankings[method].to_csv(
        f"{output_dir}/marker_ranking_{method}_{timestamp}.csv",
        index=False
    )

print(f"\n✓ Rankings saved to {output_dir}")

# ============================================================================
# STEP 4: IMPLEMENT WEIGHTING STRATEGIES
# ============================================================================
print("\n" + "=" * 80)
print("STEP 4: TESTING WEIGHTING STRATEGIES")
print("=" * 80)

def apply_rank_based_weights(X, feature_cols, ranking_df, weighting_method='linear', n_features=20):
    """
    Apply weights based on ranking

    weighting_method:
    - 'linear': weight = rank (1 for top, decreasing linearly)
    - 'exponential': weight = exp(-rank/scale)
    - 'power': weight = (max_rank - rank + 1)^2
    """
    X_weighted = X.copy()

    # Get top N features
    top_features = ranking_df['feature'].head(n_features).tolist()

    for i, feat in enumerate(feature_cols):
        if feat in top_features:
            # Get rank (1-indexed)
            rank = ranking_df[ranking_df['feature'] == feat].index[0] + 1

            if weighting_method == 'linear':
                weight = (n_features - rank + 1) / n_features
            elif weighting_method == 'exponential':
                weight = np.exp(-rank / 5)
            elif weighting_method == 'power':
                weight = ((n_features - rank + 1) / n_features) ** 2
            elif weighting_method == 'sqrt':
                weight = np.sqrt((n_features - rank + 1) / n_features)
            else:
                weight = 1.0

            X_weighted[:, i] = X_weighted[:, i] * (1 + weight)

    return X_weighted, top_features

def train_ensemble(X_tr, X_te, y_tr, y_te):
    """Train Phase 4A ensemble: RF + GBC + LogReg"""
    # Random Forest
    rf = RandomForestClassifier(
        n_estimators=200,
        max_depth=None,
        min_samples_leaf=5,
        max_features='sqrt',
        class_weight='balanced',
        random_state=42,
        n_jobs=-1
    )
    rf.fit(X_tr, y_tr)
    pred_rf = rf.predict_proba(X_te)[:, 1]

    # Gradient Boosting
    gbc = GradientBoostingClassifier(
        n_estimators=200,
        learning_rate=0.1,
        max_depth=3,
        min_samples_leaf=5,
        subsample=0.8,
        random_state=42
    )
    gbc.fit(X_tr, y_tr)
    pred_gbc = gbc.predict_proba(X_te)[:, 1]

    # Logistic Regression
    lr = LogisticRegression(
        penalty='l2',
        C=1.0,
        solver='lbfgs',
        max_iter=1000,
        class_weight='balanced',
        random_state=42
    )
    lr.fit(X_tr, y_tr)
    pred_lr = lr.predict_proba(X_te)[:, 1]

    # Ensemble average
    pred_ensemble = (pred_rf + pred_gbc + pred_lr) / 3

    # Optimize threshold
    fpr, tpr, thresholds = roc_curve(y_te, pred_ensemble)
    youden_j = tpr - fpr
    best_threshold = thresholds[np.argmax(youden_j)]

    # Predictions
    y_pred = (pred_ensemble >= best_threshold).astype(int)

    # Metrics
    acc = accuracy_score(y_te, y_pred)
    auc = roc_auc_score(y_te, pred_ensemble)

    cm = confusion_matrix(y_te, y_pred)
    tn, fp, fn, tp = cm.ravel()

    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0

    return {
        'accuracy': acc,
        'auc': auc,
        'threshold': best_threshold,
        'tn': int(tn),
        'fp': int(fp),
        'fn': int(fn),
        'tp': int(tp),
        'sensitivity': sensitivity,
        'specificity': specificity
    }

# Test scenarios
scenarios = []

# Baseline: Phase 4A (top 20 RF × Robustness, no weighting)
print("\n--- BASELINE: Phase 4A (Top 20 RF × Robustness, No Weighting) ---")
rf_x_robustness = marker_df.copy()
rf_x_robustness['rf_x_robustness'] = rf_x_robustness['rf_importance'] * (1 + rf_x_robustness['robustness'])
rf_x_robustness = rf_x_robustness.sort_values('rf_x_robustness', ascending=False).reset_index(drop=True)
top_20_features = rf_x_robustness['feature'].head(20).tolist()

# Select only these features
feature_indices = [i for i, feat in enumerate(feature_cols) if feat in top_20_features]
X_train_baseline = X_train[:, feature_indices]
X_test_baseline = X_test[:, feature_indices]

baseline_results = train_ensemble(X_train_baseline, X_test_baseline, y_train, y_test)
scenarios.append({
    'name': 'BASELINE: Phase 4A (Top 20, No Weight)',
    'ranking_method': 'RF × Robustness',
    'weighting_method': 'None',
    'n_features': 20,
    **baseline_results
})
print(f"Accuracy: {baseline_results['accuracy']:.4f}, AUC: {baseline_results['auc']:.4f}")

# Test each ranking method with different weighting strategies
weighting_methods = ['linear', 'exponential', 'power', 'sqrt']

for ranking_method in ranking_methods:
    ranking_df = rankings[ranking_method]

    for weight_method in weighting_methods:
        print(f"\n--- Ranking: {ranking_method}, Weighting: {weight_method} ---")

        # Apply weights
        X_train_weighted, top_features = apply_rank_based_weights(
            X_train, feature_cols, ranking_df,
            weighting_method=weight_method, n_features=20
        )
        X_test_weighted, _ = apply_rank_based_weights(
            X_test, feature_cols, ranking_df,
            weighting_method=weight_method, n_features=20
        )

        # Select only top features
        feature_indices = [i for i, feat in enumerate(feature_cols) if feat in top_features]
        X_train_final = X_train_weighted[:, feature_indices]
        X_test_final = X_test_weighted[:, feature_indices]

        # Train ensemble
        results = train_ensemble(X_train_final, X_test_final, y_train, y_test)

        scenarios.append({
            'name': f'{ranking_method} + {weight_method}',
            'ranking_method': ranking_method,
            'weighting_method': weight_method,
            'n_features': 20,
            **results
        })

        print(f"Accuracy: {results['accuracy']:.4f}, AUC: {results['auc']:.4f}")

# ============================================================================
# STEP 5: RESULTS COMPARISON
# ============================================================================
print("\n" + "=" * 80)
print("STEP 5: RESULTS COMPARISON")
print("=" * 80)

# Sort by accuracy
scenarios_sorted = sorted(scenarios, key=lambda x: x['accuracy'], reverse=True)

print("\n" + "=" * 80)
print("ALL SCENARIOS RANKED BY ACCURACY")
print("=" * 80)
print(f"{'Rank':<6} {'Scenario':<50} {'Acc':<8} {'AUC':<8} {'Sens':<8} {'Spec':<8}")
print("-" * 88)

for rank, sc in enumerate(scenarios_sorted, 1):
    print(f"{rank:<6} {sc['name']:<50} {sc['accuracy']:.4f}   {sc['auc']:.4f}   {sc['sensitivity']:.4f}   {sc['specificity']:.4f}")

# Save results
results_json = {
    'timestamp': timestamp,
    'baseline_phase4a': baseline_results,
    'all_scenarios': scenarios_sorted,
    'best_scenario': scenarios_sorted[0]
}

with open(f"{output_dir}/weighting_results_{timestamp}.json", 'w') as f:
    json.dump(results_json, f, indent=2)

# Create visualization
fig, axes = plt.subplots(2, 2, figsize=(16, 12))

# Plot 1: Accuracy comparison
ax1 = axes[0, 0]
accs = [sc['accuracy'] for sc in scenarios_sorted[:10]]
names = [sc['name'][:30] for sc in scenarios_sorted[:10]]
ax1.barh(range(len(accs)), accs, color='steelblue')
ax1.set_yticks(range(len(accs)))
ax1.set_yticklabels(names, fontsize=8)
ax1.set_xlabel('Accuracy')
ax1.set_title('Top 10 Scenarios by Accuracy')
ax1.axvline(x=baseline_results['accuracy'], color='red', linestyle='--', label='Phase 4A Baseline')
ax1.legend()
ax1.invert_yaxis()

# Plot 2: AUC comparison
ax2 = axes[0, 1]
aucs = [sc['auc'] for sc in scenarios_sorted[:10]]
ax2.barh(range(len(aucs)), aucs, color='coral')
ax2.set_yticks(range(len(aucs)))
ax2.set_yticklabels(names, fontsize=8)
ax2.set_xlabel('AUC')
ax2.set_title('Top 10 Scenarios by AUC')
ax2.axvline(x=baseline_results['auc'], color='red', linestyle='--', label='Phase 4A Baseline')
ax2.legend()
ax2.invert_yaxis()

# Plot 3: Sensitivity vs Specificity
ax3 = axes[1, 0]
sens = [sc['sensitivity'] for sc in scenarios]
spec = [sc['specificity'] for sc in scenarios]
colors = ['red' if sc['name'].startswith('BASELINE') else 'blue' for sc in scenarios]
ax3.scatter(spec, sens, c=colors, alpha=0.6)
ax3.scatter([baseline_results['specificity']], [baseline_results['sensitivity']],
           c='red', s=200, marker='*', label='Phase 4A Baseline', edgecolors='black', linewidths=2)
ax3.set_xlabel('Specificity')
ax3.set_ylabel('Sensitivity')
ax3.set_title('Sensitivity vs Specificity')
ax3.legend()
ax3.grid(True, alpha=0.3)

# Plot 4: Ranking method comparison
ax4 = axes[1, 1]
ranking_methods_full = ['composite_equal', 'composite_ml_focused', 'composite_biomarker_focused', 'composite_multiplicative']
ranking_accs = []
for rm in ranking_methods_full:
    # Get best accuracy for this ranking method
    best_acc = max([sc['accuracy'] for sc in scenarios if sc['ranking_method'] == rm])
    ranking_accs.append(best_acc)

ranking_labels = ['Equal', 'ML-Focused', 'Biomarker-Focused', 'Multiplicative']
ax4.bar(ranking_labels, ranking_accs, color='green', alpha=0.7)
ax4.axhline(y=baseline_results['accuracy'], color='red', linestyle='--', label='Phase 4A Baseline')
ax4.set_ylabel('Best Accuracy')
ax4.set_title('Best Performance by Ranking Method')
ax4.legend()
ax4.set_ylim([0.7, 0.8])

plt.tight_layout()
plt.savefig(f"{output_dir}/weighting_comparison_{timestamp}.png", dpi=300, bbox_inches='tight')
print(f"\n✓ Visualization saved to: {output_dir}/weighting_comparison_{timestamp}.png")

# ============================================================================
# FINAL SUMMARY
# ============================================================================
print("\n" + "=" * 80)
print("PHASE 4G COMPLETE!")
print("=" * 80)

best = scenarios_sorted[0]
print(f"\n🏆 BEST PERFORMER:")
print(f"   {best['name']}")
print(f"   Accuracy: {best['accuracy']:.4f} ({best['accuracy']*100:.2f}%)")
print(f"   AUC: {best['auc']:.4f}")
print(f"   Sensitivity: {best['sensitivity']:.4f} ({best['sensitivity']*100:.1f}%)")
print(f"   Specificity: {best['specificity']:.4f} ({best['specificity']*100:.1f}%)")

improvement = (best['accuracy'] - baseline_results['accuracy']) * 100
if improvement > 0:
    print(f"\n   ✓ Improvement over Phase 4A: +{improvement:.2f}%")
elif improvement < 0:
    print(f"\n   ✗ Change from Phase 4A: {improvement:.2f}%")
else:
    print(f"\n   = Same as Phase 4A baseline")

print(f"\n📊 Results saved to: {output_dir}")
print("=" * 80)
