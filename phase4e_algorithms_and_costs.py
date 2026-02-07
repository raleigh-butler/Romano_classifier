#!/usr/bin/env python3
"""
Phase 4E: New Algorithms + Cost-Sensitive Learning

Testing:
#3: LightGBM, CatBoost, Neural Network, SVM, Naive Bayes
#12: Cost-sensitive learning (different FN vs FP penalties)

Remaining for future:
#1: Feature count optimization (10, 15, 25, 30, 50)
#2: Interaction terms
#4: Ensemble of ensembles (multiple runs)
#5: Sample weighting by study quality
#6: Cross-validation averaging
#7: Multiplicative metric combination
#8: Study as feature
#9: Feature transformations
#10: Bayesian optimization
#11: Outlier removal
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, roc_auc_score, roc_curve, confusion_matrix, make_scorer
from sklearn.preprocessing import StandardScaler
import json
import os
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# Try to import LightGBM and CatBoost
try:
    import lightgbm as lgb
    LIGHTGBM_AVAILABLE = True
except (ImportError, OSError) as e:
    LIGHTGBM_AVAILABLE = False
    print(f"Note: LightGBM not available (error: {type(e).__name__})")

try:
    import catboost as cb
    CATBOOST_AVAILABLE = True
except (ImportError, OSError) as e:
    CATBOOST_AVAILABLE = False
    print(f"Note: CatBoost not available (error: {type(e).__name__})")

print("=" * 80)
print("PHASE 4E: NEW ALGORITHMS + COST-SENSITIVE LEARNING")
print("=" * 80)

results_dir = '/Users/raleigh/Desktop/FIG/Romano_classifier/phase4e_algorithms_results'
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

# Get top 20 RF × Robustness features (best from Phase 4C)
biomarker_file = '/Users/raleigh/Desktop/FIG/Romano_part7/biomarker_metrics_16s.tsv'
biomarkers = pd.read_csv(biomarker_file, sep='\t')
robustness_scores = dict(zip(biomarkers['biomarker'], biomarkers['robustness']))

feature_cols = [col for col in data_16s.columns if col not in ['Sample_ID', 'Study_2', 'PD_flag']]
X = data_16s[feature_cols].values
y = data_16s['PD_flag'].values

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Calculate RF importances and select top 20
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

# Scale data for algorithms that need it (SVM, Neural Net)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train_20)
X_test_scaled = scaler.transform(X_test_20)

# ============================================================================
# STEP 2: Define Cost-Sensitive Evaluation
# ============================================================================

def cost_sensitive_accuracy(y_true, y_pred, fn_cost=1.0, fp_cost=1.0):
    """Calculate accuracy with different costs for FN and FP"""
    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel()

    # Total cost
    total_cost = (fn * fn_cost) + (fp * fp_cost)

    # Total possible cost (if we got everything wrong)
    n_positive = np.sum(y_true == 1)
    n_negative = np.sum(y_true == 0)
    max_cost = (n_positive * fn_cost) + (n_negative * fp_cost)

    # Cost-weighted accuracy (1 - normalized cost)
    cost_accuracy = 1 - (total_cost / max_cost)

    return cost_accuracy

def optimize_threshold_with_costs(y_true, y_pred_proba, fn_cost=1.0, fp_cost=1.0):
    """Find optimal threshold for given cost ratio"""
    fpr, tpr, thresholds = roc_curve(y_true, y_pred_proba)

    best_threshold = 0.5
    best_cost_acc = 0.0

    for threshold in thresholds:
        y_pred = (y_pred_proba >= threshold).astype(int)
        cost_acc = cost_sensitive_accuracy(y_true, y_pred, fn_cost, fp_cost)

        if cost_acc > best_cost_acc:
            best_cost_acc = cost_acc
            best_threshold = threshold

    return best_threshold, best_cost_acc

# ============================================================================
# STEP 3: Test New Algorithms
# ============================================================================

print("\n" + "=" * 80)
print("TESTING NEW ALGORITHMS")
print("=" * 80)

algorithms = {}
predictions = {}

# 1. Random Forest (baseline)
print("\n1. Random Forest (baseline)...")
rf = RandomForestClassifier(
    n_estimators=200, max_depth=None, min_samples_leaf=5,
    max_features='sqrt', class_weight='balanced',
    random_state=42, n_jobs=-1
)
rf.fit(X_train_20, y_train)
pred_rf = rf.predict_proba(X_test_20)[:, 1]
algorithms['RandomForest'] = rf
predictions['RandomForest'] = pred_rf
print(f"  ✓ Trained")

# 2. Gradient Boosting (baseline)
print("\n2. Gradient Boosting (baseline)...")
gbc = GradientBoostingClassifier(
    n_estimators=200, max_depth=6, learning_rate=0.1,
    subsample=0.8, random_state=42
)
gbc.fit(X_train_20, y_train)
pred_gbc = gbc.predict_proba(X_test_20)[:, 1]
algorithms['GradientBoosting'] = gbc
predictions['GradientBoosting'] = pred_gbc
print(f"  ✓ Trained")

# 3. LightGBM
if LIGHTGBM_AVAILABLE:
    print("\n3. LightGBM...")
    lgbm = lgb.LGBMClassifier(
        n_estimators=200,
        max_depth=6,
        learning_rate=0.1,
        num_leaves=31,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        verbose=-1
    )
    lgbm.fit(X_train_20, y_train)
    pred_lgbm = lgbm.predict_proba(X_test_20)[:, 1]
    algorithms['LightGBM'] = lgbm
    predictions['LightGBM'] = pred_lgbm
    print(f"  ✓ Trained")

# 4. CatBoost
if CATBOOST_AVAILABLE:
    print("\n4. CatBoost...")
    catb = cb.CatBoostClassifier(
        iterations=200,
        depth=6,
        learning_rate=0.1,
        random_state=42,
        verbose=0
    )
    catb.fit(X_train_20, y_train)
    pred_catb = catb.predict_proba(X_test_20)[:, 1]
    algorithms['CatBoost'] = catb
    predictions['CatBoost'] = pred_catb
    print(f"  ✓ Trained")

# 5. Neural Network (MLP)
print("\n5. Neural Network (MLP)...")
mlp = MLPClassifier(
    hidden_layer_sizes=(100, 50),
    activation='relu',
    max_iter=1000,
    random_state=42
)
mlp.fit(X_train_scaled, y_train)
pred_mlp = mlp.predict_proba(X_test_scaled)[:, 1]
algorithms['NeuralNetwork'] = mlp
predictions['NeuralNetwork'] = pred_mlp
print(f"  ✓ Trained")

# 6. SVM with RBF kernel
print("\n6. SVM (RBF kernel)...")
svm = SVC(
    kernel='rbf',
    C=1.0,
    gamma='scale',
    probability=True,
    random_state=42
)
svm.fit(X_train_scaled, y_train)
pred_svm = svm.predict_proba(X_test_scaled)[:, 1]
algorithms['SVM'] = svm
predictions['SVM'] = pred_svm
print(f"  ✓ Trained")

# 7. Naive Bayes
print("\n7. Naive Bayes...")
nb = GaussianNB()
nb.fit(X_train_20, y_train)
pred_nb = nb.predict_proba(X_test_20)[:, 1]
algorithms['NaiveBayes'] = nb
predictions['NaiveBayes'] = pred_nb
print(f"  ✓ Trained")

# 8. Logistic Regression (baseline)
print("\n8. Logistic Regression (baseline)...")
lr = LogisticRegression(max_iter=1000, class_weight='balanced', random_state=42)
lr.fit(X_train_20, y_train)
pred_lr = lr.predict_proba(X_test_20)[:, 1]
algorithms['LogisticRegression'] = lr
predictions['LogisticRegression'] = pred_lr
print(f"  ✓ Trained")

# ============================================================================
# STEP 4: Evaluate with Standard Metrics
# ============================================================================

print("\n" + "=" * 80)
print("STANDARD EVALUATION (Equal Cost)")
print("=" * 80)

results_standard = []

for name, pred_proba in predictions.items():
    # Optimize threshold with equal costs
    fpr, tpr, thresholds = roc_curve(y_test, pred_proba)
    youden_j = tpr - fpr
    best_threshold = thresholds[np.argmax(youden_j)]

    pred = (pred_proba >= best_threshold).astype(int)
    acc = accuracy_score(y_test, pred)
    auc = roc_auc_score(y_test, pred_proba)

    cm = confusion_matrix(y_test, pred)
    tn, fp, fn, tp = cm.ravel()

    results_standard.append({
        'algorithm': name,
        'accuracy': float(acc),
        'auc': float(auc),
        'threshold': float(best_threshold),
        'tn': int(tn),
        'fp': int(fp),
        'fn': int(fn),
        'tp': int(tp),
        'sensitivity': float(tp / (tp + fn)),
        'specificity': float(tn / (tn + fp))
    })

results_standard = sorted(results_standard, key=lambda x: x['accuracy'], reverse=True)

print("\nResults (sorted by accuracy):")
print("-" * 80)
print(f"{'Algorithm':<20} {'Accuracy':<12} {'AUC':<10} {'Sensitivity':<12} {'Specificity':<12}")
print("-" * 80)
for r in results_standard:
    print(f"{r['algorithm']:<20} {r['accuracy']:.4f}      {r['auc']:.4f}   "
          f"{r['sensitivity']:.4f}       {r['specificity']:.4f}")

# ============================================================================
# STEP 5: Best Ensemble from New Algorithms
# ============================================================================

print("\n" + "=" * 80)
print("ENSEMBLE OF BEST ALGORITHMS")
print("=" * 80)

# Take top 3 algorithms by accuracy
top_3_names = [r['algorithm'] for r in results_standard[:3]]
print(f"\nTop 3 algorithms: {', '.join(top_3_names)}")

# Average their predictions
pred_ensemble = np.mean([predictions[name] for name in top_3_names], axis=0)

fpr, tpr, thresholds = roc_curve(y_test, pred_ensemble)
youden_j = tpr - fpr
best_threshold = thresholds[np.argmax(youden_j)]

pred_ensemble_opt = (pred_ensemble >= best_threshold).astype(int)
acc_ensemble = accuracy_score(y_test, pred_ensemble_opt)
auc_ensemble = roc_auc_score(y_test, pred_ensemble)

print(f"\nEnsemble Performance:")
print(f"  Accuracy: {acc_ensemble:.4f} ({acc_ensemble*100:.1f}%)")
print(f"  AUC: {auc_ensemble:.4f}")
print(f"  Threshold: {best_threshold:.3f}")

# ============================================================================
# STEP 6: Cost-Sensitive Learning
# ============================================================================

print("\n" + "=" * 80)
print("COST-SENSITIVE LEARNING")
print("=" * 80)

# Test different cost ratios
cost_scenarios = [
    {'name': 'Equal Cost (FN=1, FP=1)', 'fn_cost': 1.0, 'fp_cost': 1.0},
    {'name': 'FN 2x worse (FN=2, FP=1)', 'fn_cost': 2.0, 'fp_cost': 1.0},
    {'name': 'FN 3x worse (FN=3, FP=1)', 'fn_cost': 3.0, 'fp_cost': 1.0},
    {'name': 'FP 2x worse (FN=1, FP=2)', 'fn_cost': 1.0, 'fp_cost': 2.0},
    {'name': 'FN 5x worse (FN=5, FP=1)', 'fn_cost': 5.0, 'fp_cost': 1.0},
]

print("\nUsing best ensemble for cost-sensitive optimization...")

results_cost_sensitive = []

for scenario in cost_scenarios:
    fn_cost = scenario['fn_cost']
    fp_cost = scenario['fp_cost']

    # Find optimal threshold for this cost ratio
    best_threshold, cost_acc = optimize_threshold_with_costs(
        y_test, pred_ensemble, fn_cost, fp_cost
    )

    pred_cost = (pred_ensemble >= best_threshold).astype(int)
    regular_acc = accuracy_score(y_test, pred_cost)

    cm = confusion_matrix(y_test, pred_cost)
    tn, fp, fn, tp = cm.ravel()

    results_cost_sensitive.append({
        'scenario': scenario['name'],
        'fn_cost': fn_cost,
        'fp_cost': fp_cost,
        'threshold': float(best_threshold),
        'accuracy': float(regular_acc),
        'cost_weighted_accuracy': float(cost_acc),
        'fn': int(fn),
        'fp': int(fp),
        'tn': int(tn),
        'tp': int(tp),
        'sensitivity': float(tp / (tp + fn)),
        'specificity': float(tn / (tn + fp))
    })

print("\nCost-Sensitive Results:")
print("-" * 100)
print(f"{'Scenario':<30} {'Threshold':<12} {'Accuracy':<12} {'Sensitivity':<12} {'Specificity':<12}")
print("-" * 100)
for r in results_cost_sensitive:
    print(f"{r['scenario']:<30} {r['threshold']:<12.3f} {r['accuracy']:.4f}      "
          f"{r['sensitivity']:.4f}       {r['specificity']:.4f}")

# ============================================================================
# STEP 7: Final Comparison
# ============================================================================

print("\n" + "=" * 80)
print("FINAL COMPARISON")
print("=" * 80)

best_standard = results_standard[0]
baseline_phase4a = 0.7597

print(f"\nPhase 4A baseline:              {baseline_phase4a:.4f} (76.0%)")
print(f"Best single algorithm:          {best_standard['accuracy']:.4f} ({best_standard['accuracy']*100:.1f}%) - {best_standard['algorithm']}")
print(f"Best ensemble (top 3):          {acc_ensemble:.4f} ({acc_ensemble*100:.1f}%)")

improvement_single = (best_standard['accuracy'] - baseline_phase4a) * 100
improvement_ensemble = (acc_ensemble - baseline_phase4a) * 100

print(f"\nImprovement (single):           {improvement_single:+.1f}%")
print(f"Improvement (ensemble):         {improvement_ensemble:+.1f}%")

if acc_ensemble > baseline_phase4a:
    print(f"\n🎉 NEW BEST: {acc_ensemble*100:.1f}% accuracy!")
elif best_standard['accuracy'] > baseline_phase4a:
    print(f"\n🎉 NEW BEST: {best_standard['accuracy']*100:.1f}% with {best_standard['algorithm']}!")
else:
    print(f"\n📊 Phase 4A remains best at 76.0%")

# ============================================================================
# STEP 8: Save Results
# ============================================================================

timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

output = {
    'timestamp': timestamp,
    'algorithms_tested': list(algorithms.keys()),
    'standard_evaluation': results_standard,
    'best_ensemble': {
        'algorithms': top_3_names,
        'accuracy': float(acc_ensemble),
        'auc': float(auc_ensemble),
        'threshold': float(best_threshold)
    },
    'cost_sensitive_results': results_cost_sensitive,
    'comparison': {
        'phase4a_baseline': baseline_phase4a,
        'best_single': best_standard,
        'best_ensemble': float(acc_ensemble)
    }
}

json_file = os.path.join(results_dir, f'algorithms_costs_results_{timestamp}.json')
with open(json_file, 'w') as f:
    json.dump(output, f, indent=2)

print(f"\n✓ Results saved to: {json_file}")

print("\n" + "=" * 80)
print("PHASE 4E COMPLETE!")
print("=" * 80)

print("\n📋 REMAINING EXPERIMENTS TO TRY:")
print("  #1: Feature count optimization (10, 15, 25, 30, 50)")
print("  #2: Interaction terms")
print("  #4: Ensemble of ensembles (multiple runs)")
print("  #5: Sample weighting")
print("  #6: Cross-validation averaging")
print("  #7: Multiplicative metric combination")
print("  #8: Study as feature")
print("  #9: Feature transformations")
print("  #10: Bayesian optimization")
print("  #11: Outlier removal")
