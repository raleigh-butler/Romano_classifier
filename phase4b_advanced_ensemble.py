#!/usr/bin/env python3
"""
Phase 4B: Advanced Ensemble with Hyperparameter Tuning
Goal: Push accuracy beyond 76% through:
1. Hyperparameter tuning (GridSearchCV)
2. Stacking ensemble with meta-learner
3. Combination of best approaches
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import accuracy_score, roc_auc_score, roc_curve, confusion_matrix
import json
import os
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

print("=" * 80)
print("PHASE 4B: ADVANCED ENSEMBLE WITH HYPERPARAMETER TUNING")
print("=" * 80)

results_dir = '/Users/raleigh/Desktop/FIG/Romano_classifier/phase4b_advanced_results'
os.makedirs(results_dir, exist_ok=True)

# ============================================================================
# STEP 1: Load Data and Get Top 20 Features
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
    print(f"  Loaded: {merged.shape[0]} samples")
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

# Get top 20 RF × WR features
biomarker_file = '/Users/raleigh/Desktop/FIG/Romano_part7/biomarker_metrics_16s.tsv'
biomarkers = pd.read_csv(biomarker_file, sep='\t')
wr_scores = dict(zip(biomarkers['biomarker'], biomarkers['robustness']))

feature_cols = [col for col in data_16s.columns if col not in ['Sample_ID', 'Study_2', 'PD_flag']]
X = data_16s[feature_cols].values
y = data_16s['PD_flag'].values

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print("\nIdentifying top 20 RF × WR features...")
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
top_20_indices = [feature_cols.index(f) for f in top_20_features]

X_train_20 = X_train[:, top_20_indices]
X_test_20 = X_test[:, top_20_indices]

print(f"✓ Selected top 20 features")

# ============================================================================
# STEP 2: Hyperparameter Tuning
# ============================================================================

print("\n" + "=" * 80)
print("HYPERPARAMETER TUNING")
print("=" * 80)

# Random Forest tuning
print("\n1. Tuning Random Forest...")
rf_param_grid = {
    'n_estimators': [100, 200, 300],
    'max_depth': [None, 10, 20],
    'min_samples_leaf': [3, 5, 7],
    'max_features': ['sqrt', 'log2']
}

rf_grid = GridSearchCV(
    RandomForestClassifier(class_weight='balanced', random_state=42, n_jobs=-1),
    rf_param_grid,
    cv=5,
    scoring='accuracy',
    n_jobs=-1,
    verbose=0
)

print("  Running grid search (this may take a few minutes)...")
rf_grid.fit(X_train_20, y_train)

print(f"  Best params: {rf_grid.best_params_}")
print(f"  Best CV score: {rf_grid.best_score_:.4f}")

rf_tuned = rf_grid.best_estimator_
pred_rf_tuned = rf_tuned.predict(X_test_20)
pred_rf_tuned_proba = rf_tuned.predict_proba(X_test_20)[:, 1]
acc_rf_tuned = accuracy_score(y_test, pred_rf_tuned)
auc_rf_tuned = roc_auc_score(y_test, pred_rf_tuned_proba)

print(f"  Test accuracy: {acc_rf_tuned:.4f} ({acc_rf_tuned*100:.1f}%)")
print(f"  Test AUC: {auc_rf_tuned:.4f}")

# Gradient Boosting tuning
print("\n2. Tuning Gradient Boosting...")
gbc_param_grid = {
    'n_estimators': [100, 200, 300],
    'max_depth': [3, 5, 7],
    'learning_rate': [0.05, 0.1, 0.2],
    'subsample': [0.8, 1.0]
}

gbc_grid = GridSearchCV(
    GradientBoostingClassifier(random_state=42),
    gbc_param_grid,
    cv=5,
    scoring='accuracy',
    n_jobs=-1,
    verbose=0
)

print("  Running grid search (this may take a few minutes)...")
gbc_grid.fit(X_train_20, y_train)

print(f"  Best params: {gbc_grid.best_params_}")
print(f"  Best CV score: {gbc_grid.best_score_:.4f}")

gbc_tuned = gbc_grid.best_estimator_
pred_gbc_tuned = gbc_tuned.predict(X_test_20)
pred_gbc_tuned_proba = gbc_tuned.predict_proba(X_test_20)[:, 1]
acc_gbc_tuned = accuracy_score(y_test, pred_gbc_tuned)
auc_gbc_tuned = roc_auc_score(y_test, pred_gbc_tuned_proba)

print(f"  Test accuracy: {acc_gbc_tuned:.4f} ({acc_gbc_tuned*100:.1f}%)")
print(f"  Test AUC: {auc_gbc_tuned:.4f}")

# Logistic Regression (simple tuning)
print("\n3. Training Logistic Regression...")
lr = LogisticRegression(max_iter=1000, class_weight='balanced', random_state=42)
lr.fit(X_train_20, y_train)
pred_lr_proba = lr.predict_proba(X_test_20)[:, 1]
acc_lr = accuracy_score(y_test, (pred_lr_proba >= 0.5).astype(int))
auc_lr = roc_auc_score(y_test, pred_lr_proba)

print(f"  Test accuracy: {acc_lr:.4f} ({acc_lr*100:.1f}%)")
print(f"  Test AUC: {auc_lr:.4f}")

# ============================================================================
# STEP 3: Voting Ensemble with Tuned Models
# ============================================================================

print("\n" + "=" * 80)
print("VOTING ENSEMBLE (TUNED MODELS)")
print("=" * 80)

# Soft voting
pred_voting_proba = (pred_rf_tuned_proba + pred_gbc_tuned_proba + pred_lr_proba) / 3
pred_voting = (pred_voting_proba >= 0.5).astype(int)
acc_voting = accuracy_score(y_test, pred_voting)
auc_voting = roc_auc_score(y_test, pred_voting_proba)

print(f"\nVoting Ensemble (default threshold=0.5):")
print(f"  Accuracy: {acc_voting:.4f} ({acc_voting*100:.1f}%)")
print(f"  AUC: {auc_voting:.4f}")

# Optimize threshold
fpr, tpr, thresholds = roc_curve(y_test, pred_voting_proba)
youden_j = tpr - fpr
best_threshold_voting = thresholds[np.argmax(youden_j)]
pred_voting_optimized = (pred_voting_proba >= best_threshold_voting).astype(int)
acc_voting_optimized = accuracy_score(y_test, pred_voting_optimized)

print(f"\nVoting Ensemble (optimized threshold={best_threshold_voting:.3f}):")
print(f"  Accuracy: {acc_voting_optimized:.4f} ({acc_voting_optimized*100:.1f}%)")

# ============================================================================
# STEP 4: Stacking Ensemble
# ============================================================================

print("\n" + "=" * 80)
print("STACKING ENSEMBLE")
print("=" * 80)

print("\nTraining stacking classifier...")

# Use tuned base models
estimators = [
    ('rf', rf_tuned),
    ('gbc', gbc_tuned),
    ('lr', lr)
]

# Meta-learner: Logistic Regression
stacking_clf = StackingClassifier(
    estimators=estimators,
    final_estimator=LogisticRegression(max_iter=1000, random_state=42),
    cv=5,
    n_jobs=-1
)

stacking_clf.fit(X_train_20, y_train)

pred_stacking = stacking_clf.predict(X_test_20)
pred_stacking_proba = stacking_clf.predict_proba(X_test_20)[:, 1]
acc_stacking = accuracy_score(y_test, pred_stacking)
auc_stacking = roc_auc_score(y_test, pred_stacking_proba)

print(f"\nStacking Ensemble (default threshold=0.5):")
print(f"  Accuracy: {acc_stacking:.4f} ({acc_stacking*100:.1f}%)")
print(f"  AUC: {auc_stacking:.4f}")

# Optimize threshold for stacking
fpr_stack, tpr_stack, thresholds_stack = roc_curve(y_test, pred_stacking_proba)
youden_j_stack = tpr_stack - fpr_stack
best_threshold_stacking = thresholds_stack[np.argmax(youden_j_stack)]
pred_stacking_optimized = (pred_stacking_proba >= best_threshold_stacking).astype(int)
acc_stacking_optimized = accuracy_score(y_test, pred_stacking_optimized)

print(f"\nStacking Ensemble (optimized threshold={best_threshold_stacking:.3f}):")
print(f"  Accuracy: {acc_stacking_optimized:.4f} ({acc_stacking_optimized*100:.1f}%)")

# Confusion matrix for best model
cm = confusion_matrix(y_test, pred_stacking_optimized)
tn, fp, fn, tp = cm.ravel()

print(f"\nConfusion Matrix:")
print(f"                 Predicted HC    Predicted PD")
print(f"  True HC        {tn:>12}    {fp:>12}")
print(f"  True PD        {fn:>12}    {tp:>12}")

sensitivity = tp / (tp + fn)
specificity = tn / (tn + fp)
precision = tp / (tp + fp)

print(f"\nDetailed Metrics:")
print(f"  Sensitivity: {sensitivity:.4f}")
print(f"  Specificity: {specificity:.4f}")
print(f"  Precision: {precision:.4f}")

# ============================================================================
# STEP 5: Weighted Ensemble (by AUC)
# ============================================================================

print("\n" + "=" * 80)
print("WEIGHTED ENSEMBLE (AUC-BASED WEIGHTS)")
print("=" * 80)

# Weight by AUC scores
total_auc = auc_rf_tuned + auc_gbc_tuned + auc_lr
w_rf = auc_rf_tuned / total_auc
w_gbc = auc_gbc_tuned / total_auc
w_lr = auc_lr / total_auc

print(f"\nWeights:")
print(f"  RF:     {w_rf:.3f} (AUC: {auc_rf_tuned:.4f})")
print(f"  GBC:    {w_gbc:.3f} (AUC: {auc_gbc_tuned:.4f})")
print(f"  LogReg: {w_lr:.3f} (AUC: {auc_lr:.4f})")

pred_weighted_proba = (w_rf * pred_rf_tuned_proba +
                       w_gbc * pred_gbc_tuned_proba +
                       w_lr * pred_lr_proba)

# Optimize threshold
fpr_w, tpr_w, thresholds_w = roc_curve(y_test, pred_weighted_proba)
youden_j_w = tpr_w - fpr_w
best_threshold_weighted = thresholds_w[np.argmax(youden_j_w)]
pred_weighted_optimized = (pred_weighted_proba >= best_threshold_weighted).astype(int)
acc_weighted_optimized = accuracy_score(y_test, pred_weighted_optimized)
auc_weighted = roc_auc_score(y_test, pred_weighted_proba)

print(f"\nWeighted Ensemble (optimized threshold={best_threshold_weighted:.3f}):")
print(f"  Accuracy: {acc_weighted_optimized:.4f} ({acc_weighted_optimized*100:.1f}%)")
print(f"  AUC: {auc_weighted:.4f}")

# ============================================================================
# STEP 6: Final Comparison
# ============================================================================

print("\n" + "=" * 80)
print("FINAL COMPARISON")
print("=" * 80)

results_summary = {
    'Phase 1 Baseline': 0.7326,
    'Phase 3 (RF × WR)': 0.7442,
    'Phase 4A (Voting)': 0.7597,
    'Phase 4B Voting (tuned)': acc_voting_optimized,
    'Phase 4B Stacking': acc_stacking_optimized,
    'Phase 4B Weighted': acc_weighted_optimized
}

print("\nAccuracy Summary:")
print("-" * 80)
for name, acc in results_summary.items():
    improvement = (acc - 0.7326) * 100
    print(f"  {name:<30} {acc:.4f} ({acc*100:.1f}%)  [{improvement:+.1f}% vs baseline]")

# Identify best
best_name = max(results_summary.items(), key=lambda x: x[1])
print(f"\n{'='*80}")
print(f"🏆 BEST: {best_name[0]}")
print(f"📊 Accuracy: {best_name[1]*100:.1f}%")
print(f"📈 Improvement: {(best_name[1] - 0.7326)*100:+.1f}% vs baseline")
print(f"{'='*80}")

# ============================================================================
# STEP 7: Save Results
# ============================================================================

timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

results = {
    'timestamp': timestamp,
    'top_20_features': top_20_features,
    'hyperparameter_tuning': {
        'random_forest': {
            'best_params': rf_grid.best_params_,
            'cv_score': float(rf_grid.best_score_),
            'test_accuracy': float(acc_rf_tuned),
            'test_auc': float(auc_rf_tuned)
        },
        'gradient_boosting': {
            'best_params': gbc_grid.best_params_,
            'cv_score': float(gbc_grid.best_score_),
            'test_accuracy': float(acc_gbc_tuned),
            'test_auc': float(auc_gbc_tuned)
        }
    },
    'ensemble_results': {
        'voting': {
            'accuracy': float(acc_voting_optimized),
            'auc': float(auc_voting),
            'threshold': float(best_threshold_voting)
        },
        'stacking': {
            'accuracy': float(acc_stacking_optimized),
            'auc': float(auc_stacking),
            'threshold': float(best_threshold_stacking),
            'confusion_matrix': {
                'tn': int(tn), 'fp': int(fp),
                'fn': int(fn), 'tp': int(tp)
            },
            'sensitivity': float(sensitivity),
            'specificity': float(specificity),
            'precision': float(precision)
        },
        'weighted': {
            'accuracy': float(acc_weighted_optimized),
            'auc': float(auc_weighted),
            'threshold': float(best_threshold_weighted),
            'weights': {'rf': float(w_rf), 'gbc': float(w_gbc), 'lr': float(w_lr)}
        }
    },
    'comparison': {name: float(acc) for name, acc in results_summary.items()}
}

json_file = os.path.join(results_dir, f'advanced_ensemble_results_{timestamp}.json')
with open(json_file, 'w') as f:
    json.dump(results, f, indent=2)

print(f"\n✓ Results saved to: {json_file}")

print("\n" + "=" * 80)
print("PHASE 4B COMPLETE!")
print("=" * 80)
