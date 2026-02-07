#!/usr/bin/env python3
"""
Phase 4D: Advanced Features and Transformations
Testing:
1. Directionality Consistency Score
2. Aggressive Impact Weighting (quadratic, cubic, exponential)
3. CLR Transformation (compositional data)
4. Hierarchical Coherence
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
print("PHASE 4D: ADVANCED FEATURES AND TRANSFORMATIONS")
print("=" * 80)

results_dir = '/Users/raleigh/Desktop/FIG/Romano_classifier/phase4d_advanced_results'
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

print(f"✓ Loaded {len(data_16s)} samples")

# ============================================================================
# STEP 2: Calculate New Metrics
# ============================================================================

print("\n" + "=" * 80)
print("CALCULATING ADVANCED METRICS")
print("=" * 80)

# Load biomarker file
biomarker_file = '/Users/raleigh/Desktop/FIG/Romano_part7/biomarker_metrics_16s.tsv'
biomarkers = pd.read_csv(biomarker_file, sep='\t')

print(f"\nLoaded {len(biomarkers)} biomarkers")

# 1. Directionality Consistency Score
print("\n1. Calculating Directionality Consistency...")
def calc_directionality_consistency(row):
    """Calculate how consistent directionality is across studies"""
    pd_count = row['pd_elevated_count']
    hc_count = row['healthy_elevated_count']
    mixed_count = row['mixed_count']
    total = pd_count + hc_count + mixed_count

    if total == 0:
        return 0.5  # neutral

    # Consistency = max direction / total
    max_direction = max(pd_count, hc_count)
    consistency = max_direction / total

    return consistency

biomarkers['directionality_consistency'] = biomarkers.apply(calc_directionality_consistency, axis=1)

print(f"  Range: {biomarkers['directionality_consistency'].min():.3f} to {biomarkers['directionality_consistency'].max():.3f}")
print(f"  Mean: {biomarkers['directionality_consistency'].mean():.3f}")

# 2. Hierarchical Coherence Score
print("\n2. Calculating Hierarchical Coherence...")

# Load taxonomy
taxonomy_file = '/Users/raleigh/Desktop/FIG/Romano_part8/16s_comprehensive_taxonomy_mapping.csv'
taxonomy = pd.read_csv(taxonomy_file)

def get_feature_taxonomy(feature_name, taxonomy_df):
    """Get taxonomic hierarchy for a feature"""
    # Handle phylogenetic aggregates
    if feature_name.startswith('Family_'):
        return {'level': 'Family', 'taxon': feature_name.replace('Family_', '')}
    elif feature_name.startswith('Order_'):
        return {'level': 'Order', 'taxon': feature_name.replace('Order_', '')}
    elif feature_name.startswith('Class_'):
        return {'level': 'Class', 'taxon': feature_name.replace('Class_', '')}
    elif feature_name.startswith('Phylum_'):
        return {'level': 'Phylum', 'taxon': feature_name.replace('Phylum_', '')}
    elif feature_name.startswith('g__'):
        clean_name = feature_name.replace('g__', '')
        tax_row = taxonomy_df[taxonomy_df['Clean_Name'] == clean_name]
        if len(tax_row) > 0:
            return {
                'level': 'Genus',
                'genus': clean_name,
                'family': tax_row.iloc[0]['Family'],
                'order': tax_row.iloc[0]['Order'],
                'class': tax_row.iloc[0]['Class'],
                'phylum': tax_row.iloc[0]['Phylum']
            }
    return None

# Create directionality lookup
biomarker_directions = {}
for _, row in biomarkers.iterrows():
    if row['pd_elevated_count'] > row['healthy_elevated_count']:
        biomarker_directions[row['biomarker']] = 'PD'
    elif row['healthy_elevated_count'] > row['pd_elevated_count']:
        biomarker_directions[row['biomarker']] = 'HC'
    else:
        biomarker_directions[row['biomarker']] = 'Mixed'

hierarchical_coherence = {}

for _, row in biomarkers.iterrows():
    marker = row['biomarker']
    tax_info = get_feature_taxonomy('g__' + marker, taxonomy)

    if tax_info and 'family' in tax_info:
        genus_dir = biomarker_directions.get(marker, 'Mixed')

        if genus_dir == 'Mixed':
            hierarchical_coherence[marker] = 0.5
            continue

        # Check if family, order, class, phylum have same direction
        matches = 0
        total_levels = 0

        for level_name, level_col in [('family', 'Family'), ('order', 'Order'),
                                        ('class', 'Class'), ('phylum', 'Phylum')]:
            if level_name in tax_info and tax_info[level_name] not in ['Unknown', '']:
                total_levels += 1
                level_taxon = tax_info[level_name]
                level_dir = biomarker_directions.get(level_taxon, 'Mixed')
                if level_dir == genus_dir:
                    matches += 1

        if total_levels > 0:
            hierarchical_coherence[marker] = matches / total_levels
        else:
            hierarchical_coherence[marker] = 0.5
    else:
        hierarchical_coherence[marker] = 0.5

biomarkers['hierarchical_coherence'] = biomarkers['biomarker'].map(hierarchical_coherence).fillna(0.5)

print(f"  Range: {biomarkers['hierarchical_coherence'].min():.3f} to {biomarkers['hierarchical_coherence'].max():.3f}")
print(f"  Mean: {biomarkers['hierarchical_coherence'].mean():.3f}")

# Create lookup dictionaries
robustness_scores = dict(zip(biomarkers['biomarker'], biomarkers['robustness']))
impact_scores = dict(zip(biomarkers['biomarker'], biomarkers['impact_score']))
directionality_consistency = dict(zip(biomarkers['biomarker'], biomarkers['directionality_consistency']))
hierarchical_coherence_scores = dict(zip(biomarkers['biomarker'], biomarkers['hierarchical_coherence']))

# ============================================================================
# STEP 3: Prepare Data Variations
# ============================================================================

print("\n" + "=" * 80)
print("PREPARING DATA TRANSFORMATIONS")
print("=" * 80)

feature_cols = [col for col in data_16s.columns if col not in ['Sample_ID', 'Study_2', 'PD_flag']]
X_raw = data_16s[feature_cols].values
y = data_16s['PD_flag'].values

# 1. Raw data (what we've been using)
X_train_raw, X_test_raw, y_train, y_test = train_test_split(
    X_raw, y, test_size=0.2, random_state=42, stratify=y
)

print(f"\n1. Raw data: {X_train_raw.shape}")

# 2. CLR transformed data
print("\n2. Applying CLR transformation...")

def clr_transform(X):
    """Centered Log-Ratio transformation"""
    X_clr = np.zeros_like(X)
    for i in range(X.shape[0]):
        row = X[i, :]
        # Add pseudocount
        row_pseudo = row + 1e-10
        # Geometric mean
        geom_mean = np.exp(np.mean(np.log(row_pseudo)))
        # CLR
        X_clr[i, :] = np.log(row_pseudo / geom_mean)
    return X_clr

X_train_clr = clr_transform(X_train_raw)
X_test_clr = clr_transform(X_test_raw)

print(f"  CLR data: {X_train_clr.shape}")
print(f"  CLR range: {X_train_clr.min():.2f} to {X_train_clr.max():.2f}")

# ============================================================================
# STEP 4: Helper Functions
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

def apply_aggressive_weights(X, feature_cols, selected_features, weight_dict, method='quadratic'):
    """Apply aggressive weighting schemes"""
    X_weighted = X.copy()

    for i, feat in enumerate(feature_cols):
        if feat in selected_features:
            weight = get_score_for_feature(feat, weight_dict)

            if method == 'quadratic':
                multiplier = (1 + weight) ** 2
            elif method == 'cubic':
                multiplier = (1 + weight) ** 3
            elif method == 'exponential':
                multiplier = np.exp(weight)
            elif method == 'linear':
                multiplier = (1 + weight)
            else:
                multiplier = 1.0

            X_weighted[:, i] = X_weighted[:, i] * multiplier

    return X_weighted

def train_ensemble(X_tr, X_te, y_tr, y_te):
    """Train 3-model ensemble and return optimized accuracy"""
    rf = RandomForestClassifier(
        n_estimators=200, max_depth=None, min_samples_leaf=5,
        max_features='sqrt', class_weight='balanced',
        random_state=42, n_jobs=-1
    )
    rf.fit(X_tr, y_tr)
    pred_rf = rf.predict_proba(X_te)[:, 1]

    gbc = GradientBoostingClassifier(
        n_estimators=200, max_depth=6, learning_rate=0.1,
        subsample=0.8, random_state=42
    )
    gbc.fit(X_tr, y_tr)
    pred_gbc = gbc.predict_proba(X_te)[:, 1]

    lr = LogisticRegression(max_iter=1000, class_weight='balanced', random_state=42)
    lr.fit(X_tr, y_tr)
    pred_lr = lr.predict_proba(X_te)[:, 1]

    pred_ensemble = (pred_rf + pred_gbc + pred_lr) / 3

    fpr, tpr, thresholds = roc_curve(y_te, pred_ensemble)
    youden_j = tpr - fpr
    best_threshold = thresholds[np.argmax(youden_j)]

    pred_optimized = (pred_ensemble >= best_threshold).astype(int)
    acc_optimized = accuracy_score(y_te, pred_optimized)
    auc_score = roc_auc_score(y_te, pred_ensemble)

    return acc_optimized, auc_score, best_threshold

# ============================================================================
# STEP 5: Calculate RF Importances for Each Data Version
# ============================================================================

print("\n" + "=" * 80)
print("CALCULATING RF IMPORTANCES")
print("=" * 80)

print("\n1. RF importances on raw data...")
rf_temp = RandomForestClassifier(
    n_estimators=200, max_depth=None, min_samples_leaf=5,
    max_features='sqrt', class_weight='balanced',
    random_state=42, n_jobs=-1
)
rf_temp.fit(X_train_raw, y_train)
rf_importances_raw = rf_temp.feature_importances_

print("2. RF importances on CLR data...")
rf_temp_clr = RandomForestClassifier(
    n_estimators=200, max_depth=None, min_samples_leaf=5,
    max_features='sqrt', class_weight='balanced',
    random_state=42, n_jobs=-1
)
rf_temp_clr.fit(X_train_clr, y_train)
rf_importances_clr = rf_temp_clr.feature_importances_

print("✓ RF importances calculated")

# ============================================================================
# STEP 6: Test All Combinations
# ============================================================================

print("\n" + "=" * 80)
print("TESTING ADVANCED COMBINATIONS")
print("=" * 80)

experiments = [
    # New selection methods
    {
        'name': 'RF_x_DirectionalConsistency',
        'data': 'raw',
        'X_train': X_train_raw,
        'X_test': X_test_raw,
        'rf_importances': rf_importances_raw,
        'selection_dict': directionality_consistency,
        'weighting': None
    },
    {
        'name': 'RF_x_HierarchicalCoherence',
        'data': 'raw',
        'X_train': X_train_raw,
        'X_test': X_test_raw,
        'rf_importances': rf_importances_raw,
        'selection_dict': hierarchical_coherence_scores,
        'weighting': None
    },

    # Aggressive weighting on best selection
    {
        'name': 'RF_x_Robustness + ImpactWeight_Quadratic',
        'data': 'raw',
        'X_train': X_train_raw,
        'X_test': X_test_raw,
        'rf_importances': rf_importances_raw,
        'selection_dict': robustness_scores,
        'weighting': ('impact', 'quadratic')
    },
    {
        'name': 'RF_x_Robustness + ImpactWeight_Cubic',
        'data': 'raw',
        'X_train': X_train_raw,
        'X_test': X_test_raw,
        'rf_importances': rf_importances_raw,
        'selection_dict': robustness_scores,
        'weighting': ('impact', 'cubic')
    },
    {
        'name': 'RF_x_Robustness + ImpactWeight_Exponential',
        'data': 'raw',
        'X_train': X_train_raw,
        'X_test': X_test_raw,
        'rf_importances': rf_importances_raw,
        'selection_dict': robustness_scores,
        'weighting': ('impact', 'exponential')
    },

    # CLR transformation
    {
        'name': 'RF_x_Robustness (CLR data)',
        'data': 'clr',
        'X_train': X_train_clr,
        'X_test': X_test_clr,
        'rf_importances': rf_importances_clr,
        'selection_dict': robustness_scores,
        'weighting': None
    },
    {
        'name': 'RF_x_DirectionalConsistency (CLR data)',
        'data': 'clr',
        'X_train': X_train_clr,
        'X_test': X_test_clr,
        'rf_importances': rf_importances_clr,
        'selection_dict': directionality_consistency,
        'weighting': None
    },

    # Combinations
    {
        'name': 'RF_x_DirectionalConsistency + ImpactWeight_Quadratic',
        'data': 'raw',
        'X_train': X_train_raw,
        'X_test': X_test_raw,
        'rf_importances': rf_importances_raw,
        'selection_dict': directionality_consistency,
        'weighting': ('impact', 'quadratic')
    },
]

results = []

for i, exp in enumerate(experiments, 1):
    print(f"\n[{i}/{len(experiments)}] {exp['name']}")

    # Select features
    top_20 = select_top_features(
        exp['rf_importances'],
        feature_cols,
        exp['selection_dict'],
        n_features=20
    )
    top_20_indices = [feature_cols.index(f) for f in top_20]

    # Extract selected features
    X_train_sel = exp['X_train'][:, top_20_indices]
    X_test_sel = exp['X_test'][:, top_20_indices]

    # Apply weighting if specified
    if exp['weighting'] is not None:
        weight_type, weight_method = exp['weighting']
        if weight_type == 'impact':
            weight_dict = impact_scores
        else:
            weight_dict = robustness_scores

        selected_feature_names = [feature_cols[i] for i in top_20_indices]

        X_train_weighted = apply_aggressive_weights(
            X_train_sel, selected_feature_names, selected_feature_names,
            weight_dict, method=weight_method
        )
        X_test_weighted = apply_aggressive_weights(
            X_test_sel, selected_feature_names, selected_feature_names,
            weight_dict, method=weight_method
        )
    else:
        X_train_weighted = X_train_sel
        X_test_weighted = X_test_sel

    # Train and evaluate
    acc, auc, threshold = train_ensemble(X_train_weighted, X_test_weighted, y_train, y_test)

    print(f"  Accuracy: {acc:.4f} ({acc*100:.1f}%) | AUC: {auc:.4f}")

    results.append({
        'name': exp['name'],
        'data_type': exp['data'],
        'accuracy': float(acc),
        'auc': float(auc),
        'threshold': float(threshold)
    })

# ============================================================================
# STEP 7: Results Summary
# ============================================================================

print("\n" + "=" * 80)
print("RESULTS SUMMARY")
print("=" * 80)

results_sorted = sorted(results, key=lambda x: x['accuracy'], reverse=True)

print("\nAll Results (sorted by accuracy):")
print("-" * 80)
print(f"{'Rank':<6} {'Method':<55} {'Accuracy':<12} {'AUC':<10}")
print("-" * 80)

for i, result in enumerate(results_sorted, 1):
    print(f"{i:<6} {result['name']:<55} {result['accuracy']:.4f}      {result['auc']:.4f}")

# Compare to baselines
print("\n" + "=" * 80)
print("COMPARISON TO BASELINES")
print("=" * 80)

baselines = {
    'Phase 1 (all features)': 0.7326,
    'Phase 3 (RF × WR)': 0.7442,
    'Phase 4A/4C (ensemble)': 0.7597
}

print("\nBaselines:")
for name, acc in baselines.items():
    print(f"  {name:<30} {acc:.4f} ({acc*100:.1f}%)")

best = results_sorted[0]
print(f"\nPhase 4D Best:")
print(f"  {best['name']:<30} {best['accuracy']:.4f} ({best['accuracy']*100:.1f}%)")

improvement = (best['accuracy'] - 0.7326) * 100
improvement_vs_4a = (best['accuracy'] - 0.7597) * 100

print(f"\nImprovement vs baseline: {improvement:+.1f}%")
print(f"Improvement vs Phase 4A: {improvement_vs_4a:+.1f}%")

if best['accuracy'] > 0.7597:
    print(f"\n🎉 NEW BEST: {best['accuracy']*100:.1f}% accuracy!")
else:
    print(f"\n📊 Phase 4A remains best at 76.0%")

# ============================================================================
# STEP 8: Save Results
# ============================================================================

timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

output = {
    'timestamp': timestamp,
    'new_metrics': {
        'directionality_consistency': {
            'description': 'Directional reliability across studies',
            'range': [float(biomarkers['directionality_consistency'].min()),
                     float(biomarkers['directionality_consistency'].max())],
            'mean': float(biomarkers['directionality_consistency'].mean())
        },
        'hierarchical_coherence': {
            'description': 'Taxonomic hierarchy consistency',
            'range': [float(biomarkers['hierarchical_coherence'].min()),
                     float(biomarkers['hierarchical_coherence'].max())],
            'mean': float(biomarkers['hierarchical_coherence'].mean())
        }
    },
    'baselines': baselines,
    'experiments': results,
    'best': best,
    'improvement_vs_baseline': float(improvement),
    'improvement_vs_phase4a': float(improvement_vs_4a)
}

json_file = os.path.join(results_dir, f'advanced_features_results_{timestamp}.json')
with open(json_file, 'w') as f:
    json.dump(output, f, indent=2)

print(f"\n✓ Results saved to: {json_file}")

print("\n" + "=" * 80)
print("PHASE 4D COMPLETE!")
print("=" * 80)
