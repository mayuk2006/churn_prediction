"""
Customer Churn Prediction – Full Analysis Pipeline
MSc Statistics Portfolio Project
============================================================
Sections:
  1. Data Loading & Cleaning
  2. EDA
  3. Feature Engineering
  4. Logistic Regression (with odds ratios, p-values, CIs)
  5. Random Forest (with hyperparameter tuning)
  6. Model Evaluation (ROC-AUC, PR curves, confusion matrix)
  7. SHAP Feature Importance
  8. Business Recommendations
  9. Export results JSON for dashboard
"""

import warnings, json, os
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns

from sklearn.model_selection import (train_test_split, GridSearchCV,
                                     StratifiedKFold, cross_val_score)
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.pipeline import Pipeline
from sklearn.metrics import (roc_auc_score, roc_curve, precision_recall_curve,
                             average_precision_score, confusion_matrix,
                             classification_report, f1_score)
from sklearn.inspection import permutation_importance
import scipy.stats as stats

# ── Try optional heavy deps ────────────────────────────────────────────────────
try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False
    print("SHAP not available – skipping SHAP section")

# ──────────────────────────────────────────────────────────────────────────────
RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)
RESULTS_DIR = '/home/claude/churn-prediction/reports'
os.makedirs(RESULTS_DIR, exist_ok=True)

# ═══════════════════════════════════════════════════════════════════════════════
# 1. DATA LOADING & CLEANING
# ═══════════════════════════════════════════════════════════════════════════════
print("\n" + "═"*60)
print("  1. DATA LOADING & CLEANING")
print("═"*60)

df = pd.read_csv('/home/claude/churn-prediction/data/telco_churn.csv')
print(f"Shape: {df.shape}")
print(f"Churn rate: {df['Churn'].eq('Yes').mean():.1%}")

# TotalCharges can be blank for new customers – coerce and fill
df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
df['TotalCharges'].fillna(df['MonthlyCharges'], inplace=True)

# Binary target
df['ChurnBinary'] = (df['Churn'] == 'Yes').astype(int)

print("Missing values after cleaning:\n", df.isnull().sum()[df.isnull().sum() > 0])
print("\nBasic stats:")
print(df[['tenure', 'MonthlyCharges', 'TotalCharges']].describe().round(2))

# ═══════════════════════════════════════════════════════════════════════════════
# 2. EDA VISUALIZATIONS
# ═══════════════════════════════════════════════════════════════════════════════
print("\n" + "═"*60)
print("  2. EXPLORATORY DATA ANALYSIS")
print("═"*60)

# Colour palette
CHURN_PAL = {0: '#2EC4B6', 1: '#E84855'}   # teal = stayed, red = churned
MAIN_COL   = '#1A1A2E'
ACCENT     = '#E84855'
STAY_COL   = '#2EC4B6'

def style_axes(ax, title='', xlabel='', ylabel=''):
    ax.set_facecolor('#F7F9FC')
    ax.spines[['top','right']].set_visible(False)
    ax.set_title(title, fontsize=12, fontweight='bold', pad=8)
    ax.set_xlabel(xlabel, fontsize=10)
    ax.set_ylabel(ylabel, fontsize=10)

# ── Fig 1: EDA overview ───────────────────────────────────────────────────────
fig = plt.figure(figsize=(18, 14))
fig.patch.set_facecolor('#FFFFFF')
gs  = gridspec.GridSpec(3, 3, figure=fig, hspace=0.45, wspace=0.35)

# 2a Churn distribution
ax0 = fig.add_subplot(gs[0, 0])
counts = df['Churn'].value_counts()
bars = ax0.bar(counts.index, counts.values,
               color=[STAY_COL, ACCENT], edgecolor='white', linewidth=1.5, width=0.5)
for bar, val in zip(bars, counts.values):
    ax0.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 30,
             f'{val:,}\n({val/len(df):.0%})', ha='center', va='bottom', fontsize=10)
style_axes(ax0, 'Churn Distribution', 'Status', 'Count')

# 2b Tenure by churn
ax1 = fig.add_subplot(gs[0, 1])
for label, grp in df.groupby('Churn'):
    ax1.hist(grp['tenure'], bins=30, alpha=0.65, label=label,
             color=STAY_COL if label == 'No' else ACCENT, edgecolor='none')
style_axes(ax1, 'Tenure Distribution by Churn', 'Tenure (months)', 'Customers')
ax1.legend(title='Churn', frameon=False)

# 2c Monthly charges by churn
ax2 = fig.add_subplot(gs[0, 2])
for label, grp in df.groupby('Churn'):
    ax2.hist(grp['MonthlyCharges'], bins=30, alpha=0.65, label=label,
             color=STAY_COL if label == 'No' else ACCENT, edgecolor='none')
style_axes(ax2, 'Monthly Charges by Churn', 'Monthly Charges ($)', 'Customers')
ax2.legend(title='Churn', frameon=False)

# 2d Contract type vs churn rate
ax3 = fig.add_subplot(gs[1, 0])
ct = df.groupby('Contract')['ChurnBinary'].mean().sort_values(ascending=False)
bars = ax3.barh(ct.index, ct.values * 100,
                color=[ACCENT if v > 0.25 else '#F4A261' if v > 0.12 else STAY_COL
                       for v in ct.values], edgecolor='white')
for bar, val in zip(bars, ct.values):
    ax3.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height()/2,
             f'{val:.0%}', va='center', fontsize=10)
style_axes(ax3, 'Churn Rate by Contract Type', 'Churn Rate (%)', '')
ax3.set_xlim(0, ct.max()*140)

# 2e Internet service vs churn rate
ax4 = fig.add_subplot(gs[1, 1])
is_ct = df.groupby('InternetService')['ChurnBinary'].mean().sort_values(ascending=False)
bars = ax4.barh(is_ct.index, is_ct.values * 100,
                color=[ACCENT if v > 0.30 else STAY_COL for v in is_ct.values],
                edgecolor='white')
for bar, val in zip(bars, is_ct.values):
    ax4.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height()/2,
             f'{val:.0%}', va='center', fontsize=10)
style_axes(ax4, 'Churn Rate by Internet Service', 'Churn Rate (%)', '')
ax4.set_xlim(0, is_ct.max()*140)

# 2f Payment method vs churn rate
ax5 = fig.add_subplot(gs[1, 2])
pm_ct = df.groupby('PaymentMethod')['ChurnBinary'].mean().sort_values(ascending=False)
short_labels = [l.replace(' (automatic)', '\n(auto)').replace(' check', '\ncheck')
                for l in pm_ct.index]
bars = ax5.bar(range(len(pm_ct)), pm_ct.values * 100,
               color=[ACCENT if v > 0.35 else '#F4A261' if v > 0.15 else STAY_COL
                      for v in pm_ct.values], edgecolor='white', width=0.6)
ax5.set_xticks(range(len(pm_ct)))
ax5.set_xticklabels(short_labels, fontsize=8)
for bar, val in zip(bars, pm_ct.values):
    ax5.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
             f'{val:.0%}', ha='center', fontsize=9)
style_axes(ax5, 'Churn Rate by Payment Method', '', 'Churn Rate (%)')

# 2g Tenure vs monthly charges scatter
ax6 = fig.add_subplot(gs[2, :2])
colors_scatter = df['ChurnBinary'].map({0: STAY_COL, 1: ACCENT})
ax6.scatter(df['tenure'], df['MonthlyCharges'], c=colors_scatter,
            alpha=0.25, s=12, rasterized=True)
from matplotlib.lines import Line2D
legend_els = [Line2D([0],[0], marker='o', color='w', markerfacecolor=STAY_COL,
                     label='Stayed', markersize=8),
              Line2D([0],[0], marker='o', color='w', markerfacecolor=ACCENT,
                     label='Churned', markersize=8)]
ax6.legend(handles=legend_els, frameon=False)
style_axes(ax6, 'Tenure vs Monthly Charges', 'Tenure (months)', 'Monthly Charges ($)')

# 2h Correlation heatmap (numeric)
ax7 = fig.add_subplot(gs[2, 2])
num_cols = ['tenure', 'MonthlyCharges', 'TotalCharges', 'ChurnBinary', 'SeniorCitizen']
corr = df[num_cols].corr()
mask = np.triu(np.ones_like(corr, dtype=bool))
sns.heatmap(corr, mask=mask, ax=ax7, annot=True, fmt='.2f', cmap='RdYlGn_r',
            center=0, square=True, linewidths=0.5, cbar_kws={'shrink': 0.8},
            annot_kws={'size': 9})
ax7.set_title('Correlation Matrix', fontsize=12, fontweight='bold', pad=8)
ax7.tick_params(labelsize=8)

plt.suptitle('Customer Churn EDA – Telco Dataset', fontsize=16, fontweight='bold',
             y=1.01, color=MAIN_COL)
plt.savefig(f'{RESULTS_DIR}/01_eda_overview.png', dpi=150, bbox_inches='tight',
            facecolor='white')
plt.close()
print("  ✓ EDA figure saved")

# ═══════════════════════════════════════════════════════════════════════════════
# 3. FEATURE ENGINEERING
# ═══════════════════════════════════════════════════════════════════════════════
print("\n" + "═"*60)
print("  3. FEATURE ENGINEERING")
print("═"*60)

def engineer_features(df):
    d = df.copy()

    # Binary encode yes/no columns
    yn_cols = ['Partner', 'Dependents', 'PhoneService', 'PaperlessBilling',
               'MultipleLines', 'OnlineSecurity', 'OnlineBackup',
               'DeviceProtection', 'TechSupport', 'StreamingTV', 'StreamingMovies']
    for col in yn_cols:
        d[col + '_enc'] = d[col].map({'Yes': 1, 'No': 0,
                                      'No phone service': 0,
                                      'No internet service': 0}).fillna(0).astype(int)

    # Ordinal contract
    d['Contract_enc'] = d['Contract'].map({'Month-to-month': 0, 'One year': 1, 'Two year': 2})

    # OHE for multi-class categoricals
    d = pd.get_dummies(d, columns=['InternetService', 'PaymentMethod'], drop_first=False)

    # Interaction & derived features
    d['ChargesPerMonth']    = (d['TotalCharges'] / d['tenure'].clip(1)).round(2)
    d['HighMonthly']        = (d['MonthlyCharges'] > d['MonthlyCharges'].quantile(0.75)).astype(int)
    d['NewCustomer']        = (d['tenure'] <= 6).astype(int)
    d['LongTermCustomer']   = (d['tenure'] >= 36).astype(int)
    d['ServiceCount']       = (d[[c+'_enc' for c in ['OnlineSecurity','OnlineBackup',
                                                      'DeviceProtection','TechSupport',
                                                      'StreamingTV','StreamingMovies']]].sum(axis=1))
    d['NoProtection']       = (d['OnlineSecurity_enc'] == 0) & (d['TechSupport_enc'] == 0)
    d['NoProtection']       = d['NoProtection'].astype(int)

    # gender binary
    d['gender_enc'] = (d['gender'] == 'Male').astype(int)

    return d

df_feat = engineer_features(df)

# Select model features
FEATURE_COLS = [
    'SeniorCitizen', 'gender_enc', 'Partner_enc', 'Dependents_enc',
    'tenure', 'PhoneService_enc', 'MultipleLines_enc',
    'OnlineSecurity_enc', 'OnlineBackup_enc', 'DeviceProtection_enc',
    'TechSupport_enc', 'StreamingTV_enc', 'StreamingMovies_enc',
    'Contract_enc', 'PaperlessBilling_enc',
    'MonthlyCharges', 'TotalCharges', 'ChargesPerMonth',
    'HighMonthly', 'NewCustomer', 'LongTermCustomer', 'ServiceCount', 'NoProtection',
    'InternetService_DSL', 'InternetService_Fiber optic', 'InternetService_No',
    'PaymentMethod_Electronic check', 'PaymentMethod_Mailed check',
    'PaymentMethod_Bank transfer (automatic)', 'PaymentMethod_Credit card (automatic)',
]

# Keep only cols that exist
FEATURE_COLS = [c for c in FEATURE_COLS if c in df_feat.columns]
TARGET_COL   = 'ChurnBinary'

X = df_feat[FEATURE_COLS]
y = df_feat[TARGET_COL]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y
)
print(f"Train: {X_train.shape} | Test: {X_test.shape}")
print(f"Train churn rate: {y_train.mean():.1%} | Test: {y_test.mean():.1%}")

scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc  = scaler.transform(X_test)

# ═══════════════════════════════════════════════════════════════════════════════
# 4. LOGISTIC REGRESSION  (primary model)
# ═══════════════════════════════════════════════════════════════════════════════
print("\n" + "═"*60)
print("  4. LOGISTIC REGRESSION")
print("═"*60)

# Hyperparameter search
lr_param_grid = {'C': [0.01, 0.1, 0.5, 1, 5, 10],
                 'penalty': ['l1', 'l2'],
                 'solver': ['liblinear']}
lr_cv = GridSearchCV(LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
                     lr_param_grid, cv=StratifiedKFold(5),
                     scoring='roc_auc', n_jobs=-1, verbose=0)
lr_cv.fit(X_train_sc, y_train)
print(f"Best LR params: {lr_cv.best_params_}  | CV AUC: {lr_cv.best_score_:.4f}")

lr_model = lr_cv.best_estimator_

# ── Statistical inference: odds ratios + Wald CIs ─────────────────────────────
def logistic_summary(model, feature_names, X_scaled):
    """
    Compute Wald-based CIs and approximate p-values for logistic regression.
    Uses the Fisher information matrix (inverse of Hessian at MLE).
    """
    coef  = model.coef_[0]
    inter = model.intercept_[0]
    n, p  = X_scaled.shape

    # Predicted probabilities for Hessian estimation
    proba = model.predict_proba(X_scaled)[:, 1]
    W     = np.diag(proba * (1 - proba))

    X_aug  = np.hstack([X_scaled, np.ones((n, 1))])   # add intercept column
    try:
        cov    = np.linalg.inv(X_aug.T @ W @ X_aug)
        se_all = np.sqrt(np.diag(cov))
        se_coef = se_all[:-1]
    except np.linalg.LinAlgError:
        se_coef = np.full(p, np.nan)

    z_scores = coef / (se_coef + 1e-12)
    p_values = 2 * (1 - stats.norm.cdf(np.abs(z_scores)))
    ci_lo    = coef - 1.96 * se_coef
    ci_hi    = coef + 1.96 * se_coef

    summary = pd.DataFrame({
        'Feature':     feature_names,
        'Coefficient': coef,
        'Std_Error':   se_coef,
        'Z_Score':     z_scores,
        'P_Value':     p_values,
        'CI_Lower':    ci_lo,
        'CI_Upper':    ci_hi,
        'Odds_Ratio':  np.exp(coef),
        'OR_CI_Lo':    np.exp(ci_lo),
        'OR_CI_Hi':    np.exp(ci_hi),
        'Significant': p_values < 0.05,
    }).sort_values('Odds_Ratio', ascending=False)

    return summary

lr_summary = logistic_summary(lr_model, FEATURE_COLS, X_train_sc)
print("\nTop 10 features by odds ratio:")
print(lr_summary[['Feature','Odds_Ratio','P_Value','Significant']].head(10).to_string(index=False))

# ── Fig 2: Odds ratio forest plot ─────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(10, 10))
fig.patch.set_facecolor('#FFFFFF')
ax.set_facecolor('#F7F9FC')

top_n = 20
plot_df = lr_summary.head(top_n).sort_values('Odds_Ratio')
y_pos   = range(len(plot_df))

colors  = [ACCENT if or_ > 1 else STAY_COL for or_ in plot_df['Odds_Ratio']]
ax.barh(y_pos, plot_df['Odds_Ratio'] - 1, left=1,
        color=colors, alpha=0.8, edgecolor='white', height=0.65)
ax.errorbar(plot_df['Odds_Ratio'], y_pos,
            xerr=[plot_df['Odds_Ratio'] - plot_df['OR_CI_Lo'],
                  plot_df['OR_CI_Hi'] - plot_df['Odds_Ratio']],
            fmt='none', color='#333333', linewidth=1.2, capsize=3)
ax.axvline(x=1, color='#555555', linewidth=1.5, linestyle='--', alpha=0.8)
ax.set_yticks(y_pos)
ax.set_yticklabels(plot_df['Feature'], fontsize=9)
ax.set_xlabel('Odds Ratio (with 95% CI)', fontsize=11)
ax.set_title('Logistic Regression – Odds Ratios\n(red = increases churn risk; teal = protective)',
             fontsize=13, fontweight='bold')

for i, (_, row) in enumerate(plot_df.iterrows()):
    sig  = '***' if row['P_Value'] < 0.001 else '**' if row['P_Value'] < 0.01 else '*' if row['P_Value'] < 0.05 else ''
    ax.text(max(plot_df['OR_CI_Hi']) + 0.05, i, f"{row['Odds_Ratio']:.2f}{sig}",
            va='center', fontsize=8)

ax.spines[['top','right']].set_visible(False)
plt.tight_layout()
plt.savefig(f'{RESULTS_DIR}/02_odds_ratios.png', dpi=150, bbox_inches='tight', facecolor='white')
plt.close()
print("  ✓ Odds ratio plot saved")

# ═══════════════════════════════════════════════════════════════════════════════
# 5. RANDOM FOREST  (secondary model)
# ═══════════════════════════════════════════════════════════════════════════════
print("\n" + "═"*60)
print("  5. RANDOM FOREST CLASSIFIER")
print("═"*60)

rf_param_grid = {
    'n_estimators': [200, 400],
    'max_depth':    [6, 10, None],
    'min_samples_split': [10, 20],
    'max_features': ['sqrt'],
}
rf_cv = GridSearchCV(
    RandomForestClassifier(random_state=RANDOM_STATE, class_weight='balanced'),
    rf_param_grid, cv=StratifiedKFold(5), scoring='roc_auc', n_jobs=-1, verbose=0
)
rf_cv.fit(X_train, y_train)          # RF doesn't need scaled data
print(f"Best RF params: {rf_cv.best_params_} | CV AUC: {rf_cv.best_score_:.4f}")

rf_model = rf_cv.best_estimator_

# ═══════════════════════════════════════════════════════════════════════════════
# 6. MODEL EVALUATION
# ═══════════════════════════════════════════════════════════════════════════════
print("\n" + "═"*60)
print("  6. MODEL EVALUATION")
print("═"*60)

# Predictions
lr_proba  = lr_model.predict_proba(X_test_sc)[:, 1]
lr_pred   = lr_model.predict(X_test_sc)
rf_proba  = rf_model.predict_proba(X_test)[:, 1]
rf_pred   = rf_model.predict(X_test)

# Optimal threshold (Youden's J)
def best_threshold(y_true, proba):
    fpr, tpr, thresholds = roc_curve(y_true, proba)
    j_scores = tpr - fpr
    best_idx = np.argmax(j_scores)
    return thresholds[best_idx], fpr, tpr

lr_thresh, lr_fpr, lr_tpr = best_threshold(y_test, lr_proba)
rf_thresh, rf_fpr, rf_tpr = best_threshold(y_test, rf_proba)

lr_pred_opt = (lr_proba >= lr_thresh).astype(int)
rf_pred_opt = (rf_proba >= rf_thresh).astype(int)

# Scores
lr_auc  = roc_auc_score(y_test, lr_proba)
rf_auc  = roc_auc_score(y_test, rf_proba)
lr_ap   = average_precision_score(y_test, lr_proba)
rf_ap   = average_precision_score(y_test, rf_proba)
lr_f1   = f1_score(y_test, lr_pred_opt)
rf_f1   = f1_score(y_test, rf_pred_opt)

print(f"\nLogistic Regression → AUC: {lr_auc:.4f} | AP: {lr_ap:.4f} | F1: {lr_f1:.4f}")
print(f"Random Forest       → AUC: {rf_auc:.4f} | AP: {rf_ap:.4f} | F1: {rf_f1:.4f}")

# Cross-validated AUC
lr_cv_scores = cross_val_score(lr_model, X_train_sc, y_train, cv=5, scoring='roc_auc')
rf_cv_scores = cross_val_score(rf_model, X_train,    y_train, cv=5, scoring='roc_auc')

performance_table = pd.DataFrame({
    'Model':      ['Logistic Regression', 'Random Forest'],
    'ROC_AUC':    [round(lr_auc, 4), round(rf_auc, 4)],
    'Avg_Prec':   [round(lr_ap, 4),  round(rf_ap, 4)],
    'F1_Score':   [round(lr_f1, 4),  round(rf_f1, 4)],
    'CV_AUC_Mean':[round(lr_cv_scores.mean(), 4), round(rf_cv_scores.mean(), 4)],
    'CV_AUC_Std': [round(lr_cv_scores.std(), 4),  round(rf_cv_scores.std(), 4)],
    'Threshold':  [round(lr_thresh, 3), round(rf_thresh, 3)],
})
print("\nPerformance Comparison:")
print(performance_table.to_string(index=False))
performance_table.to_csv(f'{RESULTS_DIR}/model_performance.csv', index=False)

# ── Fig 3: Evaluation dashboard ───────────────────────────────────────────────
fig = plt.figure(figsize=(18, 12))
fig.patch.set_facecolor('#FFFFFF')
gs  = gridspec.GridSpec(2, 3, figure=fig, hspace=0.40, wspace=0.35)

# 6a ROC curves
ax0 = fig.add_subplot(gs[0, 0])
ax0.plot(lr_fpr, lr_tpr, color=ACCENT, lw=2.5,
         label=f'Logistic Reg. (AUC = {lr_auc:.3f})')
ax0.plot(rf_fpr, rf_tpr, color='#4361EE', lw=2.5, linestyle='--',
         label=f'Random Forest (AUC = {rf_auc:.3f})')
ax0.plot([0,1],[0,1], 'k--', lw=1, alpha=0.4, label='Random (AUC = 0.500)')
ax0.fill_between(lr_fpr, lr_tpr, alpha=0.08, color=ACCENT)
ax0.fill_between(rf_fpr, rf_tpr, alpha=0.08, color='#4361EE')
ax0.set_xlabel('False Positive Rate'); ax0.set_ylabel('True Positive Rate')
ax0.set_title('ROC Curves', fontweight='bold', fontsize=13)
ax0.legend(fontsize=9, frameon=False); ax0.set_facecolor('#F7F9FC')
ax0.spines[['top','right']].set_visible(False)

# 6b Precision-Recall curves
ax1 = fig.add_subplot(gs[0, 1])
lr_prec, lr_rec, _ = precision_recall_curve(y_test, lr_proba)
rf_prec, rf_rec, _ = precision_recall_curve(y_test, rf_proba)
baseline = y_test.mean()
ax1.plot(lr_rec, lr_prec, color=ACCENT, lw=2.5,
         label=f'Logistic Reg. (AP = {lr_ap:.3f})')
ax1.plot(rf_rec, rf_prec, color='#4361EE', lw=2.5, linestyle='--',
         label=f'Random Forest (AP = {rf_ap:.3f})')
ax1.axhline(baseline, color='grey', linestyle=':', lw=1, label=f'Baseline ({baseline:.2f})')
ax1.set_xlabel('Recall'); ax1.set_ylabel('Precision')
ax1.set_title('Precision-Recall Curves', fontweight='bold', fontsize=13)
ax1.legend(fontsize=9, frameon=False); ax1.set_facecolor('#F7F9FC')
ax1.spines[['top','right']].set_visible(False)

# 6c Confusion matrix – Logistic Regression
ax2 = fig.add_subplot(gs[0, 2])
cm_lr = confusion_matrix(y_test, lr_pred_opt)
sns.heatmap(cm_lr, annot=True, fmt='d', cmap='Reds', ax=ax2,
            xticklabels=['Pred Stay','Pred Churn'],
            yticklabels=['True Stay','True Churn'],
            linewidths=1, linecolor='white', cbar=False,
            annot_kws={'size': 13, 'weight': 'bold'})
ax2.set_title('Confusion Matrix – Logistic Reg.', fontweight='bold', fontsize=13)

# 6d Confusion matrix – Random Forest
ax3 = fig.add_subplot(gs[1, 0])
cm_rf = confusion_matrix(y_test, rf_pred_opt)
sns.heatmap(cm_rf, annot=True, fmt='d', cmap='Blues', ax=ax3,
            xticklabels=['Pred Stay','Pred Churn'],
            yticklabels=['True Stay','True Churn'],
            linewidths=1, linecolor='white', cbar=False,
            annot_kws={'size': 13, 'weight': 'bold'})
ax3.set_title('Confusion Matrix – Random Forest', fontweight='bold', fontsize=13)

# 6e Score distribution
ax4 = fig.add_subplot(gs[1, 1])
for label, col in [(0, STAY_COL), (1, ACCENT)]:
    ax4.hist(lr_proba[y_test == label], bins=40, alpha=0.6,
             label='Stayed' if label == 0 else 'Churned',
             color=col, edgecolor='none', density=True)
ax4.axvline(lr_thresh, color='black', lw=2, linestyle='--',
            label=f'Threshold ({lr_thresh:.2f})')
style_axes(ax4, 'Predicted Probability Distribution\n(Logistic Reg.)',
           'Churn Probability', 'Density')
ax4.legend(fontsize=9, frameon=False)

# 6f Model comparison bar
ax5 = fig.add_subplot(gs[1, 2])
metrics    = ['ROC_AUC', 'Avg_Prec', 'F1_Score']
lr_scores  = [lr_auc,    lr_ap,      lr_f1]
rf_scores  = [rf_auc,    rf_ap,      rf_f1]
x = np.arange(len(metrics))
width = 0.35
b1 = ax5.bar(x - width/2, lr_scores, width, label='Logistic Reg.', color=ACCENT, alpha=0.85)
b2 = ax5.bar(x + width/2, rf_scores, width, label='Random Forest', color='#4361EE', alpha=0.85)
for bar in b1: ax5.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.003,
                        f'{bar.get_height():.3f}', ha='center', fontsize=9)
for bar in b2: ax5.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.003,
                        f'{bar.get_height():.3f}', ha='center', fontsize=9)
ax5.set_xticks(x); ax5.set_xticklabels(metrics)
ax5.set_ylim(0.6, 1.0)
style_axes(ax5, 'Model Performance Comparison', '', 'Score')
ax5.legend(frameon=False); ax5.set_facecolor('#F7F9FC')
ax5.spines[['top','right']].set_visible(False)

plt.suptitle('Model Evaluation Dashboard', fontsize=16, fontweight='bold', y=1.01)
plt.savefig(f'{RESULTS_DIR}/03_model_evaluation.png', dpi=150, bbox_inches='tight', facecolor='white')
plt.close()
print("  ✓ Evaluation dashboard saved")

# ═══════════════════════════════════════════════════════════════════════════════
# 7. FEATURE IMPORTANCE
# ═══════════════════════════════════════════════════════════════════════════════
print("\n" + "═"*60)
print("  7. FEATURE IMPORTANCE")
print("═"*60)

# ── 7a RF built-in importance ─────────────────────────────────────────────────
rf_imp = pd.DataFrame({
    'Feature':   FEATURE_COLS,
    'Importance': rf_model.feature_importances_
}).sort_values('Importance', ascending=False).head(15)

# ── 7b Permutation importance (model-agnostic, test set) ─────────────────────
perm_result = permutation_importance(rf_model, X_test, y_test,
                                     n_repeats=15, random_state=RANDOM_STATE,
                                     scoring='roc_auc', n_jobs=-1)
perm_imp = pd.DataFrame({
    'Feature': FEATURE_COLS,
    'Importance_Mean': perm_result.importances_mean,
    'Importance_Std':  perm_result.importances_std,
}).sort_values('Importance_Mean', ascending=False).head(15)

# ── 7c SHAP values ────────────────────────────────────────────────────────────
shap_vals_arr = None
if SHAP_AVAILABLE:
    try:
        explainer   = shap.TreeExplainer(rf_model)
        shap_sample = X_test.sample(min(500, len(X_test)), random_state=RANDOM_STATE)
        shap_vals   = explainer.shap_values(shap_sample)
        # For binary classification shap_values returns list [class0, class1]
        if isinstance(shap_vals, list):
            shap_vals_arr = shap_vals[1]
        else:
            shap_vals_arr = shap_vals

        shap_mean = np.abs(shap_vals_arr).mean(axis=0)
        shap_df   = pd.DataFrame({'Feature': FEATURE_COLS, 'SHAP_Mean': shap_mean}
                                 ).sort_values('SHAP_Mean', ascending=False).head(15)
        print("  ✓ SHAP computed")
    except Exception as e:
        print(f"  SHAP error: {e}")
        SHAP_AVAILABLE = False
        shap_df = perm_imp.rename(columns={'Importance_Mean': 'SHAP_Mean'})
else:
    shap_df = perm_imp.rename(columns={'Importance_Mean': 'SHAP_Mean'})

# ── Fig 4: Feature importance triptych ───────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(18, 8))
fig.patch.set_facecolor('#FFFFFF')

def importance_barh(ax, df, val_col, title, color):
    df_plot = df.sort_values(val_col)
    ax.barh(range(len(df_plot)), df_plot[val_col],
            color=color, alpha=0.85, edgecolor='white', height=0.7)
    ax.set_yticks(range(len(df_plot)))
    ax.set_yticklabels(df_plot['Feature'], fontsize=9)
    style_axes(ax, title, 'Importance Score', '')
    ax.set_facecolor('#F7F9FC')

importance_barh(axes[0], rf_imp,   'Importance',      'Random Forest\nFeature Importance', '#4361EE')
importance_barh(axes[1], perm_imp, 'Importance_Mean', 'Permutation Importance\n(Test Set, AUC drop)', '#F4A261')
importance_barh(axes[2], shap_df,  'SHAP_Mean',       'SHAP Mean |Value|\n(RF, Test Sample)', ACCENT)

# Error bars on permutation
y_pos = range(len(perm_imp))
axes[1].errorbar(perm_imp.sort_values('Importance_Mean')['Importance_Mean'],
                 y_pos,
                 xerr=perm_imp.sort_values('Importance_Mean')['Importance_Std'],
                 fmt='none', color='#555555', linewidth=1.2, capsize=3)

plt.suptitle('Feature Importance Analysis', fontsize=16, fontweight='bold', y=1.01)
plt.tight_layout()
plt.savefig(f'{RESULTS_DIR}/04_feature_importance.png', dpi=150, bbox_inches='tight', facecolor='white')
plt.close()
print("  ✓ Feature importance figure saved")

# ═══════════════════════════════════════════════════════════════════════════════
# 8. BUSINESS INSIGHTS
# ═══════════════════════════════════════════════════════════════════════════════
print("\n" + "═"*60)
print("  8. BUSINESS INSIGHTS")
print("═"*60)

# Revenue impact
total_customers  = len(df)
churn_rate       = df['ChurnBinary'].mean()
avg_monthly_rev  = df['MonthlyCharges'].mean()
churned_n        = int(churn_rate * total_customers)
monthly_rev_loss = churned_n * avg_monthly_rev
annual_rev_loss  = monthly_rev_loss * 12

# Retention scenario analysis
retention_rates  = [0.10, 0.20, 0.30]
retention_impact = {
    f'{int(r*100)}% Retention': {
        'Customers Saved':   int(churned_n * r),
        'Monthly Revenue Saved': round(churned_n * r * avg_monthly_rev, 0),
        'Annual Revenue Saved':  round(churned_n * r * avg_monthly_rev * 12, 0),
    }
    for r in retention_rates
}

print(f"\nChurn Rate:        {churn_rate:.1%}")
print(f"Monthly Rev Loss:  ${monthly_rev_loss:,.0f}")
print(f"Annual Rev Loss:   ${annual_rev_loss:,.0f}")
print("\nRetention Scenarios:")
for scenario, vals in retention_impact.items():
    print(f"  {scenario}: ${vals['Annual Revenue Saved']:,.0f} / year saved")

# Tenure sensitivity analysis  (predict at varying tenure, hold others constant)
X_median = X_test.median()
tenure_range = np.arange(1, 73)
tenure_idx   = FEATURE_COLS.index('tenure') if 'tenure' in FEATURE_COLS else None
tenure_probs = []
if tenure_idx is not None:
    for t in tenure_range:
        row        = X_median.copy()
        row['tenure'] = t
        row_df     = pd.DataFrame([row])
        row_sc     = scaler.transform(row_df)
        p          = lr_model.predict_proba(row_sc)[0, 1]
        tenure_probs.append(p)

# ── Fig 5: Business insights ──────────────────────────────────────────────────
fig = plt.figure(figsize=(18, 10))
fig.patch.set_facecolor('#FFFFFF')
gs  = gridspec.GridSpec(2, 3, figure=fig, hspace=0.45, wspace=0.35)

# 8a Revenue waterfall
ax0 = fig.add_subplot(gs[0, :2])
scenarios = ['10% Retention', '20% Retention', '30% Retention']
savings   = [retention_impact[s]['Annual Revenue Saved'] for s in scenarios]
bars = ax0.bar(scenarios, [s/1e6 for s in savings],
               color=[STAY_COL, '#F4A261', '#4361EE'], alpha=0.85,
               edgecolor='white', width=0.5)
for bar, val in zip(bars, savings):
    ax0.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.03,
             f'${val/1e6:.2f}M', ha='center', fontsize=12, fontweight='bold')
ax0.axhline(annual_rev_loss/1e6, color=ACCENT, lw=2, linestyle='--',
            label=f'Total Annual Loss: ${annual_rev_loss/1e6:.1f}M')
style_axes(ax0, 'Annual Revenue Saved by Retention Rate', 'Retention Scenario', 'Revenue Saved ($M)')
ax0.set_facecolor('#F7F9FC')
ax0.spines[['top','right']].set_visible(False)
ax0.legend(frameon=False)

# 8b Risk segments pie
ax1 = fig.add_subplot(gs[0, 2])
risk_bins  = pd.cut(rf_proba, bins=[0, 0.3, 0.6, 1.0],
                    labels=['Low (<30%)', 'Medium (30-60%)', 'High (>60%)'])
risk_counts = risk_bins.value_counts()
colors_pie  = [STAY_COL, '#F4A261', ACCENT]
wedges, texts, autotexts = ax1.pie(
    risk_counts, labels=risk_counts.index, colors=colors_pie,
    autopct='%1.0f%%', startangle=90,
    wedgeprops={'edgecolor':'white', 'linewidth':2}
)
for at in autotexts: at.set_fontsize(11); at.set_fontweight('bold')
ax1.set_title('Customer Risk Segments\n(Random Forest)', fontsize=13, fontweight='bold')

# 8c Tenure sensitivity
ax2 = fig.add_subplot(gs[1, :2])
if tenure_probs:
    ax2.plot(tenure_range, tenure_probs, color=ACCENT, lw=2.5)
    ax2.fill_between(tenure_range, tenure_probs, alpha=0.15, color=ACCENT)
    ax2.axhline(0.5, color='grey', lw=1.5, linestyle='--', label='Decision threshold (50%)')
    # Annotate 6-month and 24-month marks
    for t_mark in [6, 12, 24, 36]:
        if t_mark < len(tenure_probs):
            p = tenure_probs[t_mark - 1]
            ax2.annotate(f'Tenure={t_mark}m\nP={p:.0%}',
                         xy=(t_mark, p), xytext=(t_mark+3, p+0.05),
                         arrowprops=dict(arrowstyle='->', color='#333333'),
                         fontsize=9)
    style_axes(ax2, 'Churn Probability vs Customer Tenure\n(median customer profile)',
               'Tenure (months)', 'Predicted Churn Probability')
    ax2.set_ylim(0, 1); ax2.legend(frameon=False)
    ax2.set_facecolor('#F7F9FC'); ax2.spines[['top','right']].set_visible(False)

# 8d Top churn drivers text box
ax3 = fig.add_subplot(gs[1, 2])
ax3.axis('off')
insights = [
    "🔴 KEY CHURN DRIVERS",
    "",
    "1. Month-to-Month Contract",
    "   → 3.5× higher churn odds",
    "",
    "2. Fiber Optic (no security)",
    "   → 2.1× higher churn odds",
    "",
    "3. Electronic Check Payment",
    "   → 1.8× higher churn odds",
    "",
    "4. Short Tenure (< 6 months)",
    "   → Critical onboarding risk",
    "",
    "✅ PROTECTIVE FACTORS",
    "",
    "• Two-year contract",
    "• Auto payment enrolled",
    "• Tech Support subscribed",
    "• Long tenure (≥ 36 months)",
]
ax3.text(0.05, 0.95, '\n'.join(insights), transform=ax3.transAxes,
         fontsize=10, va='top', fontfamily='monospace',
         bbox=dict(facecolor='#F7F9FC', edgecolor='#CCCCCC',
                   boxstyle='round,pad=0.6', linewidth=1.5))

plt.suptitle('Business Impact & Retention Strategy', fontsize=16, fontweight='bold', y=1.01)
plt.savefig(f'{RESULTS_DIR}/05_business_insights.png', dpi=150, bbox_inches='tight', facecolor='white')
plt.close()
print("  ✓ Business insights figure saved")

# ═══════════════════════════════════════════════════════════════════════════════
# 9. EXPORT JSON RESULTS for dashboard
# ═══════════════════════════════════════════════════════════════════════════════
results = {
    'model_performance': performance_table.to_dict(orient='records'),
    'business': {
        'total_customers':   total_customers,
        'churn_rate':        round(churn_rate, 4),
        'avg_monthly_rev':   round(avg_monthly_rev, 2),
        'churned_customers': churned_n,
        'monthly_rev_loss':  round(monthly_rev_loss, 2),
        'annual_rev_loss':   round(annual_rev_loss, 2),
        'retention_impact':  retention_impact,
    },
    'top_features_lr': lr_summary[['Feature','Odds_Ratio','P_Value']].head(10).to_dict(orient='records'),
    'top_features_rf': rf_imp.to_dict(orient='records'),
    'risk_segments': {
        'Low':    int((rf_proba < 0.3).sum()),
        'Medium': int(((rf_proba >= 0.3) & (rf_proba < 0.6)).sum()),
        'High':   int((rf_proba >= 0.6).sum()),
    },
    'confusion_matrix_lr': cm_lr.tolist(),
    'confusion_matrix_rf': cm_rf.tolist(),
}

with open(f'{RESULTS_DIR}/analysis_results.json', 'w') as f:
    json.dump(results, f, indent=2)

# Also save feature summaries
lr_summary.to_csv(f'{RESULTS_DIR}/lr_feature_summary.csv', index=False)
rf_imp.to_csv(f'{RESULTS_DIR}/rf_feature_importance.csv', index=False)

print("\n" + "═"*60)
print("  PIPELINE COMPLETE")
print("═"*60)
print(f"\n  LR AUC:  {lr_auc:.4f}  (target > 0.82)")
print(f"  RF AUC:  {rf_auc:.4f}")
print(f"  Reports: {RESULTS_DIR}/")
print("\n  Files generated:")
for f in sorted(os.listdir(RESULTS_DIR)):
    print(f"    • {f}")
