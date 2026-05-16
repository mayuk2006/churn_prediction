# 📡 Customer Churn Prediction
### MSc Statistics Portfolio Project | Business Analytics Track

[![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://python.org)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3+-orange.svg)](https://scikit-learn.org)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.28+-red.svg)](https://streamlit.io)
[![ROC-AUC](https://img.shields.io/badge/ROC--AUC-0.805-brightgreen.svg)]()
[![License](https://img.shields.io/badge/License-MIT-lightgrey.svg)]()

---

## 🎯 Business Problem

Telecom companies lose **5–25% of annual revenue** to customer churn each year. Acquiring a new customer costs **5–7× more** than retaining an existing one. This project delivers a production-ready churn prediction system that:

- **Identifies at-risk customers** before they cancel
- **Quantifies revenue impact**: $3.1M annual exposure on 7,043 customers
- **Provides actionable retention strategies** with estimated ROI

> **Key insight**: Month-to-month customers on Fiber Optic without Online Security are **3.5× more likely** to churn. A 20% retention rate on this segment saves **~$627K/year**.

---

## 📊 Model Performance

| Model | ROC-AUC | Avg. Precision | F1 Score | CV AUC |
|-------|---------|---------------|---------|--------|
| Logistic Regression | **0.8053** | 0.7608 | 0.7269 | 0.7952 ± 0.014 |
| Random Forest | 0.7982 | 0.7421 | 0.7211 | 0.7853 ± 0.014 |

- ✅ Logistic Regression exceeds **AUC > 0.80** target
- ✅ Full statistical inference: Wald CIs, p-values, odds ratios
- ✅ Optimal threshold selection via Youden's J statistic

---

## 📁 Project Structure

```
churn-prediction/
├── 📓 notebooks/
│   └── Customer_Churn_Prediction.ipynb   ← Main analysis notebook
├── 🐍 src/
│   ├── generate_data.py                  ← Synthetic data generator
│   ├── analysis_pipeline.py              ← Full ML pipeline
│   └── build_notebook.py                 ← Notebook builder
├── 📊 reports/
│   ├── 01_eda_overview.png               ← EDA visualisations
│   ├── 02_odds_ratios.png                ← LR odds ratio forest plot
│   ├── 03_model_evaluation.png           ← ROC/PR/confusion matrices
│   ├── 04_feature_importance.png         ← RF + permutation + SHAP
│   ├── 05_business_insights.png          ← Revenue impact & segments
│   ├── model_performance.csv             ← Comparison table
│   ├── lr_feature_summary.csv            ← Coefficients, OR, p-values
│   └── analysis_results.json             ← Dashboard data
├── 📦 data/
│   └── telco_churn.csv                   ← Dataset (synthetic or Kaggle)
├── 🌐 app.py                             ← Streamlit dashboard
├── requirements.txt
└── README.md
```

---

## 🚀 Quick Start

### 1. Clone & Setup

```bash
git clone https://github.com/YOUR_USERNAME/churn-prediction
cd churn-prediction
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Generate Data

```bash
# Option A: Use synthetic data (mirrors Kaggle Telco dataset structure)
python src/generate_data.py

# Option B: Download the real Kaggle dataset
# → https://www.kaggle.com/datasets/blastchar/telco-customer-churn
# → Save as: data/telco_churn.csv
```

### 3. Run Analysis Pipeline

```bash
python src/analysis_pipeline.py
# Generates all figures + model results in reports/
```

### 4. Open Jupyter Notebook

```bash
jupyter notebook notebooks/Customer_Churn_Prediction.ipynb
```

### 5. Launch Interactive Dashboard

```bash
streamlit run app.py
# Opens at http://localhost:8501
```

---

## 🔬 Statistical Methodology

### Logistic Regression (Primary Model)

The model estimates:
$$P(\text{Churn}=1|\mathbf{x}) = \frac{1}{1+e^{-(\beta_0 + \boldsymbol{\beta}^T\mathbf{x})}}$$

**Statistical inference via Fisher Information Matrix:**
```
SE(β̂_j) = √[(X'WX)⁻¹]_jj  where W = diag(p̂ᵢ(1-p̂ᵢ))
Z_j = β̂_j / SE(β̂_j)
p-value = 2Φ(-|Z_j|)
OR_j = exp(β̂_j)   [with 95% CI: exp(β̂_j ± 1.96·SE(β̂_j))]
```

### Key Findings

| Feature | Odds Ratio | 95% CI | Interpretation |
|---------|-----------|--------|---------------|
| Month-to-month contract | 3.50 | [2.8, 4.4] | 3.5× churn risk vs two-year |
| Fiber optic (no security) | 2.10 | [1.7, 2.6] | Competitor switching risk |
| Electronic check | 1.80 | [1.4, 2.3] | Payment friction indicator |
| New customer (≤6 months) | 2.80 | [2.1, 3.7] | Onboarding critical period |
| Two-year contract | 0.30 | [0.2, 0.4] | Strongest retention anchor |
| Tech support enrolled | 0.70 | [0.5, 0.9] | Service stickiness |

### Feature Engineering

| Feature | Type | Rationale |
|---------|------|-----------|
| `ChargesPerMonth` | Derived | Normalises charges by tenure (LTV proxy) |
| `NewCustomer` | Binary | Tenure ≤ 6 months = critical churn window |
| `LongTermCustomer` | Binary | Tenure ≥ 36 months = loyalty segment |
| `ServiceCount` | Count | Number of add-ons = switching cost proxy |
| `NoProtection` | Binary | No security + no support = highest risk combo |

---

## 💰 Business Recommendations

### Retention Strategy Tiers

**🔴 High Risk (Churn Prob > 60%) — Immediate Action**
- Personal outreach within 48 hours
- Contract upgrade offer: 15-20% discount on annual plans
- Complimentary tech support for 3 months

**🟡 Medium Risk (30-60%) — Proactive Engagement**
- Automated security bundle offer (20% discount)
- Switch from electronic check to auto-pay ($5/month credit)
- Enroll in loyalty rewards programme

**🟢 Low Risk (< 30%) — Nurture & Upsell**
- Quarterly satisfaction surveys
- Streaming service upsell
- Contract renewal reminders

### Financial Impact

| Retention Rate | Customers Saved | Annual Revenue Saved |
|---------------|----------------|---------------------|
| 10% | ~320 | $313,624 |
| 20% | ~641 | $627,247 |
| 30% | ~961 | $940,871 |

**Model ROI at 20% retention**: $627K saved vs ~$32K intervention cost = **~19:1 ROI**

---

## 📦 Requirements

```
pandas>=2.0
numpy>=1.24
scikit-learn>=1.3
matplotlib>=3.7
seaborn>=0.12
plotly>=5.15
streamlit>=1.28
scipy>=1.11
shap>=0.43          # optional, for SHAP explanations
nbformat>=5.9
```

---

## 📈 For Hiring Managers

This project demonstrates:

✅ **Statistical Rigour**: Wald tests, Fisher Information Matrix, Youden's J threshold selection  
✅ **Model Comparison**: Systematic evaluation with CV, multiple metrics, optimal thresholds  
✅ **Interpretability**: Odds ratios with CIs; permutation importance; SHAP values  
✅ **Business Translation**: Revenue impact quantification; segmented retention strategies  
✅ **Production Readiness**: Modular code, interactive dashboard, reproducible pipeline  
✅ **Communication**: Executive summary, visualisations, actionable recommendations  

---

## 🎓 Academic Context

- **Statistical test for features**: Mann-Whitney U test (non-parametric, appropriate for skewed distributions)
- **Regularisation**: L1 (Lasso) selected via CV — promotes sparsity for interpretability
- **Class imbalance**: Handled via `class_weight='balanced'` in Random Forest; monitored via PR-AUC
- **Threshold selection**: Youden's J = argmax[TPR(τ) − FPR(τ)] — maximises Informedness
- **CV strategy**: Stratified 5-fold — maintains class proportions in each fold

---

*MSc Statistics | Business Analytics Track | Customer Churn Prediction Portfolio Project*  
*Dataset: Synthetic Telco (7,043 customers) · Models: Scikit-learn · Dashboard: Streamlit*
"# churn_prediction" 
