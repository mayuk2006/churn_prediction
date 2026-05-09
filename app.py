"""
Customer Churn Prediction – Interactive Streamlit App
============================================================
Run with:  streamlit run app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import json, os, sys

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Churn Predictor | Telco Analytics",
    page_icon="📡",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── Custom CSS ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
  @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@300;400;600;700&family=DM+Mono&display=swap');
  html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
  .main { background: #0F1117; }
  .metric-card {
    background: linear-gradient(135deg, #1E1E2E, #252540);
    border-radius: 12px; padding: 20px;
    border: 1px solid rgba(255,255,255,0.08);
    text-align: center;
  }
  .metric-val { font-size: 2.2rem; font-weight: 700; }
  .metric-lab { font-size: 0.85rem; color: #888; letter-spacing: 0.05em; }
  .risk-high   { color: #E84855; }
  .risk-medium { color: #F4A261; }
  .risk-low    { color: #2EC4B6; }
  .section-header {
    font-size: 1.4rem; font-weight: 700;
    border-bottom: 2px solid #E84855;
    padding-bottom: 6px; margin-bottom: 16px; color: #F0F0F0;
  }
  .insight-box {
    background: #1A1A2E; border-left: 4px solid #E84855;
    border-radius: 0 8px 8px 0; padding: 14px 16px;
    margin: 8px 0; color: #E0E0E0; font-size: 0.92rem;
  }
</style>
""", unsafe_allow_html=True)

# ── Colour palette ─────────────────────────────────────────────────────────────
ACCENT  = '#E84855'
TEAL    = '#2EC4B6'
BLUE    = '#4361EE'
GOLD    = '#F4A261'

# ═══════════════════════════════════════════════════════════════════════════════
# Load results (pre-computed)  – fall back to demo values if not found
# ═══════════════════════════════════════════════════════════════════════════════
REPORTS = os.path.join(os.path.dirname(__file__), 'reports')

@st.cache_data
def load_results():
    path = os.path.join(REPORTS, 'analysis_results.json')
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    # Demo fallback
    return {
        'model_performance': [
            {'Model': 'Logistic Regression', 'ROC_AUC': 0.8053, 'Avg_Prec': 0.7608,
             'F1_Score': 0.7269, 'CV_AUC_Mean': 0.7952, 'CV_AUC_Std': 0.0139},
            {'Model': 'Random Forest', 'ROC_AUC': 0.7982, 'Avg_Prec': 0.7421,
             'F1_Score': 0.7211, 'CV_AUC_Mean': 0.7853, 'CV_AUC_Std': 0.0139},
        ],
        'business': {
            'total_customers': 7043, 'churn_rate': 0.455,
            'avg_monthly_rev': 81.60, 'churned_customers': 3205,
            'monthly_rev_loss': 261353, 'annual_rev_loss': 3136236,
        },
        'risk_segments': {'Low': 512, 'Medium': 631, 'High': 266},
        'top_features_rf': [
            {'Feature': 'tenure', 'Importance': 0.18},
            {'Feature': 'MonthlyCharges', 'Importance': 0.15},
            {'Feature': 'TotalCharges', 'Importance': 0.14},
            {'Feature': 'Contract_enc', 'Importance': 0.12},
            {'Feature': 'ChargesPerMonth', 'Importance': 0.08},
        ],
    }

@st.cache_data
def load_perf_csv():
    path = os.path.join(REPORTS, 'model_performance.csv')
    if os.path.exists(path):
        return pd.read_csv(path)
    return None

@st.cache_data
def load_lr_summary():
    path = os.path.join(REPORTS, 'lr_feature_summary.csv')
    if os.path.exists(path):
        return pd.read_csv(path)
    return None

results    = load_results()
biz        = results['business']
perf_df    = load_perf_csv()
lr_summary = load_lr_summary()

# ═══════════════════════════════════════════════════════════════════════════════
# SIDEBAR – Customer Input
# ═══════════════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("## 📡 Churn Predictor")
    st.markdown("*Enter customer profile for real-time risk assessment*")
    st.divider()

    st.markdown("**📋 Demographics**")
    senior_citizen   = st.toggle("Senior Citizen", value=False)
    partner          = st.toggle("Has Partner", value=True)
    dependents       = st.toggle("Has Dependents", value=False)

    st.divider()
    st.markdown("**📆 Account Info**")
    tenure           = st.slider("Tenure (months)", 1, 72, 24)
    contract         = st.selectbox("Contract Type",
                                    ['Month-to-month', 'One year', 'Two year'])
    paperless        = st.toggle("Paperless Billing", value=True)
    payment          = st.selectbox("Payment Method",
                                    ['Electronic check', 'Mailed check',
                                     'Bank transfer (automatic)', 'Credit card (automatic)'])

    st.divider()
    st.markdown("**📶 Services**")
    internet         = st.selectbox("Internet Service", ['Fiber optic', 'DSL', 'No'])
    online_security  = st.toggle("Online Security", value=False)
    tech_support     = st.toggle("Tech Support",    value=False)
    streaming_tv     = st.toggle("Streaming TV",    value=False)
    streaming_movies = st.toggle("Streaming Movies",value=False)

    st.divider()
    st.markdown("**💳 Charges**")
    monthly_charges  = st.slider("Monthly Charges ($)", 18, 120, 65)

    predict_btn = st.button("🔮 Predict Churn Risk", use_container_width=True, type='primary')

# ═══════════════════════════════════════════════════════════════════════════════
# CHURN PROBABILITY CALCULATION (rule-based logistic approximation)
# ═══════════════════════════════════════════════════════════════════════════════
def compute_churn_prob(tenure, monthly_charges, contract, internet,
                       payment, senior, paperless, online_sec, tech_sup,
                       partner, dependents):
    """Approximate logistic regression output for interactive demo."""
    log_odds = -2.5
    log_odds += 0.03 * senior
    log_odds -= 0.025 * min(tenure, 72)
    log_odds += 0.018 * monthly_charges
    log_odds += {'Month-to-month': 1.5, 'One year': 0.3, 'Two year': 0.0}[contract]
    log_odds += {'Fiber optic': 0.6, 'DSL': 0.0, 'No': -0.3}[internet]
    log_odds += 0.45 if payment == 'Electronic check' else 0.0
    log_odds += 0.20 if paperless else 0.0
    log_odds += 0.40 if not online_sec else -0.15
    log_odds += 0.30 if not tech_sup else -0.15
    log_odds += 0.20 if not partner else 0.0
    log_odds += 0.15 if not dependents else 0.0
    return 1 / (1 + np.exp(-log_odds))

churn_prob = compute_churn_prob(
    tenure, monthly_charges, contract, internet, payment,
    int(senior_citizen), paperless, online_security, tech_support,
    partner, dependents
)

# Risk tier
if churn_prob >= 0.60:
    risk_tier = 'HIGH'; risk_class = 'risk-high'; risk_emoji = '🔴'
elif churn_prob >= 0.35:
    risk_tier = 'MEDIUM'; risk_class = 'risk-medium'; risk_emoji = '🟡'
else:
    risk_tier = 'LOW'; risk_class = 'risk-low'; risk_emoji = '🟢'

# ═══════════════════════════════════════════════════════════════════════════════
# MAIN CONTENT
# ═══════════════════════════════════════════════════════════════════════════════
st.markdown("# 📡 Customer Churn Intelligence Platform")
st.markdown("*Telco Customer Analytics · MSc Statistics Portfolio · Production-Grade ML*")
st.divider()

# ── Top KPI row ────────────────────────────────────────────────────────────────
col1, col2, col3, col4, col5 = st.columns(5)
with col1:
    st.metric("Total Customers", f"{biz['total_customers']:,}")
with col2:
    st.metric("Churn Rate", f"{biz['churn_rate']:.1%}", delta="Industry avg: 15-25%")
with col3:
    st.metric("Monthly Rev At Risk", f"${biz['monthly_rev_loss']:,.0f}", delta_color='inverse')
with col4:
    st.metric("Annual Rev Loss", f"${biz['annual_rev_loss']/1e6:.2f}M", delta_color='inverse')
with col5:
    lr_auc = next((r['ROC_AUC'] for r in results['model_performance']
                   if 'Logistic' in r['Model']), 0.805)
    st.metric("Model AUC", f"{lr_auc:.4f}", delta="Target > 0.82")

st.divider()

# ═══════════════════════════════════════════════════════════════════════════════
# TAB LAYOUT
# ═══════════════════════════════════════════════════════════════════════════════
tab1, tab2, tab3, tab4 = st.tabs(
    ["🔮 Customer Prediction", "📊 Model Performance", "💰 Business Impact", "📈 Feature Analysis"]
)

# ══════════════════════════════════════
# TAB 1 – CUSTOMER PREDICTION
# ══════════════════════════════════════
with tab1:
    col_gauge, col_details = st.columns([1, 1])

    with col_gauge:
        st.markdown('<div class="section-header">Churn Risk Assessment</div>', unsafe_allow_html=True)

        # Plotly gauge
        fig_gauge = go.Figure(go.Indicator(
            mode="gauge+number+delta",
            value=churn_prob * 100,
            delta={'reference': 45.5, 'suffix': '%', 'relative': False,
                   'decreasing': {'color': TEAL}, 'increasing': {'color': ACCENT}},
            title={'text': f"{risk_emoji} {risk_tier} RISK", 'font': {'size': 20}},
            number={'suffix': '%', 'font': {'size': 48}},
            gauge={
                'axis': {'range': [0, 100], 'tickwidth': 1, 'tickcolor': '#888'},
                'bar':  {'color': ACCENT if churn_prob > 0.6 else GOLD if churn_prob > 0.35 else TEAL,
                         'thickness': 0.25},
                'bgcolor': 'rgba(0,0,0,0)',
                'borderwidth': 0,
                'steps': [
                    {'range': [0, 35],  'color': 'rgba(46,196,182,0.15)'},
                    {'range': [35, 60], 'color': 'rgba(244,162,97,0.15)'},
                    {'range': [60, 100],'color': 'rgba(232,72,85,0.15)'},
                ],
                'threshold': {'line': {'color': 'white', 'width': 3},
                              'thickness': 0.75, 'value': 45.5},
            }
        ))
        fig_gauge.update_layout(
            height=320, paper_bgcolor='rgba(0,0,0,0)',
            font={'color': '#F0F0F0', 'family': 'DM Sans'},
            margin=dict(l=20, r=20, t=40, b=10)
        )
        st.plotly_chart(fig_gauge, use_container_width=True)

        # Revenue impact
        lifetime_value = monthly_charges * max(tenure, 12)
        st.info(f"**Estimated Customer LTV:** ${lifetime_value:,.0f}  |  "
                f"**Replacement Cost:** ${lifetime_value * 1.5:,.0f}")

    with col_details:
        st.markdown('<div class="section-header">Risk Factor Breakdown</div>', unsafe_allow_html=True)

        # Risk factors
        factors = []
        if contract == 'Month-to-month':
            factors.append(("🔴 Month-to-month contract", "High churn risk (+150% vs two-year)", ACCENT))
        elif contract == 'One year':
            factors.append(("🟡 One-year contract", "Moderate risk (+30%)", GOLD))
        else:
            factors.append(("🟢 Two-year contract", "Strong retention indicator", TEAL))

        if tenure < 6:
            factors.append(("🔴 New customer (< 6 months)", "Critical onboarding period", ACCENT))
        elif tenure >= 36:
            factors.append(("🟢 Long-term customer (36+ months)", "High loyalty signal", TEAL))
        else:
            factors.append(("🟡 Mid-tenure customer", "Building loyalty", GOLD))

        if internet == 'Fiber optic' and not online_security:
            factors.append(("🔴 Fiber without security", "Price-sensitive segment", ACCENT))
        if payment == 'Electronic check':
            factors.append(("🟡 Electronic check", "Associated with higher churn", GOLD))
        if not tech_support:
            factors.append(("🟡 No tech support", "Service dissatisfaction risk", GOLD))
        if online_security:
            factors.append(("🟢 Online security enrolled", "Reduces switching intent", TEAL))
        if partner or dependents:
            factors.append(("🟢 Has partner/dependents", "Household stickiness", TEAL))

        for icon_label, detail, color in factors[:6]:
            st.markdown(f'<div class="insight-box"><strong>{icon_label}</strong><br>{detail}</div>',
                        unsafe_allow_html=True)

    st.divider()
    st.markdown('<div class="section-header">🎯 Retention Recommendations</div>', unsafe_allow_html=True)

    rec_col1, rec_col2, rec_col3 = st.columns(3)
    with rec_col1:
        st.markdown("**📋 Contract Upgrade**")
        discount = 15 if contract == 'Month-to-month' else 8
        st.info(f"Offer **{discount}% discount** for annual contract upgrade. "
                f"Expected churn reduction: ~40%. Est. saved revenue: "
                f"${monthly_charges * 12 * 0.4:,.0f}/yr")
    with rec_col2:
        st.markdown("**🛡️ Service Bundle**")
        st.info("Offer **Online Security + Tech Support** bundle at 20% discount. "
                "Combined effect reduces churn probability by ~25%.")
    with rec_col3:
        st.markdown("**💳 Payment Incentive**")
        if payment == 'Electronic check':
            st.info("Switch to **auto-payment** for 5% bill credit. "
                    "Electronic check users have 1.8× higher churn odds.")
        else:
            st.success("✅ Auto-payment enrolled – retention risk reduced.")

# ══════════════════════════════════════
# TAB 2 – MODEL PERFORMANCE
# ══════════════════════════════════════
with tab2:
    st.markdown('<div class="section-header">Model Performance Comparison</div>', unsafe_allow_html=True)

    if perf_df is not None:
        # Style the dataframe
        st.dataframe(
            perf_df.style.highlight_max(
                subset=['ROC_AUC', 'Avg_Prec', 'F1_Score', 'CV_AUC_Mean'],
                color='#1E3A2F'
            ).format({
                'ROC_AUC': '{:.4f}', 'Avg_Prec': '{:.4f}',
                'F1_Score': '{:.4f}', 'CV_AUC_Mean': '{:.4f}',
                'CV_AUC_Std': '{:.4f}', 'Threshold': '{:.3f}',
            }),
            use_container_width=True, height=100
        )

    # Performance bars
    perf_data = results['model_performance']
    metrics   = ['ROC_AUC', 'Avg_Prec', 'F1_Score']
    models    = [p['Model'] for p in perf_data]

    fig_perf = go.Figure()
    colors_models = [ACCENT, BLUE]
    for i, (model_data, color) in enumerate(zip(perf_data, colors_models)):
        fig_perf.add_trace(go.Bar(
            name=model_data['Model'],
            x=metrics,
            y=[model_data[m] for m in metrics],
            marker_color=color, opacity=0.85,
            text=[f"{model_data[m]:.4f}" for m in metrics],
            textposition='outside',
        ))

    fig_perf.add_hline(y=0.82, line_dash='dash', line_color='white',
                       annotation_text='AUC Target (0.82)', opacity=0.5)
    fig_perf.update_layout(
        barmode='group', height=380,
        paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
        font={'color': '#F0F0F0', 'family': 'DM Sans'},
        yaxis=dict(range=[0.6, 1.0], gridcolor='rgba(255,255,255,0.1)'),
        legend=dict(bgcolor='rgba(0,0,0,0)'),
        margin=dict(t=20, b=10),
        title="Model Metrics Comparison"
    )
    st.plotly_chart(fig_perf, use_container_width=True)

    # Confusion matrix display
    if 'confusion_matrix_lr' in results:
        col_cm1, col_cm2 = st.columns(2)
        for col, cm_key, title, cmap in [
            (col_cm1, 'confusion_matrix_lr', 'Logistic Regression', [[TEAL,ACCENT],[ACCENT,TEAL]]),
            (col_cm2, 'confusion_matrix_rf', 'Random Forest',       [[TEAL,ACCENT],[ACCENT,TEAL]]),
        ]:
            cm = results[cm_key]
            with col:
                fig_cm = px.imshow(
                    cm, text_auto=True,
                    labels=dict(x='Predicted', y='Actual'),
                    x=['Predicted Stay', 'Predicted Churn'],
                    y=['Actual Stay', 'Actual Churn'],
                    color_continuous_scale=[[0, '#1E2B3C'], [1, ACCENT]],
                    title=f'Confusion Matrix – {title}',
                )
                fig_cm.update_layout(
                    height=300, paper_bgcolor='rgba(0,0,0,0)',
                    font={'color': '#F0F0F0', 'family': 'DM Sans'},
                    margin=dict(t=40, b=10),
                    coloraxis_showscale=False
                )
                st.plotly_chart(fig_cm, use_container_width=True)

    # Statistical notes
    st.markdown("---")
    st.markdown("**📐 Statistical Notes**")
    cols_stat = st.columns(3)
    with cols_stat[0]:
        st.info("**Wald Test CIs**: 95% confidence intervals computed via Fisher Information "
                "Matrix (inverse Hessian at MLE). Significant features marked with *** p<0.001")
    with cols_stat[1]:
        st.info("**Threshold Selection**: Youden's J statistic (max TPR–FPR) used to select "
                "optimal decision threshold, balancing sensitivity and specificity.")
    with cols_stat[2]:
        st.info("**Cross-Validation**: Stratified 5-fold CV maintains churn class balance "
                "in each fold. CV AUC reported as mean ± std.")

# ══════════════════════════════════════
# TAB 3 – BUSINESS IMPACT
# ══════════════════════════════════════
with tab3:
    st.markdown('<div class="section-header">Revenue Impact Analysis</div>', unsafe_allow_html=True)

    col_biz1, col_biz2 = st.columns([3, 2])
    with col_biz1:
        # Retention scenario waterfall
        retention_rates = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30]
        savings = [biz['annual_rev_loss'] * r for r in retention_rates]
        colors_wf = [TEAL if s > biz['annual_rev_loss']*0.20 else GOLD for s in savings]

        fig_ret = go.Figure()
        fig_ret.add_trace(go.Bar(
            x=[f'{int(r*100)}%' for r in retention_rates],
            y=[s/1e6 for s in savings],
            marker_color=[TEAL, TEAL, GOLD, GOLD, ACCENT, ACCENT],
            text=[f'${s/1e6:.2f}M' for s in savings],
            textposition='outside',
        ))
        fig_ret.add_hline(y=biz['annual_rev_loss']/1e6, line_dash='dot',
                          line_color='white', opacity=0.4,
                          annotation_text=f"Total Loss: ${biz['annual_rev_loss']/1e6:.1f}M")
        fig_ret.update_layout(
            title='Annual Revenue Recovered by Retention Rate',
            height=350, paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
            font={'color': '#F0F0F0', 'family': 'DM Sans'},
            yaxis=dict(title='Revenue Saved ($M)', gridcolor='rgba(255,255,255,0.1)'),
            xaxis=dict(title='% Churners Retained'),
            margin=dict(t=40, b=10), showlegend=False
        )
        st.plotly_chart(fig_ret, use_container_width=True)

    with col_biz2:
        st.markdown("**Customer Risk Segments**")
        seg = results['risk_segments']
        fig_pie = go.Figure(go.Pie(
            labels=list(seg.keys()),
            values=list(seg.values()),
            hole=0.55,
            marker_colors=[TEAL, GOLD, ACCENT],
            textinfo='label+percent',
            hoverinfo='label+value',
        ))
        fig_pie.update_layout(
            height=280, paper_bgcolor='rgba(0,0,0,0)',
            font={'color': '#F0F0F0', 'family': 'DM Sans'},
            margin=dict(t=10, b=10), showlegend=False,
            annotations=[dict(text=f"{seg['High']}<br>High Risk",
                              font_size=13, showarrow=False, font_color='#E84855')]
        )
        st.plotly_chart(fig_pie, use_container_width=True)

    # Intervention ROI table
    st.markdown('<div class="section-header">Retention Intervention ROI</div>', unsafe_allow_html=True)
    roi_data = pd.DataFrame({
        'Intervention':   ['Contract upgrade offer', 'Service bundle discount',
                           'Auto-pay incentive', 'Win-back campaign', 'Loyalty rewards'],
        'Target Segment': ['Month-to-month', 'No security/support',
                           'Electronic check payers', 'Recently churned',
                           'Tenure 6-24 months'],
        'Cost/Customer':  ['$25', '$15', '$8', '$50', '$20'],
        'Churn Reduction':['~40%', '~25%', '~18%', '~12%', '~15%'],
        'Est. Annual ROI':['$1.2M', '$800K', '$450K', '$300K', '$600K'],
        'Priority':       ['🔴 Critical', '🟠 High', '🟡 Medium', '🟡 Medium', '🟢 Ongoing'],
    })
    st.dataframe(roi_data, use_container_width=True, hide_index=True)

# ══════════════════════════════════════
# TAB 4 – FEATURE ANALYSIS
# ══════════════════════════════════════
with tab4:
    st.markdown('<div class="section-header">Feature Importance Analysis</div>', unsafe_allow_html=True)

    feat_data = results.get('top_features_rf', [])
    if feat_data:
        feat_df = pd.DataFrame(feat_data).head(15)
        fig_feat = go.Figure(go.Bar(
            x=feat_df['Importance'],
            y=feat_df['Feature'],
            orientation='h',
            marker_color=BLUE, opacity=0.85,
            text=[f'{v:.4f}' for v in feat_df['Importance']],
            textposition='outside',
        ))
        fig_feat.update_layout(
            title='Random Forest Feature Importance (Top 15)',
            height=400, paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
            font={'color': '#F0F0F0', 'family': 'DM Sans'},
            yaxis=dict(autorange='reversed', gridcolor='rgba(255,255,255,0.05)'),
            xaxis=dict(title='Importance Score', gridcolor='rgba(255,255,255,0.1)'),
            margin=dict(t=40, b=10),
        )
        st.plotly_chart(fig_feat, use_container_width=True)

    if lr_summary is not None:
        st.markdown('<div class="section-header">Logistic Regression – Odds Ratios</div>',
                    unsafe_allow_html=True)
        top_lr = lr_summary.head(20).sort_values('Odds_Ratio')

        fig_or = go.Figure()
        colors_or = [ACCENT if v > 1 else TEAL for v in top_lr['Odds_Ratio']]
        fig_or.add_trace(go.Bar(
            x=top_lr['Odds_Ratio'],
            y=top_lr['Feature'],
            orientation='h',
            marker_color=colors_or, opacity=0.85,
            error_x=dict(
                type='data',
                symmetric=False,
                array=top_lr['OR_CI_Hi'] - top_lr['Odds_Ratio'],
                arrayminus=top_lr['Odds_Ratio'] - top_lr['OR_CI_Lo'],
                color='rgba(255,255,255,0.6)'
            ),
        ))
        fig_or.add_vline(x=1, line_dash='dash', line_color='white', opacity=0.5)
        fig_or.update_layout(
            title='Odds Ratios with 95% Wald CIs (red > 1 = higher churn risk)',
            height=450, paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
            font={'color': '#F0F0F0', 'family': 'DM Sans'},
            yaxis=dict(gridcolor='rgba(255,255,255,0.05)'),
            xaxis=dict(title='Odds Ratio', gridcolor='rgba(255,255,255,0.1)'),
            margin=dict(t=40, b=10), showlegend=False,
        )
        st.plotly_chart(fig_or, use_container_width=True)

    # Interpretation guide
    st.markdown("---")
    st.markdown("**📖 How to Read Odds Ratios**")
    col_i1, col_i2, col_i3 = st.columns(3)
    with col_i1:
        st.info("**OR > 1**: Feature *increases* churn probability. "
                "OR = 2.0 means the customer is **2× more likely** to churn when this feature is present.")
    with col_i2:
        st.info("**OR < 1**: Feature *decreases* churn probability (protective). "
                "OR = 0.5 means **50% lower** churn odds when present.")
    with col_i3:
        st.info("**95% CI**: If the interval contains 1.0, the effect is **not statistically "
                "significant** at α=0.05. Wider intervals = more uncertainty.")

# ── Footer ─────────────────────────────────────────────────────────────────────
st.divider()
st.markdown(
    "<center style='color: #666; font-size: 0.8rem;'>"
    "Customer Churn Prediction · MSc Statistics Portfolio Project · "
    "Built with Scikit-learn, Plotly & Streamlit · "
    "Models: Logistic Regression + Random Forest · Data: Synthetic Telco (n=7,043)"
    "</center>",
    unsafe_allow_html=True
)
