"""
Synthetic Telco Customer Churn Dataset Generator
Mimics the structure and statistical properties of the Kaggle Telco Churn dataset
(https://www.kaggle.com/datasets/blastchar/telco-customer-churn)
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder

np.random.seed(42)

def generate_telco_churn_data(n_customers=7043):
    """
    Generate synthetic telecom customer churn data with realistic
    statistical relationships between features and churn probability.
    """
    n = n_customers

    # ── Demographics ──────────────────────────────────────────────
    gender        = np.random.choice(['Male', 'Female'], n)
    senior_citizen = np.random.binomial(1, 0.16, n)
    partner       = np.random.choice(['Yes', 'No'], n, p=[0.48, 0.52])
    dependents    = np.where(partner == 'Yes',
                             np.random.choice(['Yes', 'No'], n, p=[0.40, 0.60]),
                             np.random.choice(['Yes', 'No'], n, p=[0.10, 0.90]))

    # ── Account info ──────────────────────────────────────────────
    tenure = np.random.gamma(shape=2.5, scale=20, size=n).clip(1, 72).astype(int)
    contract = np.where(
        tenure < 12,
        np.random.choice(['Month-to-month', 'One year', 'Two year'], n, p=[0.80, 0.12, 0.08]),
        np.where(tenure < 36,
                 np.random.choice(['Month-to-month', 'One year', 'Two year'], n, p=[0.55, 0.28, 0.17]),
                 np.random.choice(['Month-to-month', 'One year', 'Two year'], n, p=[0.30, 0.30, 0.40]))
    )

    paperless_billing = np.random.choice(['Yes', 'No'], n, p=[0.59, 0.41])
    payment_method = np.random.choice(
        ['Electronic check', 'Mailed check', 'Bank transfer (automatic)', 'Credit card (automatic)'],
        n, p=[0.34, 0.23, 0.22, 0.21]
    )

    # ── Services ──────────────────────────────────────────────────
    phone_service = np.random.choice(['Yes', 'No'], n, p=[0.90, 0.10])
    multiple_lines = np.where(phone_service == 'No', 'No phone service',
                              np.random.choice(['Yes', 'No'], n, p=[0.42, 0.58]))
    internet_service = np.random.choice(['DSL', 'Fiber optic', 'No'], n, p=[0.34, 0.44, 0.22])

    def service_col(internet_service, prob_yes=0.40):
        return np.where(internet_service == 'No', 'No internet service',
                        np.random.choice(['Yes', 'No'], n, p=[prob_yes, 1-prob_yes]))

    online_security   = service_col(internet_service, 0.28)
    online_backup     = service_col(internet_service, 0.34)
    device_protection = service_col(internet_service, 0.34)
    tech_support      = service_col(internet_service, 0.29)
    streaming_tv      = service_col(internet_service, 0.38)
    streaming_movies  = service_col(internet_service, 0.39)

    # ── Charges (driven by services + tenure) ─────────────────────
    base_charge = np.where(internet_service == 'Fiber optic', 70,
                  np.where(internet_service == 'DSL', 45, 20))
    phone_addon   = np.where(phone_service == 'Yes', np.random.uniform(15, 30, n), 0)
    service_addon = (
        (online_security   == 'Yes').astype(int) * np.random.uniform(4, 8, n) +
        (online_backup     == 'Yes').astype(int) * np.random.uniform(4, 8, n) +
        (device_protection == 'Yes').astype(int) * np.random.uniform(4, 8, n) +
        (tech_support      == 'Yes').astype(int) * np.random.uniform(4, 8, n) +
        (streaming_tv      == 'Yes').astype(int) * np.random.uniform(6, 10, n) +
        (streaming_movies  == 'Yes').astype(int) * np.random.uniform(6, 10, n)
    )
    monthly_charges = (base_charge + phone_addon + service_addon +
                       np.random.normal(0, 3, n)).clip(18, 120).round(2)
    total_charges   = (monthly_charges * tenure * np.random.uniform(0.93, 1.07, n)).round(2)

    # ── Churn probability (logistic model) ────────────────────────
    log_odds = (
        -2.5
        + 0.03  * senior_citizen
        - 0.025 * tenure
        + 0.018 * monthly_charges
        + np.where(contract == 'Month-to-month', 1.5, 0)
        + np.where(contract == 'One year', 0.3, 0)
        + np.where(internet_service == 'Fiber optic', 0.6, 0)
        + np.where(payment_method == 'Electronic check', 0.45, 0)
        + np.where(paperless_billing == 'Yes', 0.20, 0)
        + np.where(online_security == 'No', 0.4, 0)
        + np.where(tech_support == 'No', 0.3, 0)
        + np.where(partner == 'No', 0.2, 0)
        + np.where(dependents == 'No', 0.15, 0)
        + np.random.normal(0, 0.3, n)   # individual-level noise
    )
    churn_prob = 1 / (1 + np.exp(-log_odds))
    churn = np.random.binomial(1, churn_prob).astype(bool)

    # ── Assemble DataFrame ────────────────────────────────────────
    df = pd.DataFrame({
        'customerID':         [f'CUST-{str(i).zfill(5)}' for i in range(n)],
        'gender':             gender,
        'SeniorCitizen':      senior_citizen,
        'Partner':            partner,
        'Dependents':         dependents,
        'tenure':             tenure,
        'PhoneService':       phone_service,
        'MultipleLines':      multiple_lines,
        'InternetService':    internet_service,
        'OnlineSecurity':     online_security,
        'OnlineBackup':       online_backup,
        'DeviceProtection':   device_protection,
        'TechSupport':        tech_support,
        'StreamingTV':        streaming_tv,
        'StreamingMovies':    streaming_movies,
        'Contract':           contract,
        'PaperlessBilling':   paperless_billing,
        'PaymentMethod':      payment_method,
        'MonthlyCharges':     monthly_charges,
        'TotalCharges':       total_charges,
        'Churn':              np.where(churn, 'Yes', 'No'),
    })

    return df


if __name__ == '__main__':
    df = generate_telco_churn_data()
    df.to_csv('/home/claude/churn-prediction/data/telco_churn.csv', index=False)
    print(f"Dataset saved: {df.shape[0]:,} rows × {df.shape[1]} cols")
    print(f"Churn rate: {df['Churn'].eq('Yes').mean():.1%}")
    print(df.head(3).to_string())
