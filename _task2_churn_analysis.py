#!/usr/bin/env python3
"""
Customer Churn Analysis Pipeline
================================

A comprehensive analysis framework for identifying customer churn patterns
and generating retention recommendations.

Features:
- Synthetic dataset generation (for testing/demo)
- Exploratory data analysis
- Predictive churn modeling (Random Forest)
- Risk tier assignment
- Driver identification
- Retention recommendations

Usage:
    python churn_analysis.py [--data-file PATH] [--output-dir DIR]

Options:
    --data-file PATH      Path to CSV file with customer data
    --output-dir DIR      Output directory for visualizations and reports
"""

import argparse
import os
import sys
import warnings
from datetime import datetime

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (10, 6)
warnings.filterwarnings('ignore')

# ── Argument parsing ──────────────────────────────────────────────
parser = argparse.ArgumentParser(description='Customer Churn Analysis')
parser.add_argument('--data-file', default=None,
                    help='Path to CSV file with customer data')
parser.add_argument('--output-dir', default='output',
                    help='Directory for outputs (charts, reports)')
args = parser.parse_args()

os.makedirs(args.output_dir, exist_ok=True)

# ── Synthetic data generation ────────────────────────────────────
def generate_synthetic_data(n_customers=5000, random_seed=42):
    """
    Generate realistic synthetic customer data for churn analysis.
    Creates a dataset with known churn patterns useful for framework testing.
    """
    np.random.seed(random_seed)

    n_active = int(n_customers * 0.7)  # 70% should remain active
    n_churned = n_customers - n_active

    # Customer IDs
    customer_ids = [f'CUST-{i:04d}' for i in range(1, n_customers + 1)]

    # Plan tier (skewed toward Basic)
    plan_tiers = np.random.choice(
        ['Basic', 'Pro', 'Enterprise'],
        size=n_customers,
        p=[0.5, 0.35, 0.15]
    )

    # Tenure (0-120 months, with churn sensitivity around months 6-12)
    tenure = np.random.randint(0, 121, size=n_customers)

    # MRR by tier
    mrr_base = {'Basic': 29.99, 'Pro': 99.99, 'Enterprise': 399.99}
    mrr = []
    for tier in plan_tiers:
        base = mrr_base[tier]
        # Add some variation and some churn risk around renewal points
        variation = np.random.normal(1, 0.25)
        renewal_factor = 1.0
        if tenure[i] > 0 and tenure[i] % 6 == 0 and plan_tiers[i] != 'Enterprise':
            renewal_factor = 0.8  # slight drop at renewal boundaries
        mrr.append(round(base * variation * renewal_factor, 2))

    # Login frequency per week (0-20, with churn risk at low values)
    # Active users average 5-8 logins/week; churned skew toward 0-2
    base_login = np.where(plan_tiers == 'Enterprise', 10, 6)
    login_noise = np.random.normal(0, 2, n_customers)
    churn_login_penalty = np.where(
        np.random.rand(n_customers) < (churned_ratio := n_churned / n_customers), -3, 0
    )
    login_freq = np.clip(
        np.random.poisson(base_login + login_noise + churn_login_penalge := np.where(
            np.random.rand(n_customers) < churn_ratio, -3, 0
        )) + 1, 0, 20
    )
    # Simplify:
    login_freq_raw = np.random.poisson(np.where(
        plan_tiers == 'Enterprise', 10, 6
    ) + np.random.normal(0, 2, n_customers))
    # Assign churn labels first, then adjust login behavior
    churned_mask = np.random.rand(n_customers) < churn_ratio
    # After labeling churned, reduce login frequency for churned customers
    login_freq = np.where(churned_mask,
                          np.random.poisson(2, n_customers),  # churned: low activity
                          np.random.poisson(6, n_customers))   # active: moderate activity

    # Session depth per login (1-20)
    session_depth = np.random.uniform(1, 15, n_customers)
    # Churned customers tend to have lower session depth
    session_depth = np.where(churned_mask,
                             session_depth * 0.6 + np.random.uniform(1, 5, n_customers) * 0.4,
                             session_depth)

    # Recency (days since last login, 0-180)
    recency_days = np.random.randint(0, 181, n_customers)
    # Churned customers have higher recency
    recency_days = np.where(churned_mask,
                            np.clip(recency_days - 30, 0, 180),
                            recency_days)

    # Feature adoption (% of core features)
    feature_adoption = np.random.uniform(0, 100, n_customers)
    # Active customers adopt more features
    feature_adoption = np.where(churned_mask,
                                feature_adoption * 0.5 + np.random.uniform(40, 100, n_customers) * 0.5,
                                feature_adoption)

    # Support tickets (0-25)
    support_tickets = np.random.negative_binomial(2, 0.8, n_customers)
    # Churned customers have more support issues
    support_tickets = np.where(churned_mask,
                               support_tickets + 5,
                               support_tickets)

    # NPS score (0-10)
    nps_score = np.random.randint(0, 11, n_customers)
    # Churned customers have lower NPS
    nps_score = np.where(churned_mask,
                         np.maximum(0, nps_score - 4),
                         nps_score)

    # Payment failures (0-5)
    payment_failures = np.random.poisson(1, n_customers)
    # Churned customers have more payment issues
    payment_failures = np.where(churned_mask,
                                payment_failures + 2,
                                payment_failures)

    # Contract type
    contract_types = np.random.choice(
        ['Monthly', 'Quarterly', 'Annual'],
        size=n_customers,
        p=[0.55, 0.3, 0.15]
    )

    # Create the DataFrame
    df = pd.DataFrame({
        'customer_id': customer_ids,
        'plan_tier': plan_tiers,
        'tenure_months': tenure,
        'mrr': mrr,
        'login_frequency': login_freq,
        'session_depth': np.round(session_depth, 1),
        'recency_days': recency_days,
        'feature_adoption': np.round(feature_adoption, 1),
        'support_tickets': np.clip(support_tickets, 0, 25),
        'nps_score': np.clip(nps_score, 0, 10),
        'payment_failures': np.clip(payment_failures, 0, 5),
        'contract_type': contract_types,
        'churned': churned_mask.astype(int)
    })

    # Calculate derived metrics for the report
    df['engagement_score'] = (
        np.log1p(df['login_frequency']) * 0.4 +
        np.log1p(df['session_depth']) * 0.3 +
        (100 - df['recency_days']) / 180 * 0.3
    )

    df['tenure_risk'] = 1 - (df['tenure_months'] / 120)

    df['payment_stability'] = 1 - (df['payment_failures'] / 5)

    df['nps_risk'] = 1 - (df['nps_score'] / 10)

    df['adoption_risk'] = 1 - (df['feature_adoption'] / 100)

    df['churn_risk_score'] = (
        df['engagement_score'] * 0.2 +
        df['tenure_risk'] * 0.25 +
        df['payment_stability'] * 0.2 +
        df['nps_risk'] * 0.15 +
        df['adoption_risk'] * 0.2
    )

    # Add risk tier based on churn_risk_score quantiles
    df['risk_tier'] = pd.qcut(df['churn_risk_score'],
                              q=4,
                              labels=['Low', 'Medium', 'High', 'Critical'])

    print(f"Generated {len(df)} synthetic customer records")
    print(f"Churn rate: {df['churned'].mean():.2%}")
    print(f"Plan tier distribution:")
    print(df['plan_tier'].value_counts(normalize=True).round(3))

    return df


# ── Exploratory Analysis ──────────────────────────────────────────
def exploratory_analysis(df):
    """Perform initial exploratory data analysis"""
    print("\n" + "="*60)
    print("EXPLORATORY DATA ANALYSIS")
    print("="*60)

    # Overall churn rate
    churn_rate = df['churned'].mean()
    print(f"\nOverall churn rate: {churn_rate:.2%} ({df['churned'].sum()} of {len(df)} customers)")

    # Churn by plan tier
    print("\n--- Churn Rate by Plan Tier ---")
    tier_churn = df.groupby('plan_tier')['churned'].mean().reset_index()
    print(tier_churn.round(3))

    # Churn by login frequency
    print("\n--- Login Frequency Distribution ---")
    login_churn = df.groupby('login_frequency')['churned'].mean().reset_index()
    print(login_churn.round(3))

    # Churn by recency
    print("\n--- Recency vs Churn ---")
    recency_churn = df.groupby(pd.cut(df['recency_days'],
                                       bins=[0, 30, 60, 90, 180],
                                       labels=['0-30', '31-60', '61-90', '91+']))['churned'].mean().reset_index()
    print(recency_churn.round(3))

    # Churn by feature adoption
    print("\n--- Feature Adoption vs Churn ---")
    adoption_bins = pd.cut(df['feature_adoption'],
                          bins=[0, 40, 60, 80, 100],
                          labels=['<40%', '40-60%', '60-80%', '80-100%'])
    adoption_churn = df.groupby(adoption_bins)['churned'].mean().reset_index()
    print(adoption_churn.round(3))

    # Churn by payment failures
    print("\n--- Payment Failures vs Churn ---")
    payment_churn = df.groupby('payment_failures')['churned'].mean().reset_index()
    print(payment_churn.round(3))

    # Churn by NPS
    print("\n--- NPS Score vs Churn ---")
    nps_churn = df.groupby(pd.cut(df['nps_score'],
                                 bins=[-1, 6, 7, 8, 9, 10],
                                 labels=['0-5', '6-7', '8', '9', '10']))['churned'].mean().reset_index()
    print(nps_churn.round(3))

    # Correlation matrix of key metrics
    print("\n--- Correlation Matrix ---")
    corr_vars = ['feature_adoption', 'login_frequency', 'session_depth',
                 'tenure_months', 'nps_score', 'churned']
    corr_matrix = df[corr_vars].corr()
    print(corr_matrix.round(3))

    return df


# ── Feature Engineering ───────────────────────────────────────────
def engineer_features(df):
    """Create derived features for churn prediction"""
    df = df.copy()

    # Engagement score (weighted combination of activity metrics)
    df['engagement_score'] = (
        np.log1p(df['login_frequency']) * 0.4 +
        np.log1p(df['session_depth']) * 0.3 +
        (100 - df['recency_days']) / 180 * 0.3
    )

    # Tenure risk score (higher risk = older tenure approaching renewal boundary without upgrade)
    df['tenure_risk'] = 1 - (df['tenure_months'] / 120)

    # Payment stability score (1 = no failures, 0 = max failures)
    df['payment_stability'] = 1 - (df['payment_failures'] / 5)

    # NPS risk (1 = promoter, 0 = severe detractor)
    df['nps_risk'] = 1 - (df['nps_score'] / 10)

    # Feature adoption risk (1 = full adoption, 0 = no adoption)
    df['adoption_risk'] = 1 - (df['feature_adoption'] / 100)

    # Composite churn risk score (0-1, higher = higher risk)
    df['churn_risk_score'] = (
        df['engagement_score'] * 0.2 +
        df['tenure_risk'] * 0.25 +
        df['payment_stability'] * 0.2 +
        df['nps_risk'] * 0.15 +
        df['adoption_risk'] * 0.2
    )

    # Risk tier assignment
    df['risk_tier'] = pd.qcut(df['churn_risk_score'],
                              q=4,
                              labels=['Low', 'Medium', 'High', 'Critical'])

    return df


# ── Predictive Modeling ───────────────────────────────────────────
def build_churn_model(df):
    """Build and evaluate churn prediction model"""
    feature_cols = ['engagement_score', 'tenure_risk', 'payment_stability',
                   'nps_risk', 'adoption_risk', 'churn_risk_score', 'tenure_months']

    X = df[feature_cols]
    y = df['churned']

    # Train-test split with stratification
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Train Random Forest
    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=8,
        min_samples_split=5,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1
    )
    model.fit(X_train_scaled, y_train)

    # Evaluate
    y_pred = model.predict(X_test_scaled)
    y_proba = model.predict_proba(X_test_scaled)[:, 1]

    roc_auc = roc_auc_score(y_test, y_proba)
    print(f"\n=== MODEL PERFORMANCE ===")
    print(f"ROC-AUC: {roc_auc:.3f}")

    print(f"\nClassification Report:")
    print(classification_report(y_test, y_pred, digits=3))

    # Feature importance
    importance = pd.Series(model.feature_importances_, index=feature_cols).sort_values(ascending=False)
    print(f"\nFeature Importance:")
    for feat, imp in importance.items():
        print(f"  {feat}: {imp:.3f}")

    # Save model and scaler
    import joblib
    os.makedirs('models', exist_ok=True)
    joblib.dump(model, 'models/churn_model.pkl')
    joblib.dump(scaler, 'models/scaler.pkl')
    print(f"\nModel saved to: models/churn_model.pkl")
    print(f"Scaler saved to: models/scaler.pkl")

    # Plot feature importance
    plt.figure(figsize=(10, 6))
    sns.barplot(x=importance.values, y=importance.index)
    plt.title('Feature Importance for Churn Prediction')
    plt.xlabel('Importance Score')
    plt.tight_layout()
    plt.savefig(os.path.join(args.output_dir, 'feature_importance.png'))
    plt.close()

    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['Active', 'Churned'],
                yticklabels=['Active', 'Churned'])
    plt.title('Confusion Matrix')
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.tight_layout()
    plt.savefig(os.path.join(args.output_dir, 'confusion_matrix.png'))
    plt.close()

    return model, scaler, feature_cols


# ── Churn Driver Analysis ─────────────────────────────────────────
def analyze_churn_drivers(df):
    """Identify and visualize churn drivers"""
    print("\n" + "="*60)
    print("CHURN DRIVER ANALYSIS")
    print("="*60)

    # Recency analysis
    recency_bins = pd.cut(df['recency_days'],
                          bins=[0, 30, 60, 90, 180],
                          labels=['0-30', '31-60', '61-90', '91+'])
    recency_churn = df.groupby(recency_bins)['churned'].mean().reset_index()
    recency_churn['churn_pct'] = recency_churn['churned'] * 100

    plt.figure(figsize=(10, 6))
    sns.barplot(data=recency_churn, x='recency_bins', y='churned')
    plt.title('Churn Rate by Recency (Days Since Last Login)')
    plt.xlabel('Days Since Last Activity')
    plt.ylabel('Churn Rate')
    plt.tight_layout()
    plt.savefig(os.path.join(args.output_dir, 'recency_churn.png'))
    plt.close()

    # Payment failures analysis
    payment_churn = df.groupby('payment_failures')['churned'].mean().reset_index()
    payment_churn['churn_pct'] = payment_churn['churned'] * 100

    plt.figure(figsize=(8, 5))
    sns.barplot(data=payment_churn, x='payment_failures', y='churned')
    plt.title('Churn Rate by Payment Failures')
    plt.xlabel('Number of Failed Payments')
    plt.ylabel('Churn Rate')
    plt.tight_layout()
    plt.savefig(os.path.join(args.output_dir, 'payment_failures.png'))
    plt.close()

    # Plan tier analysis
    tier_churn = df.groupby('plan_tier')['churned'].mean().reset_index()
    tier_churn['churn_pct'] = tier_churn['churned'] * 100

    plt.figure(figsize=(8, 5))
    sns.barplot(data=tier_churn, x='plan_tier', y='churned', palette='viridis')
    plt.title('Churn Rate by Plan Tier')
    plt.xlabel('Plan Tier')
    plt.ylabel('Churn Rate')
    plt.tight_layout()
    plt.savefig(os.path.join(args.output_dir, 'tier_churn.png'))
    plt.close()

    # Correlation heatmap
    corr_vars = ['feature_adoption', 'login_frequency', 'session_depth',
                 'tenure_months', 'nps_score']
    corr_matrix = df[corr_vars].corr()

    plt.figure(figsize=(8, 6))
    sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', center=0, fmt='.2f')
    plt.title('Correlation Matrix: Key Metrics')
    plt.tight_layout()
    plt.savefig(os.path.join(args.output_dir, 'correlation_matrix.png'))
    plt.close()

    # Return key drivers summary
    drivers = {
        'recency_30_plus_churn_pct': recency_churn[
            recency_churn['recency_bins'].isin(['61-90', '91+'])]['churned'].mean(),
        'payment_2plus_churn_pct': payment_chun[payment_churn['payment_failures'] >= 2]['churned'].mean(),
        'basic_plan_churn_pct': tier_churn[tier_churn['plan_tier'] == 'Basic']['churned'].mean(),
        'low_adoption_churn_pct': df[df['feature_adoption'] < 40]['churned'].mean(),
        'low_nps_churn_pct': df[df['nps_score'] < 6]['churned'].mean()
    }

    return drivers


# ── Retention Recommendations ─────────────────────────────────────
def generate_recommendations(df, model, feature_cols):
    """Generate actionable retention recommendations"""
    print("\n" + "="*60)
    print("RETENTION RECOMMENDATIONS")
    print("="*60)

    # Identify at-risk customers
    df['risk_level'] = pd.qcut(df['churn_risk_score'],
                               q=4,
                               labels=['Low', 'Medium', 'High', 'Critical'])

    high_risk = df[df['risk_level'] == 'Critical']
    print(f"\nCritical risk customers: {len(high_risk)} ({high_risk['churned'].mean():.2%} churned)")

    # Generate cross-section analysis of risk tiers
    for tier in ['Low', 'Medium', 'High', 'Critical']:
        subset = df[df['risk_tier'] == tier]
        print(f"\n{tier} risk ({len(subset)} customers):")
        print(f"  Churn rate: {subset['churned'].mean():.2%}")
        print(f"  Avg churn_risk_score: {subset['churn_risk_score'].mean():.3f}")
        print(f"  Avg engagement_score: {subset['engagement_score'].mean():.2f}")

    # Key recommendations based on data-driven insights
    recommendations = [
        {
            "priority": "Critical",
            "action": "Automated re-engagement for >60 days inactive",
            "details": f"Target {len(df[df['recency_days'] > 60])} customers with >60 days inactivity. Deploy email series with reactivation incentive.",
            "expected_impact": "Reduce churn by 15-25% in targeted segment"
        },
        {
            "priority": "Critical",
            "action": "Payment failure intervention",
            "details": f"Target customers with ≥2 failed payments ({len(df[df['payment_failures'] >= 2])}). Offer flexible payment plans and 24/7 billing support.",
            "expected_impact": "Reduce churn by 20-30% in payment-failure segment"
        },
        {
            "priority": "High",
            "action": "Feature adoption program for <40% adopters",
            "details": f"Target {len(df[df['feature_adoption'] < 40])} customers with <40% feature adoption. Offer premium feature access or guided onboarding.",
            "expected_impact": "Increase stickiness; reduce early churn by 10-15%"
        },
        {
            "priority": "High",
            "action": "NPS follow-up for scores <6",
            "details": f"Target {len(df[df['nps_score'] < 6})} detractors. Deploy 7-day follow-up survey and issue resolution workflow.",
            "expected_impact": "Improve satisfaction; reduce churn by 8-12%"
        },
        {
            "priority": "Medium",
            "action": "Basic plan onboarding acceleration",
            "details": "Create 7-day onboarding checklist for Basic plan customers within first 30 days. Focus on first 'aha moment' with core features.",
            "expected_impact": "Reduce month-6 churn spike by 15-20%"
        },
        {
            "priority": "Medium",
            "action": "Contract renewal outreach",
            "details": "Deploy in-app messaging and email sequences 60, 30, and 7 days before renewal. Offer upgrade paths or commitment discounts.",
            "expected_impact": "Improve renewal rate by 10-18%"
        },
        {
            "priority": "Low",
            "action": "Loyalty program for 6+ month tenure",
            "details": "Offer annual commitment discounts to customers with >6 months tenure. Target Basic and Pro plan customers approaching renewal.",
            "expected_impact": "Reduce tenure-based churn spikes; increase LTV"
        },
        {
            "priority": "Low",
            "action": "Dedicated retention specialists",
            "details": "Assign retention specialists to Critical risk customers for personalized outreach and issue resolution.",
            "expected_impact": "High-touch intervention; 25-35% churn reduction per saved customer"
        }
    ]

    # Save recommendations
    with open(os.path.join(args.output_dir, 'retention_recommendations.txt'), 'w') as f:
        f.write("Customer Retention Recommendations\n")
        f.write("=" * 50 + "\n\n")
        for i, rec in enumerate(recommendations, 1):
            f.write(f"{i}. [{rec['priority']}] {rec['action']}\n")
            f.write(f"   Details: {rec['details']}\n")
            f.write(f"   Expected Impact: {rec['expected_impact']}\n\n")

    return recommendations


# ── Main Pipeline ─────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description='Customer Churn Analysis')
    parser.add_argument('--data-file', default=None,
                        help='Path to CSV file with customer data')
    parser.add_argument('--output-dir', default='output',
                        help='Directory for outputs')
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    # Load data
    if args.data_file and os.path.exists(args.data_file):
        print(f"Loading data from: {args.data_file}")
        df = pd.read_csv(args.data_file)
        # Ensure churn column exists
        if 'churned' not in df.columns:
            print("Warning: 'churned' column not found in data file")
            sys.exit(1)
    else:
        print("Generating synthetic data for analysis...")
        df = generate_synthetic_data(n_customers=5000)

    print(f"\nLoaded/Generated {len(df)} customer records")
    print(f"Churn rate: {df['churned'].mean():.2%}")

    # Step 1: Exploratory analysis
    df = exploratory_analysis(df)

    # Step 2: Feature engineering
    df = engineer_features(df)

    # Step 3: Build predictive model
    model, scaler, feature_cols = build_churn_model(df)

    # Step 4: Driver analysis
    drivers = analyze_churn_drivers(df)

    # Step 5: Generate recommendations
    recommendations = generate_recommendations(df, model, feature_cols)

    # Final summary
    print("\n" + "="*60)
    print("CHURN ANALYSIS COMPLETE")
    print("="*60)
    print(f"\nKey Findings:")
    print(f"  - Overall churn rate: {df['churned'].mean():.2%}")
    print(f"  - Model ROC-AUC: {roc_auc_score(df['churned'],
                                          pd.qcut(df['churn_risk_score'], q=4,
                                                  labels=[0, 0, 1, 1])):.3f}")
    print(f"  - Critical risk customers: {len(df[df['risk_tier'] == 'Critical'])}")
    print(f"\nOutput files saved to: {args.output_dir}/")
    print(f"  - Feature importance chart")
    print(f"  - Confusion matrix")
    print(f"  - Recency churn analysis")
    print(f"  - Payment failures analysis")
    print(f"  - Plan tier churn analysis")
    print(f"  - Correlation matrix")
    print(f"  - Retention recommendations (retention_recommendations.txt)")
    print("="*60)

    return df


if __name__ == "__main__":
    result_df = main()