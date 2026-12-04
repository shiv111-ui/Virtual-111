#!/usr/bin/env python3
"""
Simplified web traffic analytics pipeline - no complex journey simulation
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (10, 6)
warnings.filterwarnings('ignore')

def load_data():
    """Load synthetic traffic data"""
    return pd.read_csv('/sessions/sharp-adoring-ritchie83c6dc/mnt/outputs/traffic_synthetic_data.csv', parse_dates=['session_start', 'session_end'])

def analyze_data(sessions_df):
    """Analyze key traffic metrics"""
    print(f"Loaded {len(sessions_df):,} sessions")

    # Basic metrics
    metrics = {
        'total_sessions': len(sessions_df),
        'avg_duration': sessions_df['session_duration'].mean(),
        'avg_pages': sessions_df['n_pages'].mean(),
        'bounce_rate': sessions_df['bounce'].mean(),
        'purchase_rate': sessions_df['has_purchase'].mean(),
        'cart_add_rate': sessions_df['has_cart_add'].mean(),
        'checkout_start_rate': sessions_df['has_checkout_start'].mean(),
        'signup_rate': sessions_df['has_signup'].mean()
    }

    print("\nKey Metrics:")
    for key, value in metrics.items():
        print(f"  {key.replace('_', ' ').title()}: {value:.2%} or {value:.1f}")

    # Session duration distribution
    plt.figure(figsize=(10, 6))
    sns.histplot(data=sessions_df, x='session_duration', bins=30, kde=True)
    plt.title('Session Duration Distribution')
    plt.xlabel('Duration (seconds)')
    plt.ylabel('Number of Sessions')
    plt.tight_layout()
    plt.savefig('/sessions/sharp-adoring-ritchie83c6dc/mnt/outputs/session_duration.png')
    plt.close()

    # Device breakdown
    device_breakdown = sessions_df.groupby('device_type').agg({
        'session_duration': 'mean',
        'bounce_rate': 'mean',
        'purchase_rate': 'mean'
    })

    print(f"\nDevice Breakdown:")
    for device, stats in device_breakdown.items():
        print(f"  {device}:")
        print(f"    Avg Duration: {stats['session_duration']:.0f}s")
        print(f"    Bounce Rate: {stats['bounce_rate']:.2%}")
        print(f"    Purchase Rate: {stats['purchase_rate']:.2%}")

    # Device comparison plot
    plt.figure(figsize=(10, 6))
    sns.barplot(data=device_breakdown, x=device_breakdown.index, y='session_duration')
    plt.title('Average Session Duration by Device Type')
    plt.ylabel('Average Duration (seconds)')
    plt.tight_layout()
    plt.savefig('/sessions/sharp-adoring-ritchie83c6dc/mnt/outputs/device_duration.png')
    plt.close()

    # Bounce rate by traffic source
    source_breakdown = sessions_df.groupby('traffic_source').agg({
        'bounce_rate': 'mean',
        'purchase_rate': 'mean'
    })

    print(f"\nTraffic Source Analysis:")
    for source, stats in source_breakdown.items():
        print(f"  {source}:")
        print(f"    Bounce Rate: {stats['bounce_rate']:.2%}")
        print(f"    Purchase Rate: {stats['purchase_rate']:.2%}")

    # Plot source comparison
    plt.figure(figsize=(10, 6))
    sns.barplot(data=source_breakdown, x=source_breakdown.index, y='purchase_rate')
    plt.title('Purchase Rate by Traffic Source')
    plt.ylabel('Purchase Rate')
    plt.tight_layout()
    plt.savefig('/sessions/sharp-adoring-ritchie83c6dc/mnt/outputs/source_purchase.png')
    plt.close()

    return metrics

def main():
    print("Starting Web Traffic Analysis...")
    sessions_df = load_data()
    metrics = analyze_data(sessions_df)

    print(f"\nAnalysis complete. Check output directory for visualizations.")
    print("=" * 60)

if __name__ == "__main__":
    main()