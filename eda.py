"""
Loan Approval — Exploratory Data Analysis
Generates summary statistics and saves plots.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import json
import os

DATA_PATH = 'data/loan_data.csv'
META_PATH = 'model/model_metadata.json'
OUT_DIR   = 'app/plots'
os.makedirs(OUT_DIR, exist_ok=True)

PALETTE = {
    'approved' : '#2ecc71',
    'rejected' : '#e74c3c',
    'primary'  : '#2c3e50',
    'accent'   : '#3498db',
    'bg'       : '#f8f9fa',
}

df = pd.read_csv(DATA_PATH)
print(df.info())
print("\nApproval Rate:", (df['Loan_Status'] == 'Y').mean())

fig, axes = plt.subplots(2, 3, figsize=(16, 10))
fig.suptitle('Loan Approval — Exploratory Data Analysis', fontsize=16, fontweight='bold', y=1.01)

# 1. Approval Rate
ax = axes[0, 0]
counts = df['Loan_Status'].value_counts()
colors = [PALETTE['approved'], PALETTE['rejected']]
bars = ax.bar(['Approved', 'Rejected'], [counts.get('Y', 0), counts.get('N', 0)], color=colors, width=0.5, edgecolor='white', linewidth=1.5)
ax.set_title('Loan Status Distribution', fontweight='bold')
ax.set_ylabel('Count')
for bar in bars:
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 5,
            str(int(bar.get_height())), ha='center', fontweight='bold')

# 2. Credit History vs Approval
ax = axes[0, 1]
ct = pd.crosstab(df['Credit_History'], df['Loan_Status'])
x = np.arange(len(ct.index))
w = 0.35
ax.bar(x - w/2, ct.get('N', 0), w, label='Rejected', color=PALETTE['rejected'], alpha=0.85)
ax.bar(x + w/2, ct.get('Y', 0), w, label='Approved', color=PALETTE['approved'], alpha=0.85)
ax.set_xticks(x)
ax.set_xticklabels(['Bad Credit (0)', 'Good Credit (1)'])
ax.set_title('Credit History vs Approval', fontweight='bold')
ax.legend()

# 3. Education vs Approval
ax = axes[0, 2]
ct = pd.crosstab(df['Education'], df['Loan_Status'], normalize='index') * 100
ct.plot(kind='bar', ax=ax, color=[PALETTE['rejected'], PALETTE['approved']], edgecolor='white', rot=20)
ax.set_title('Approval Rate by Education', fontweight='bold')
ax.set_ylabel('Percentage (%)')
ax.legend(['Rejected', 'Approved'])

# 4. Income Distribution
ax = axes[1, 0]
approved = df[df['Loan_Status'] == 'Y']['ApplicantIncome']
rejected = df[df['Loan_Status'] == 'N']['ApplicantIncome']
ax.hist(approved.clip(upper=20000), bins=30, alpha=0.6, color=PALETTE['approved'], label='Approved')
ax.hist(rejected.clip(upper=20000), bins=30, alpha=0.6, color=PALETTE['rejected'], label='Rejected')
ax.set_title('Applicant Income Distribution', fontweight='bold')
ax.set_xlabel('Income (clipped at 20k)')
ax.legend()

# 5. Loan Amount Distribution
ax = axes[1, 1]
approved_l = df[df['Loan_Status'] == 'Y']['LoanAmount']
rejected_l = df[df['Loan_Status'] == 'N']['LoanAmount']
ax.hist(approved_l.clip(upper=500), bins=30, alpha=0.6, color=PALETTE['approved'], label='Approved')
ax.hist(rejected_l.clip(upper=500), bins=30, alpha=0.6, color=PALETTE['rejected'], label='Rejected')
ax.set_title('Loan Amount Distribution', fontweight='bold')
ax.set_xlabel('Loan Amount (₹ thousands)')
ax.legend()

# 6. Feature Importances
ax = axes[1, 2]
if os.path.exists(META_PATH):
    with open(META_PATH) as f:
        meta = json.load(f)
    fi = meta['feature_importances']
    features = list(fi.keys())
    values   = list(fi.values())
    colors_fi = [PALETTE['accent']] * len(features)
    colors_fi[0] = PALETTE['approved']
    bars = ax.barh(features[::-1], values[::-1], color=colors_fi[::-1], edgecolor='white')
    ax.set_title('Feature Importances (RF)', fontweight='bold')
    ax.set_xlabel('Importance')
else:
    ax.text(0.5, 0.5, 'Train model first\nto see importances',
            ha='center', va='center', transform=ax.transAxes, fontsize=11, color='gray')
    ax.set_title('Feature Importances', fontweight='bold')

plt.tight_layout()
out_path = f'{OUT_DIR}/eda_overview.png'
plt.savefig(out_path, dpi=150, bbox_inches='tight')
print(f"✅ EDA plot saved → {out_path}")
plt.show()
