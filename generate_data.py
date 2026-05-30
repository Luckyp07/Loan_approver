"""
Loan Approval Dataset Generator
Generates a synthetic loan dataset with realistic distributions.
"""

import pandas as pd
import numpy as np

def generate_loan_dataset(n=1000, seed=42, output_path='data/loan_data.csv'):
    np.random.seed(seed)

    # Categorical features
    gender = np.random.choice(['Male', 'Female'], n, p=[0.65, 0.35])
    married = np.random.choice(['Yes', 'No'], n, p=[0.65, 0.35])
    dependents = np.random.choice(['0', '1', '2', '3+'], n, p=[0.57, 0.17, 0.16, 0.10])
    education = np.random.choice(['Graduate', 'Not Graduate'], n, p=[0.78, 0.22])
    self_employed = np.random.choice(['Yes', 'No'], n, p=[0.14, 0.86])
    credit_history = np.random.choice([1, 0], n, p=[0.84, 0.16])
    property_area = np.random.choice(['Urban', 'Semiurban', 'Rural'], n, p=[0.38, 0.38, 0.24])

    # Numerical features
    applicant_income = np.random.lognormal(mean=8.5, sigma=0.6, size=n).astype(int)
    coapplicant_income = np.where(
        np.random.rand(n) < 0.4, 0,
        np.random.lognormal(7.5, 0.7, n).astype(int)
    )
    loan_amount = np.random.lognormal(mean=4.9, sigma=0.5, size=n).astype(int)
    loan_amount_term = np.random.choice(
        [360, 180, 480, 300, 240, 120, 84, 60, 36, 12], n,
        p=[0.68, 0.10, 0.07, 0.05, 0.03, 0.02, 0.01, 0.01, 0.02, 0.01]
    )

    # Approval logic (credit history is the dominant factor)
    score = (
        credit_history * 3.5 +
        (education == 'Graduate').astype(int) * 0.8 +
        (applicant_income > 4000).astype(int) * 1.0 +
        (coapplicant_income > 1000).astype(int) * 0.5 +
        (loan_amount < 150).astype(int) * 0.7 +
        (property_area == 'Semiurban').astype(int) * 0.4 +
        (married == 'Yes').astype(int) * 0.3 +
        np.random.normal(0, 0.5, n)
    )
    loan_status = np.where(score > 3.5, 'Y', 'N')

    df = pd.DataFrame({
        'Loan_ID': [f'LP{str(i).zfill(6)}' for i in range(1, n + 1)],
        'Gender': gender,
        'Married': married,
        'Dependents': dependents,
        'Education': education,
        'Self_Employed': self_employed,
        'ApplicantIncome': applicant_income,
        'CoapplicantIncome': coapplicant_income,
        'LoanAmount': loan_amount,
        'Loan_Amount_Term': loan_amount_term,
        'Credit_History': credit_history,
        'Property_Area': property_area,
        'Loan_Status': loan_status
    })

    df.to_csv(output_path, index=False)
    print(f"✅ Dataset saved to '{output_path}' ({n} rows)")
    print(f"   Approval Rate: {(df['Loan_Status'] == 'Y').mean():.1%}")
    return df


if __name__ == '__main__':
    df = generate_loan_dataset(n=1000, output_path='data/loan_data.csv')
    print(df.head())
