"""
Loan Approval Prediction — Inference Script
Load the trained model and predict on new applicants.
"""

import json
import joblib
import numpy as np
import pandas as pd

MODEL_PATH    = 'model/loan_model.pkl'
METADATA_PATH = 'model/model_metadata.json'


class LoanApprovalPredictor:
    def __init__(self):
        self.model    = joblib.load(MODEL_PATH)
        with open(METADATA_PATH) as f:
            self.meta = json.load(f)
        self.features      = self.meta['features']
        self.encodings     = self.meta['label_encodings']
        self.target_map    = self.meta['target_classes']

    def encode(self, applicant: dict) -> pd.DataFrame:
        """Encode a raw applicant dict into model-ready features."""
        row = {}
        for feat in self.features:
            val = applicant.get(feat)
            if feat in self.encodings:
                enc = self.encodings[feat]
                if str(val) not in enc:
                    raise ValueError(f"Unknown value '{val}' for '{feat}'. Valid: {list(enc)}")
                row[feat] = enc[str(val)]
            else:
                row[feat] = float(val)
        return pd.DataFrame([row])

    def predict(self, applicant: dict) -> dict:
        X = self.encode(applicant)
        label_idx = self.model.predict(X)[0]
        proba     = self.model.predict_proba(X)[0]

        label     = self.target_map[str(label_idx)]
        approved  = label == 'Y'
        confidence = proba[label_idx]

        top_features = sorted(
            self.meta['feature_importances'].items(),
            key=lambda x: x[1], reverse=True
        )[:5]

        return {
            'approved'  : approved,
            'label'     : 'Approved' if approved else 'Rejected',
            'confidence': round(float(confidence) * 100, 1),
            'probabilities': {
                'Rejected': round(float(proba[0]) * 100, 1),
                'Approved': round(float(proba[1]) * 100, 1)
            },
            'top_factors': [f for f, _ in top_features]
        }


# ─── Interactive CLI ───────────────────────────────────────────────────────────
def get_input(prompt, valid=None, cast=str):
    while True:
        val = input(prompt).strip()
        try:
            val = cast(val)
        except ValueError:
            print(f"  ⚠ Please enter a valid {cast.__name__}.")
            continue
        if valid and val not in valid:
            print(f"  ⚠ Choose from: {valid}")
            continue
        return val


def interactive_predict(predictor):
    print("\n" + "=" * 55)
    print("   🏦  LOAN APPROVAL PREDICTOR")
    print("=" * 55)

    applicant = {
        'Gender'            : get_input("Gender [Male/Female]: ", ['Male', 'Female']),
        'Married'           : get_input("Married [Yes/No]: ", ['Yes', 'No']),
        'Dependents'        : get_input("Dependents [0/1/2/3+]: ", ['0', '1', '2', '3+']),
        'Education'         : get_input("Education [Graduate/Not Graduate]: ", ['Graduate', 'Not Graduate']),
        'Self_Employed'     : get_input("Self Employed [Yes/No]: ", ['Yes', 'No']),
        'ApplicantIncome'   : get_input("Applicant Income (₹/month): ", cast=int),
        'CoapplicantIncome' : get_input("Co-Applicant Income (₹/month, 0 if none): ", cast=int),
        'LoanAmount'        : get_input("Loan Amount (₹ thousands): ", cast=int),
        'Loan_Amount_Term'  : get_input("Loan Term (months, e.g. 360): ", cast=int),
        'Credit_History'    : get_input("Credit History [1=Good / 0=Bad]: ", cast=int),
        'Property_Area'     : get_input("Property Area [Urban/Semiurban/Rural]: ",
                                        ['Urban', 'Semiurban', 'Rural']),
    }

    result = predictor.predict(applicant)

    print("\n" + "-" * 55)
    icon = "✅" if result['approved'] else "❌"
    print(f"  {icon}  Decision   : {result['label']}")
    print(f"  📊  Confidence : {result['confidence']}%")
    print(f"  📈  Probabilities:")
    print(f"       Approved : {result['probabilities']['Approved']}%")
    print(f"       Rejected : {result['probabilities']['Rejected']}%")
    print(f"  🔑  Key Factors: {', '.join(result['top_factors'][:3])}")
    print("-" * 55)
    return result


# ─── Batch Prediction ─────────────────────────────────────────────────────────
def batch_predict(csv_path: str, output_path: str = 'predictions.csv'):
    """Run predictions on a CSV file of applicants."""
    predictor = LoanApprovalPredictor()
    df = pd.read_csv(csv_path)
    if 'Loan_ID' in df.columns:
        ids = df['Loan_ID']
        df  = df.drop('Loan_ID', axis=1)
    if 'Loan_Status' in df.columns:
        df = df.drop('Loan_Status', axis=1)

    results = []
    for _, row in df.iterrows():
        try:
            res = predictor.predict(row.to_dict())
            results.append({
                'Decision'  : res['label'],
                'Confidence': res['confidence'],
                'P_Approved': res['probabilities']['Approved'],
                'P_Rejected': res['probabilities']['Rejected'],
            })
        except Exception as e:
            results.append({'Decision': 'ERROR', 'Confidence': 0, 'Error': str(e)})

    out = pd.concat([ids.reset_index(drop=True), pd.DataFrame(results)], axis=1)
    out.to_csv(output_path, index=False)
    print(f"✅ Batch predictions saved to '{output_path}'")
    return out


# ─── Entry Point ──────────────────────────────────────────────────────────────
if __name__ == '__main__':
    import sys
    predictor = LoanApprovalPredictor()
    print(f"Model loaded | Accuracy: {predictor.meta['accuracy']*100:.1f}% | AUC: {predictor.meta['auc_roc']}")

    if len(sys.argv) > 1 and sys.argv[1] == '--batch':
        csv_in  = sys.argv[2] if len(sys.argv) > 2 else 'data/loan_data.csv'
        csv_out = sys.argv[3] if len(sys.argv) > 3 else 'predictions.csv'
        batch_predict(csv_in, csv_out)
    else:
        while True:
            interactive_predict(predictor)
            again = input("\nPredict another? [y/n]: ").strip().lower()
            if again != 'y':
                break
