"""
Loan Approval Prediction Model — Training Script
Trains a Random Forest classifier and saves the model + metadata.
"""

import pandas as pd
import numpy as np
import json
import os
import joblib
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report, confusion_matrix,
    accuracy_score, roc_auc_score
)


# ─── Configuration ────────────────────────────────────────────────────────────
DATA_PATH      = 'data/loan_data.csv'
MODEL_DIR      = 'model'
MODEL_PATH     = f'{MODEL_DIR}/loan_model.pkl'
METADATA_PATH  = f'{MODEL_DIR}/model_metadata.json'

CATEGORICAL_COLS = ['Gender', 'Married', 'Dependents', 'Education',
                    'Self_Employed', 'Property_Area']
TARGET_COL = 'Loan_Status'


# ─── Load & Preprocess ────────────────────────────────────────────────────────
def load_and_preprocess(path):
    df = pd.read_csv(path)
    df = df.drop('Loan_ID', axis=1)

    le_dict = {}
    for col in CATEGORICAL_COLS:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col])
        le_dict[col] = {cls: int(i) for i, cls in enumerate(le.classes_)}

    target_le = LabelEncoder()
    df[TARGET_COL] = target_le.fit_transform(df[TARGET_COL])
    target_classes = {int(i): cls for i, cls in enumerate(target_le.classes_)}

    X = df.drop(TARGET_COL, axis=1)
    y = df[TARGET_COL]

    return X, y, le_dict, target_classes


# ─── Train ────────────────────────────────────────────────────────────────────
def train(X, y):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=8,
        random_state=42,
        class_weight='balanced'
    )
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    acc   = accuracy_score(y_test, y_pred)
    auc   = roc_auc_score(y_test, y_prob)
    cv    = cross_val_score(model, X, y, cv=5, scoring='accuracy')
    cm    = confusion_matrix(y_test, y_pred).tolist()

    print("=" * 50)
    print("  LOAN APPROVAL — MODEL RESULTS")
    print("=" * 50)
    print(f"  Accuracy     : {acc:.4f}")
    print(f"  AUC-ROC      : {auc:.4f}")
    print(f"  CV Accuracy  : {cv.mean():.4f} ± {cv.std():.4f}")
    print()
    print(classification_report(y_test, y_pred, target_names=['Rejected', 'Approved']))

    feat_imp = dict(sorted(
        zip(X.columns, model.feature_importances_.tolist()),
        key=lambda x: x[1], reverse=True
    ))

    return model, {
        'accuracy': round(acc, 4),
        'auc_roc': round(auc, 4),
        'cv_mean': round(cv.mean(), 4),
        'cv_std': round(cv.std(), 4),
        'confusion_matrix': cm,
        'feature_importances': {k: round(v, 4) for k, v in feat_imp.items()}
    }


# ─── Save ─────────────────────────────────────────────────────────────────────
def save(model, X, le_dict, target_classes, metrics):
    os.makedirs(MODEL_DIR, exist_ok=True)
    joblib.dump(model, MODEL_PATH)

    metadata = {
        'model_type': 'Random Forest Classifier',
        'features': list(X.columns),
        'label_encodings': le_dict,
        'target_classes': target_classes,
        **metrics
    }
    with open(METADATA_PATH, 'w') as f:
        json.dump(metadata, f, indent=2)

    print(f"✅ Model saved  → {MODEL_PATH}")
    print(f"✅ Metadata     → {METADATA_PATH}")


# ─── Entry Point ──────────────────────────────────────────────────────────────
if __name__ == '__main__':
    print("Loading data...")
    X, y, le_dict, target_classes = load_and_preprocess(DATA_PATH)

    print("Training model...")
    model, metrics = train(X, y)

    save(model, X, le_dict, target_classes, metrics)
