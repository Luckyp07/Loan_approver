# 🏦 Loan Approval Prediction Model

A machine learning project that predicts whether a loan application will be approved or rejected using a **Random Forest Classifier**.

---

## 📁 Project Structure

```
loan_approval/
├── data/
│   └── loan_data.csv          # Synthetic dataset (1000 rows)
├── model/
│   ├── loan_model.pkl         # Trained Random Forest model
│   └── model_metadata.json   # Accuracy, features, encodings
├── app/
│   └── plots/                 # EDA visualizations
├── generate_data.py           # Generate synthetic dataset
├── train_model.py             # Train & evaluate the model
├── predict.py                 # Predict (interactive CLI or batch)
├── eda.py                     # Exploratory Data Analysis plots
├── requirements.txt
└── README.md
```

---

## 🚀 Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Generate dataset
```bash
python generate_data.py
```

### 3. Train the model
```bash
python train_model.py
```

### 4. Predict — Interactive CLI
```bash
python predict.py
```

### 5. Predict — Batch from CSV
```bash
python predict.py --batch data/loan_data.csv predictions.csv
```

### 6. Run EDA
```bash
python eda.py
```

---

## 📊 Dataset Features

| Feature              | Type        | Description                              |
|----------------------|-------------|------------------------------------------|
| `Gender`             | Categorical | Male / Female                            |
| `Married`            | Categorical | Yes / No                                 |
| `Dependents`         | Categorical | 0, 1, 2, 3+                              |
| `Education`          | Categorical | Graduate / Not Graduate                  |
| `Self_Employed`      | Categorical | Yes / No                                 |
| `ApplicantIncome`    | Numerical   | Monthly income (₹)                       |
| `CoapplicantIncome`  | Numerical   | Co-applicant monthly income (₹)          |
| `LoanAmount`         | Numerical   | Loan amount in thousands (₹)             |
| `Loan_Amount_Term`   | Numerical   | Loan term in months                      |
| `Credit_History`     | Binary      | 1 = Good history, 0 = Bad history        |
| `Property_Area`      | Categorical | Urban / Semiurban / Rural                |
| `Loan_Status`        | Target      | Y = Approved, N = Rejected               |

---

## 🤖 Model Performance

| Metric           | Score  |
|------------------|--------|
| Accuracy         | ~98%   |
| AUC-ROC          | ~96%   |
| CV Accuracy (5-fold) | ~98% |

### Top Predictive Features
1. **Credit History** — most dominant factor (~81% importance)
2. **Applicant Income**
3. **Loan Amount**
4. **Co-Applicant Income**
5. **Loan Amount Term**

---

## 📌 Notes
- The dataset is **synthetic** — generated with realistic statistical distributions.
- Credit history is the single strongest predictor of loan approval.
- Extend the model by tuning hyperparameters or replacing Random Forest with XGBoost/LightGBM for potentially higher accuracy.
