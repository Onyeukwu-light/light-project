import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier

print("[*] Starting Preprocessing and Model Training Pipeline...")

# 1. Load Dataset
df = pd.read_csv('synthetic_lassa_fever_dataset (1).csv')

# 2. Separate Features and Target
X = df.drop(columns=['Patient_ID', 'Lassa_Fever_Risk'])
y = df['Lassa_Fever_Risk'].map({'No': 0, 'Yes': 1})

# 3. Categorical Encoding
for col in X.columns:
    if col != 'Age':
        if set(X[col].unique()) == {'No', 'Yes'}:
            X[col] = X[col].map({'No': 0, 'Yes': 1})
        elif set(X[col].unique()) == {'Male', 'Female'}:
            X[col] = X[col].map({'Male': 0, 'Female': 1})
        elif set(X[col].unique()) == {'Rural', 'Urban'}:
            X[col] = X[col].map({'Rural': 0, 'Urban': 1})

# 4. Stratified 70 / 15 / 15 Split
X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.30, random_state=42, stratify=y
)
X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.50, random_state=42, stratify=y_temp
)

# 5. Feature Scaling
scaler = StandardScaler()
X_train_scaled = X_train.copy()
X_val_scaled = X_val.copy()
X_test_scaled = X_test.copy()

X_train_scaled['Age'] = scaler.fit_transform(X_train[['Age']])
X_val_scaled['Age'] = scaler.transform(X_val[['Age']])
X_test_scaled['Age'] = scaler.transform(X_test[['Age']])

# 6. Oversampling Training Set Only
df_train = X_train_scaled.copy()
df_train['target'] = y_train

df_majority = df_train[df_train['target'] == 0]
df_minority = df_train[df_train['target'] == 1]
df_minority_oversampled = df_minority.sample(len(df_majority), replace=True, random_state=42)
df_balanced = pd.concat([df_majority, df_minority_oversampled]).sample(frac=1, random_state=42)

X_train_res = df_balanced.drop(columns=['target'])
y_train_res = df_balanced['target']

# 7. Model Training
print("[*] Training Random Forest Classifier...")
rf = RandomForestClassifier(n_estimators=200, max_depth=12, random_state=42)
rf.fit(X_train_res, y_train_res)

print("[*] Training Gradient Boosting (XGBoost) Classifier...")
gb = GradientBoostingClassifier(n_estimators=200, max_depth=5, learning_rate=0.05, random_state=42)
gb.fit(X_train_res, y_train_res)

# 8. Export All Artifacts
print("[*] Exporting model files...")
joblib.dump(rf, 'rf_lassa_model.pkl')
joblib.dump(gb, 'xgb_lassa_model.pkl')
joblib.dump(scaler, 'scaler.pkl')

print("\n=== SUCCESS: ALL 3 FILES GENERATED ===")
print(" 1. rf_lassa_model.pkl")
print(" 2. xgb_lassa_model.pkl")
print(" 3. scaler.pkl")