
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# -------------------------------
# Step 1: Load and Explore Dataset
# -------------------------------
data = pd.read_csv('data/phishing.csv')

print("First 5 rows of the dataset:")
print(data.head())

print("\nDataset Info:")
print(data.info())

print("\nSummary Statistics:")
print(data.describe())

# -------------------------------
# Step 2: Feature Selection
# -------------------------------
features = [
    'NumDots', 'SubdomainLevel', 'PathLevel', 'UrlLength',
    'NumDash', 'AtSymbol', 'NumQueryComponents',
    'NumNumericChars', 'NoHttps', 'IpAddress',
    'PctExtHyperlinks', 'PctExtResourceUrls', 'ExtFavicon',
    'InsecureForms', 'RelativeFormAction', 'AbnormalFormAction',
    'IframeOrFrame', 'SubmitInfoToEmail', 'RightClickDisabled',
    'PopUpWindow', 'MissingTitle'
]

X = data[features]       # Input features
y = data['CLASS_LABEL']  # Target label

# -------------------------------
# Step 3: Split Data
# -------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# -------------------------------
# Step 4: Train Random Forest Model
# -------------------------------
rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
rf_model.fit(X_train, y_train)
y_pred_rf = rf_model.predict(X_test)

# -------------------------------
# Step 5: Evaluate Random Forest
# -------------------------------
print("\n✅ Random Forest Model Results ✅")
print("Accuracy:", accuracy_score(y_test, y_pred_rf))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred_rf))
print("\nClassification Report:\n", classification_report(y_test, y_pred_rf))

# -------------------------------
# Step 6: Feature Importance Visualization
# -------------------------------
importances = rf_model.feature_importances_
indices = np.argsort(importances)[::-1]

plt.figure(figsize=(10, 6))
plt.title("Top 15 Important Features - Random Forest")
plt.bar(range(15), importances[indices[:15]], align="center")
plt.xticks(range(15), [features[i] for i in indices[:15]], rotation=45, ha='right')
plt.tight_layout()
plt.show()

# -------------------------------
# Step 7: Train XGBoost Model
# -------------------------------
xgb_model = XGBClassifier(
    n_estimators=200,
    learning_rate=0.05,
    max_depth=6,
    random_state=42,
    eval_metric='logloss'
)
xgb_model.fit(X_train, y_train)
y_pred_xgb = xgb_model.predict(X_test)

# -------------------------------
# Step 8: Evaluate XGBoost Model
# -------------------------------
print("\n🚀 XGBoost Model Results 🚀")
print("Accuracy:", accuracy_score(y_test, y_pred_xgb))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred_xgb))
print("\nClassification Report:\n", classification_report(y_test, y_pred_xgb))

# -------------------------------
# Step 9: Real-time URL Prediction
# -------------------------------
def real_time_prediction(url_features):
    """
    Input: Dictionary of feature values for a single URL
    Output: Prediction (0 = Legitimate, 1 = Phishing)
    """
    input_df = pd.DataFrame([url_features])
    prediction = xgb_model.predict(input_df)[0]
    return "Phishing" if prediction == 1 else "Legitimate"

# Example usage
example_url = {
    'NumDots': 3, 'SubdomainLevel': 1, 'PathLevel': 2, 'UrlLength': 55,
    'NumDash': 1, 'AtSymbol': 0, 'NumQueryComponents': 1, 'NumNumericChars': 2,
    'NoHttps': 1, 'IpAddress': 0, 'PctExtHyperlinks': 0.3, 'PctExtResourceUrls': 0.4,
    'ExtFavicon': 1, 'InsecureForms': 0, 'RelativeFormAction': 0, 'AbnormalFormAction': 0,
    'IframeOrFrame': 0, 'SubmitInfoToEmail': 0, 'RightClickDisabled': 0,
    'PopUpWindow': 0, 'MissingTitle': 0
}

print("\nReal-time Prediction Example:")
print(f"URL Prediction: {real_time_prediction(example_url)}")

# Slight tweak to XGBoost: increase n_estimators
xgb_model_improved = XGBClassifier(
    n_estimators=300,
    learning_rate=0.05,
    max_depth=6,
    random_state=42,
    eval_metric='logloss'
)
xgb_model_improved.fit(X_train, y_train)
y_pred_improved = xgb_model_improved.predict(X_test)

from sklearn.metrics import accuracy_score
print("✅ Improved XGBoost Accuracy:", accuracy_score(y_test, y_pred_improved))
