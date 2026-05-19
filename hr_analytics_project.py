# IBM HR Analytics Employee Attrition Prediction
# This script covers Data Loading, EDA, Preprocessing, Modeling, Evaluation, and SHAP analysis.

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from imblearn.over_sampling import SMOTE
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import confusion_matrix, classification_report, roc_auc_score, roc_curve
import shap

# ==========================================
# 1. Data Loading & Exploration
# ==========================================
print("--- 1. Data Loading & Exploration ---")
# Replace with your actual dataset file path
file_path = 'WA_Fn-UseC_-HR-Employee-Attrition.csv' 
try:
    df = pd.read_csv(file_path)
    print("Dataset successfully loaded.")
except FileNotFoundError:
    print(f"Error: {file_path} not found. Make sure the CSV is in the same folder.")
    # For demonstration, creating a dummy dataframe to avoid crashing if file doesn't exist yet
    # In Colab, you will upload the Kaggle CSV.
    pass

# Assuming df is loaded correctly:
# Show shape
print("\nDataset Shape:", df.shape)

# Show data types
print("\nData Types:\n", df.dtypes.head(10), "\n... (truncated)")

# Missing values
print("\nMissing Values:\n", df.isnull().sum().sum(), "total missing values")

# Basic statistics
print("\nBasic Statistics:")
display(df.describe()) if 'display' in globals() else print(df.describe())


# ==========================================
# 2. EDA (Exploratory Data Analysis)
# ==========================================
print("\n--- 2. Exploratory Data Analysis ---")
plt.figure(figsize=(18, 12))
sns.set_theme(style="whitegrid")

# 2.1 Attrition by Department
plt.subplot(2, 3, 1)
sns.countplot(x='Department', hue='Attrition', data=df, palette='Set2')
plt.title('Attrition by Department')
plt.xticks(rotation=15)

# 2.2 Age Distribution by Attrition
plt.subplot(2, 3, 2)
sns.histplot(data=df, x='Age', hue='Attrition', kde=True, palette='Set2')
plt.title('Age vs Attrition')

# 2.3 Salary/MonthlyIncome by Attrition
plt.subplot(2, 3, 3)
sns.boxplot(x='Attrition', y='MonthlyIncome', data=df, palette='Set2')
plt.title('Monthly Income vs Attrition')

# 2.4 Attrition by JobRole
plt.subplot(2, 3, 4)
sns.countplot(y='JobRole', hue='Attrition', data=df, palette='Set2')
plt.title('Attrition by JobRole')

# 2.5 OverTime vs Attrition
plt.subplot(2, 3, 5)
sns.countplot(x='OverTime', hue='Attrition', data=df, palette='Set2')
plt.title('OverTime vs Attrition')

# 2.6 Years at Company vs Attrition
plt.subplot(2, 3, 6)
sns.boxplot(x='Attrition', y='YearsAtCompany', data=df, palette='Set2')
plt.title('Years at Company vs Attrition')

plt.tight_layout()
plt.show()

# Correlation Heatmap
plt.figure(figsize=(12, 10))
numeric_cols = df.select_dtypes(include=[np.number])
sns.heatmap(numeric_cols.corr(), cmap='coolwarm', fmt='.2f')
plt.title('Correlation Heatmap')
plt.show()


# ==========================================
# 3. Data Preprocessing
# ==========================================
print("\n--- 3. Data Preprocessing ---")
# Drop columns that do not provide predictive value
columns_to_drop = ['EmployeeCount', 'EmployeeNumber', 'Over18', 'StandardHours']
df = df.drop(columns=[col for col in columns_to_drop if col in df.columns], axis=1)

# Encode Categorical Variables
categorical_cols = df.select_dtypes(include=['object']).columns
le = LabelEncoder()

# Save original column names before encoding for SHAP later
feature_names = df.drop('Attrition', axis=1).columns

for col in categorical_cols:
    df[col] = le.fit_transform(df[col])
# Now 'Attrition' is 1 for Yes, 0 for No

# Split into Features (X) and Target (y)
X = df.drop('Attrition', axis=1)
y = df['Attrition']

# Handle Class Imbalance using SMOTE
print("Original class distribution:\n", y.value_counts())
smote = SMOTE(random_state=42)
X_resampled, y_resampled = smote.fit_resample(X, y)
print("\nResampled class distribution (after SMOTE):\n", y_resampled.value_counts())

# Train/Test Split
X_train, X_test, y_train, y_test = train_test_split(X_resampled, y_resampled, test_size=0.2, random_state=42)

# Feature Scaling
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)


# ==========================================
# 4. Model Building
# ==========================================
print("\n--- 4. Model Building ---")

# 4.1 Logistic Regression
log_reg = LogisticRegression(random_state=42, max_iter=1000)
log_reg.fit(X_train_scaled, y_train)
y_pred_log = log_reg.predict(X_test_scaled)
y_pred_proba_log = log_reg.predict_proba(X_test_scaled)[:, 1]

# 4.2 Decision Tree Classifier
dt_classifier = DecisionTreeClassifier(random_state=42, max_depth=5)
dt_classifier.fit(X_train_scaled, y_train)
y_pred_dt = dt_classifier.predict(X_test_scaled)
y_pred_proba_dt = dt_classifier.predict_proba(X_test_scaled)[:, 1]


# ==========================================
# 5. Model Evaluation
# ==========================================
print("\n--- 5. Model Evaluation ---")

def evaluate_model(y_true, y_pred, y_pred_proba, model_name):
    print(f"\n--- {model_name} ---")
    print("Confusion Matrix:\n", confusion_matrix(y_true, y_pred))
    print("\nClassification Report:\n", classification_report(y_true, y_pred))
    print("ROC-AUC Score:", round(roc_auc_score(y_true, y_pred_proba), 4))

evaluate_model(y_test, y_pred_log, y_pred_proba_log, "Logistic Regression")
evaluate_model(y_test, y_pred_dt, y_pred_proba_dt, "Decision Tree Classifier")

# Plot ROC Curves
fpr_log, tpr_log, _ = roc_curve(y_test, y_pred_proba_log)
fpr_dt, tpr_dt, _ = roc_curve(y_test, y_pred_proba_dt)

plt.figure(figsize=(8, 6))
plt.plot(fpr_log, tpr_log, label=f'Logistic Regression (AUC = {roc_auc_score(y_test, y_pred_proba_log):.2f})')
plt.plot(fpr_dt, tpr_dt, label=f'Decision Tree (AUC = {roc_auc_score(y_test, y_pred_proba_dt):.2f})')
plt.plot([0, 1], [0, 1], 'k--', label='Random Guess')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curve Comparison')
plt.legend()
plt.show()


# ==========================================
# 6. SHAP Analysis
# ==========================================
print("\n--- 6. SHAP Analysis ---")
# SHAP works excellently with tree-based models like Decision Tree
explainer = shap.TreeExplainer(dt_classifier)
shap_values = explainer.shap_values(X_test_scaled)

# If shap_values is a list (binary classification), select index 1 (positive class)
if isinstance(shap_values, list):
    shap_vals_to_plot = shap_values[1]
else:
    shap_vals_to_plot = shap_values

# Summary Plot
plt.figure(figsize=(10, 8))
plt.title("SHAP Feature Importance (Decision Tree)")
shap.summary_plot(shap_vals_to_plot, X_test_scaled, feature_names=X.columns, show=False)
plt.tight_layout()
plt.show()

print("\nSHAP analysis complete. The plot shows which features most positively or negatively impact the likelihood of attrition.")
