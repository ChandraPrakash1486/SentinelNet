"""AI-Powered Network Intrusion Detection System (NIDS)

Transparency Note: Portions of this codebase were generated with AI assistance
and manually reviewed, adapted, and validated by the author.
License: MIT
"""



import pandas as pd
import numpy as np
import glob
import os

# Scikit-Learn modules for preprocessing and feature selection
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.feature_selection import mutual_info_classif
# from sklearn.ensemble import RandomForestClassifier # Removed
import xgboost as xgb # Added for XGBoost


# Visualization
import matplotlib.pyplot as plt
import seaborn as sns

# Suppress warnings for cleaner notebook output
import warnings
warnings.filterwarnings('ignore')

import glob
import os
import pandas as pd
from google.colab import drive

import glob
import os

# Uses DATASET_DIR env var if set; otherwise looks in a local './data' folder
folder_path = os.getenv('DATASET_DIR', './data')
csv_files = glob.glob(os.path.join(folder_path, '*.csv'))

if not csv_files:
  raise FileNotFoundError(
      f"No CSV files found in '{folder_path}'. "
      "Place the CICIDS2017 CSV files in './data' or set DATASET_DIR."
  )

print(f'Found {len(csv_files)} CSV files.')

# 3. Read and combine all CSVs into a single DataFrame
df_list = [pd.read_csv(file) for file in csv_files]
df = pd.concat(df_list, ignore_index=True)

# 4. Strip leading/trailing whitespace from CICIDS2017 column names
df.columns = df.columns.str.strip()

print('Combined dataset shape:', df.shape)
df.head()

# Strip leading/trailing spaces from column names
df.columns = df.columns.str.strip()

# Replace infinite values with NaN
df.replace([np.inf, -np.inf], np.nan, inplace=True)

# Drop rows with missing values
# Alternatively, you could impute these, but dropping is standard for this dataset given its size
df.dropna(inplace=True)

# Drop duplicate rows to prevent data leakage and bias
df.drop_duplicates(inplace=True)

print(f"Shape after cleaning: {df.shape}")

# For Binary classification (Optional, but highly recommended for a baseline model)
encoder = LabelEncoder()
df['Label_Binary'] = df['Label'].apply(lambda x: 0 if x == 'BENIGN' else 1)

# Separate features (X) and target (y)
X = df.drop(columns=['Label', 'Label_Binary'])
y = df['Label_Binary']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

scaler = StandardScaler()

# Fit on training set only, then transform both
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Convert back to DataFrames to retain column names for feature selection
X_train = pd.DataFrame(X_train_scaled, columns=X.columns)
X_test = pd.DataFrame(X_test_scaled, columns=X.columns)

# Find columns with only one unique value
constant_columns = [col for col in X_train.columns if X_train[col].nunique() <= 1]
print(f"Dropping constant columns: {constant_columns}")

X_train.drop(columns=constant_columns, inplace=True)
X_test.drop(columns=constant_columns, inplace=True)

# Create correlation matrix
corr_matrix = X_train.corr().abs()

# Select upper triangle of correlation matrix
upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))

# Find features with correlation greater than 0.95
to_drop = [column for column in upper.columns if any(upper[column] > 0.95)]
print(f"Dropping highly correlated columns: {len(to_drop)} features")

X_train.drop(columns=to_drop, inplace=True)
X_test.drop(columns=to_drop, inplace=True)

# Train a quick XGBoost Classifier to find feature importances
xgb_feat_imp_model = xgb.XGBClassifier(n_estimators=50, random_state=42, n_jobs=-1, use_label_encoder=False, eval_metric='logloss')
xgb_feat_imp_model.fit(X_train, y_train)

# Get feature importances
importances = pd.Series(xgb_feat_imp_model.feature_importances_, index=X_train.columns)
importances_sorted = importances.sort_values(ascending=False)

# Plot the top 20 features
plt.figure(figsize=(10, 6))
importances_sorted.head(20).plot(kind='barh')
plt.title('Top 20 Most Important Features (XGBoost)')
plt.gca().invert_yaxis()
plt.show()

# Keep only the top 'k' features (e.g., top 20)
top_features = importances_sorted.head(20).index
X_train_final = X_train[top_features]
X_test_final = X_test[top_features]

import xgboost as xgb
from sklearn.metrics import classification_report, confusion_matrix, average_precision_score

# 1. Calculate the exact class imbalance
# Assuming y_train is your label column (0 for normal, 1 for anomaly)
normal_count = (y_train == 0).sum()
anomaly_count = (y_train == 1).sum()
imbalance_ratio = normal_count / anomaly_count

print(f"Calculated scale_pos_weight: {imbalance_ratio:.2f}")

# 2. Initialize the XGBClassifier with the magic parameter
xgb_model = xgb.XGBClassifier(
    scale_pos_weight=imbalance_ratio, # This fixes the imbalance!
    max_depth=4,                      # Keep trees shallow so it doesn't overfit
    learning_rate=0.1,
    n_estimators=100,
    random_state=42,
    n_jobs=-1                         # Use all Colab CPU cores
)

# 3. Train the model
print("Training XGBoost...")
xgb_model.fit(X_train, y_train)

# 4. Predict and evaluate
y_pred_xgb = xgb_model.predict(X_test)

print("\n--- XGBoost Classification Report ---")
print(classification_report(y_test, y_pred_xgb))

print("\n--- PR-AUC Score ---")
pr_auc_xgb = average_precision_score(y_test, y_pred_xgb)
print(f"PR-AUC: {pr_auc_xgb:.4f}")

# 1. Drop the cheating column from BOTH your train and test sets
# (Replace 'X_train' and 'X_test' with whatever your feature dataframes are named)
X_train_honest = X_train.drop(columns=['URG Flag Count'])
X_test_honest = X_test.drop(columns=['URG Flag Count'])

# 2. Re-initialize the XGBClassifier (Keeping our balance fix!)
xgb_honest = xgb.XGBClassifier(
    scale_pos_weight=imbalance_ratio,
    max_depth=4,
    learning_rate=0.1,
    n_estimators=100,
    random_state=42,
    n_jobs=-1
)

# 3. Train the model on the honest data
print("Training Honest XGBoost...")
xgb_honest.fit(X_train_honest, y_train)

# 4. Predict and evaluate
y_pred_honest = xgb_honest.predict(X_test_honest)

print("\n--- The REAL XGBoost Classification Report ---")
print(classification_report(y_test, y_pred_honest))

import matplotlib.pyplot as plt

# Let's see what feature took over the #1 spot!
plt.figure(figsize=(10, 6))
xgb.plot_importance(xgb_honest, max_num_features=10, importance_type='gain')
plt.title("XGBoost Feature Importances (Without URG Flag)")
plt.show()



# 1. Drop the new crutch from our already-honest dataset
# Make sure the column name matches exactly!
X_train_hardmode = X_train_honest.drop(columns=['Packet Length Variance'])
X_test_hardmode = X_test_honest.drop(columns=['Packet Length Variance'])

# 2. Re-initialize the XGBClassifier (Keeping our balance fix!)
xgb_hardmode = xgb.XGBClassifier(
    scale_pos_weight=imbalance_ratio,
    max_depth=4,
    learning_rate=0.1,
    n_estimators=100,
    random_state=42,
    n_jobs=-1
)

# 3. Train the model on the hard-mode data
print("Training Hard-Mode XGBoost...")
xgb_hardmode.fit(X_train_hardmode, y_train)

# 4. Predict and evaluate
y_pred_hardmode = xgb_hardmode.predict(X_test_hardmode)

print("\n--- The HARD MODE Classification Report ---")
print(classification_report(y_test, y_pred_hardmode))

# 5. Let's see who the new boss is
import matplotlib.pyplot as plt
plt.figure(figsize=(10, 6))
xgb.plot_importance(xgb_hardmode, max_num_features=10, importance_type='gain')
plt.title("XGBoost Feature Importances (Hard Mode)")
plt.show()

from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt

# Generate the confusion matrix
cm = confusion_matrix(y_test, y_pred_xgb)

# Plot the confusion matrix
fig, ax = plt.subplots(figsize=(8, 6))
# For multi-class, use display_labels=encoder.classes_
disp = ConfusionMatrixDisplay(confusion_matrix=cm)
disp.plot(cmap=plt.cm.Blues, ax=ax, values_format='d')

plt.title('Random Forest Confusion Matrix')
plt.show()

from sklearn.ensemble import IsolationForest
from sklearn.metrics import classification_report, accuracy_score

# Initialize the Isolation Forest model
# contamination: The proportion of outliers in the data set. This is important for setting the decision threshold.
# random_state: Ensures reproducibility
iso_forest_model = IsolationForest(random_state=42, contamination=0.2) # Assuming 1% anomalies

print("Training the Isolation Forest model...")

# Fit the model on the training data
# Isolation Forest is typically trained on the 'normal' data if available, or on the full dataset to find anomalies.
# For anomaly detection, the 'fit_predict' method can directly return anomaly scores.
iso_forest_model.fit(X_train_final)

print("Training complete!")

# Predict anomalies on the test set
# The predict method returns -1 for outliers and 1 for inliers.
y_pred_iso = iso_forest_model.predict(X_test_final)

# Convert Isolation Forest output (-1, 1) to binary (1, 0) for comparison with y_test
y_pred_iso_binary = np.where(y_pred_iso == -1, 1, 0)

# Calculate overall accuracy
accuracy_iso = accuracy_score(y_test, y_pred_iso_binary)
print(f"Overall Accuracy (Isolation Forest): {accuracy_iso * 100:.2f}%\n")

# Print the detailed classification report
print("Classification Report (Isolation Forest):")
print(classification_report(y_test, y_pred_iso_binary, target_names=['Normal', 'Attack']))

from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt

# Generate the confusion matrix
cm_iso = confusion_matrix(y_test, y_pred_iso_binary)

# Plot the confusion matrix
fig, ax = plt.subplots(figsize=(8, 6))
disp = ConfusionMatrixDisplay(confusion_matrix=cm_iso, display_labels=['Normal', 'Attack'])
disp.plot(cmap=plt.cm.Blues, ax=ax, values_format='d')

plt.title('Isolation Forest Confusion Matrix')
plt.show()

import matplotlib.pyplot as plt

# Plot the top 10 most important features XGBoost used
plt.figure(figsize=(10, 6))
xgb.plot_importance(xgb_model, max_num_features=10, importance_type='gain')
plt.title("XGBoost Feature Importances")
plt.show()

import joblib

# Save the final hardmode XGBoost model
joblib.dump(xgb_hardmode, 'final_xgboost_hardmode.joblib')
print("Model saved as final_xgboost_hardmode.joblib")

# Save the list of features used to train the hardmode model
model_features = X_train_hardmode.columns.tolist()
joblib.dump(model_features, 'model_features.joblib')
print("Model features saved as model_features.joblib")

import joblib

# Save the XGBoost model
joblib.dump(xgb_model, 'xgb_model.joblib')
print("xgb_model saved as xgb_model.joblib")

# Save the Isolation Forest model
joblib.dump(iso_forest_model, 'iso_model.joblib')
print("iso_model saved as iso_model.joblib")

# Save the StandardScaler
joblib.dump(scaler, 'scaler.joblib')
print("scaler saved as scaler.joblib")

# Save the list of top features
joblib.dump(top_features, 'top_features.joblib')
print("top_features saved as top_features.joblib")

import joblib
import pandas as pd
import numpy as np
from google.colab import files

# Fallback: Reconstruct X_test and y_test if they are not in the namespace
if 'X_test' not in globals() or 'y_test' not in globals():
    print("Rebuilding test sets from the cleaned dataset...")
    # 1. If df isn't in memory, reload from the dataset
    if 'df' not in globals():
        import glob
        import os
        folder_path = '/content/drive/MyDrive/NIDS_Project/dataset'
        csv_files = glob.glob(os.path.join(folder_path, '*.csv'))
        df_list = [pd.read_csv(file) for file in csv_files]
        df = pd.concat(df_list, ignore_index=True)
        df.columns = df.columns.str.strip()
        df.replace([np.inf, -np.inf], np.nan, inplace=True)
        df.dropna(inplace=True)
        df.drop_duplicates(inplace=True)

    # 2. Re-create labels and splits
    df['Label_Binary'] = df['Label'].apply(lambda x: 0 if x == 'BENIGN' else 1)
    X_raw = df.drop(columns=['Label', 'Label_Binary'])
    y_raw = df['Label_Binary']

    from sklearn.model_selection import train_test_split
    _, X_test_raw, _, y_test = train_test_split(X_raw, y_raw, test_size=0.2, random_state=42, stratify=y_raw)

    # 3. Scale features using the saved Scaler
    scaler = joblib.load('scaler.joblib')
    X_test_scaled = scaler.transform(X_test_raw)
    X_test = pd.DataFrame(X_test_scaled, columns=X_raw.columns)

# Load your exact 20 feature names
top_features = list(joblib.load('top_features.joblib'))

# Extract and filter down to top features
if not isinstance(X_test, pd.DataFrame):
  X_test_df = pd.DataFrame(X_test, columns=top_features)
else:
  X_test_df = X_test[top_features]

# Reset indices of both to make sure they align perfectly
X_test_df = X_test_df.reset_index(drop=True)
y_test_reset = y_test.reset_index(drop=True)

# Extract 10 normal (0) and 10 attack (1) flows using the aligned indexes
normal_rows = X_test_df[y_test_reset == 0].head(10)
attack_rows = X_test_df[y_test_reset == 1].head(10)

test_samples = pd.concat([normal_rows, attack_rows], ignore_index=True)
test_samples.to_csv('test_samples.csv', index=False)

print(f'Saved test_samples.csv with shape {test_samples.shape}')
files.download('test_samples.csv')