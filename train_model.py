# ----------------------------------------------------------------------
# 🤖 Fake Profile Detection AI Model - Now Includes ANN Neural Network
# ----------------------------------------------------------------------

# 1. SETUP AND DATA LOADING
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import accuracy_score, classification_report, roc_curve, auc, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import xgboost as xgb
from sklearn.svm import SVC

# ANN imports
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout

FILE_NAME = 'test.csv'

# Column name mappings
CLEAN_NAMES = {
    'profile pic': 'profile_pic', 
    'nums/length username': 'username_num_ratio', 
    'fullname words': 'fullname_words', 
    'nums/length fullname': 'fullname_num_ratio', 
    'name==username': 'name_is_username', 
    'description length': 'description_length', 
    'external URL': 'has_external_url', 
    'private': 'is_private', 
    '#posts': 'posts', 
    '#followers': 'followers', 
    '#follows': 'follows',
    'fake': 'is_fake'
}

# Load data
try:
    df = pd.read_csv(FILE_NAME)
    print(f"✅ Data loaded successfully from {FILE_NAME}. Shape: {df.shape}")

    df.rename(columns=CLEAN_NAMES, inplace=True)

except FileNotFoundError:
    print(f"❌ Error: File '{FILE_NAME}' not found.")
    exit()

print("\n--- Data Info ---")
df.info()
print("\nFirst 5 rows:")
print(df.head())

TARGET_COLUMN = 'is_fake'
FEATURES = list(CLEAN_NAMES.values())
FEATURES.remove(TARGET_COLUMN)

# Handle missing values
for col in FEATURES:
    if df[col].isnull().any():
        df[col] = df[col].fillna(df[col].median())
        print(f"Filled missing values in '{col}' with median.")

X = df[FEATURES]
y = df[TARGET_COLUMN]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

# Scaling
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# =====================================================================
# 4. MODEL TRAINING – Classical ML Models
# =====================================================================

models = {
    'Random Forest': RandomForestClassifier(n_estimators=150, max_depth=10, random_state=42),
    'Gradient Boosting': GradientBoostingClassifier(n_estimators=150, learning_rate=0.1, max_depth=3, random_state=42),
    'XGBoost': xgb.XGBClassifier(objective='binary:logistic', n_estimators=150, eval_metric='logloss', random_state=42),
    'SVM (RBF)': SVC(kernel='rbf', probability=True, C=1.0, random_state=42)
}

results = {}
accuracies = {}
best_model_name = None
best_classifier = None
best_accuracy = 0.0

# Train traditional ML models
for name, model in models.items():
    print(f"\n--- Training {name} ---")

    model.fit(X_train_scaled, y_train)
    y_pred = model.predict(X_test_scaled)

    accuracy = accuracy_score(y_test, y_pred)
    accuracies[name] = accuracy

    print(f"Accuracy: {accuracy:.4f}")
    print(classification_report(y_test, y_pred))

    # Track best model
    if accuracy > best_accuracy:
        best_accuracy = accuracy
        best_model_name = name
        best_classifier = model

    # AUC for ROC curve
    y_proba = model.predict_proba(X_test_scaled)[:, 1]
    fpr, tpr, _ = roc_curve(y_test, y_proba)
    roc_auc = auc(fpr, tpr)
    results[name] = (fpr, tpr, roc_auc)

# =====================================================================
# 4b. ANN MODEL (Neural Network)
# =====================================================================

print("\n--- Training ANN Neural Network ---")

ann = Sequential([
    Dense(64, activation='relu', input_shape=(X_train_scaled.shape[1],)),
    Dropout(0.3),
    Dense(32, activation='relu'),
    Dropout(0.2),
    Dense(16, activation='relu'),
    Dense(1, activation='sigmoid')
])

ann.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

history = ann.fit(
    X_train_scaled, y_train,
    validation_data=(X_test_scaled, y_test),
    epochs=40,
    batch_size=32,
    verbose=1
)

y_pred_ann = (ann.predict(X_test_scaled) > 0.5).astype(int)
ann_accuracy = accuracy_score(y_test, y_pred_ann)

print(f"\nANN Accuracy: {ann_accuracy:.4f}")
print("\nClassification Report (ANN):")
print(classification_report(y_test, y_pred_ann))

accuracies['ANN'] = ann_accuracy

# ROC for ANN
y_proba_ann = ann.predict(X_test_scaled).ravel()
fpr_ann, tpr_ann, _ = roc_curve(y_test, y_proba_ann)
roc_auc_ann = auc(fpr_ann, tpr_ann)
results['ANN'] = (fpr_ann, tpr_ann, roc_auc_ann)

# Check if ANN beats others
if ann_accuracy > best_accuracy:
    best_accuracy = ann_accuracy
    best_model_name = 'ANN'
    best_classifier = ann

# =====================================================================
# 5. GRAPHICAL OUTPUT
# =====================================================================

print("\n--- Generating Graphs ---")
plt.style.use('seaborn-v0_8-whitegrid')

# ROC Curve
plt.figure(figsize=(10, 7))
for name, (fpr, tpr, roc_auc) in results.items():
    plt.plot(fpr, tpr, label=f"{name} (AUC={roc_auc:.4f})")

plt.plot([0, 1], [0, 1], "k--")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve Comparison")
plt.legend()
plt.grid(True)
plt.show()

# Accuracy Bar Chart
plt.figure(figsize=(9, 6))
colors = ['green' if name == best_model_name else 'skyblue' for name in accuracies.keys()]

sns.barplot(x=list(accuracies.keys()), y=list(accuracies.values()), palette=colors)
plt.axhline(0.90, color='red', linestyle='--', label="Target 90%")
plt.title("Model Accuracy Comparison")
plt.ylabel("Accuracy")
plt.xticks(rotation=20)
plt.legend()
plt.show()

# Confusion Matrix for Best Model
y_pred_best = (
    best_classifier.predict(X_test_scaled)
    if best_model_name != "ANN"
    else (best_classifier.predict(X_test_scaled) > 0.5).astype(int)
)

cm = confusion_matrix(y_test, y_pred_best)

plt.figure(figsize=(7, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['Real (0)', 'Fake (1)'],
            yticklabels=['Real (0)', 'Fake (1)'])
plt.title(f"Confusion Matrix - Best Model: {best_model_name}")
plt.ylabel("True")
plt.xlabel("Predicted")
plt.show()

# =====================================================================
# 6. FINAL SUMMARY
# =====================================================================

print("\n=============================================")
print("          FINAL MODEL PERFORMANCE SUMMARY")
print("=============================================")
print(f"Best Model: {best_model_name}")
print(f"Highest Accuracy: {best_accuracy:.4f}")

if best_accuracy >= 0.90:
    print("\n🎉 SUCCESS! Model achieved 90%+ accuracy!")
else:
    print("\n⚠ Accuracy below 90% — consider tuning ANN or XGBoost.")

print("=============================================")

# =====================================================================
# 6.5 SAVE BEST MODEL + SCALER
# =====================================================================
import joblib

print("\n--- Saving Best Model ---")

# Save scaler
joblib.dump(scaler, "scaler.pkl")
print("Scaler saved as scaler.pkl")

if best_model_name == "ANN":
    best_classifier.save("best_ann_model.h5")
    print("ANN model saved as best_ann_model.h5")
else:
    joblib.dump(best_classifier, "best_model.pkl")
    print(f"{best_model_name} saved as best_model.pkl")

# =====================================================================
# 7. INTERACTIVE PREDICTION FUNCTION
# =====================================================================
def predict_profile_status(model, feature_names, scaler):
    print("\n\n=============================================")
    print(f" INTERACTIVE PREDICTION — Model: {best_model_name}")
    print("=============================================\n")

    print("Enter profile details clearly as shown below:")
    print("---------------------------------------------------")
    print("NOTE: Enter only numbers (no commas, no text).")
    print("---------------------------------------------------\n")

    PROMPTS = {
        'profile_pic': "Does the profile have a profile picture? (1 = Yes, 0 = No): ",
        'username_num_ratio': "Number ratio in username (e.g., 0.0 to 1.0): ",
        'fullname_words': "How many words are in the full name? (e.g., 2): ",
        'fullname_num_ratio': "Number ratio in full name (0.0 if none): ",
        'name_is_username': "Is full name same as username? (1 = Yes, 0 = No): ",
        'description_length': "Bio/description length (0–200): ",
        'has_external_url': "Does the profile have an external URL? (1 = Yes, 0 = No): ",
        'is_private': "Is the account private? (1 = Yes, 0 = No): ",
        'posts': "Number of posts: ",
        'followers': "Number of followers: ",
        'follows': "Number of accounts followed: "
    }

    profile_data = {}

    for feature in feature_names:
        while True:
            try:
                value = float(input(PROMPTS[feature]))
                profile_data[feature] = value
                break
            except ValueError:
                print("❌ Invalid input! Please enter a valid number.\n")

    input_df = pd.DataFrame([profile_data], columns=feature_names)
    input_scaled = scaler.transform(input_df)

    if best_model_name == "ANN":
        prediction = (model.predict(input_scaled) > 0.5).astype(int)[0][0]
        probability = model.predict(input_scaled)[0][0]
    else:
        prediction = model.predict(input_scaled)[0]
        probability = model.predict_proba(input_scaled)[0][1]

    print("\n=============================================")
    print("               PREDICTION RESULT")
    print("=============================================")

    if prediction == 1:
        print("🚨 The profile is predicted to be **FAKE**")
    else:
        print("✅ The profile is predicted to be **REAL**")

    print(f"Confidence Score (probability of being FAKE): {probability:.4f}")
    print("=============================================")

# Run interactive prediction
predict_profile_status(best_classifier, FEATURES, scaler)
