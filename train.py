
import os
import joblib
import pandas as pd
from sklearn.metrics import balanced_accuracy_score

from sklearn.model_selection import GroupShuffleSplit
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score
)

# -----------------------------
# 1. LOAD DATASET
# -----------------------------

DATA_PATH = "data/floodsense_combined.csv"

df = pd.read_csv(DATA_PATH)

print("Dataset shape:", df.shape)

# -----------------------------
# 2. DEFINE TARGET AND GROUP
# -----------------------------

target = "Flood Type"
group_column = "GaugeID"

y = df[target]
groups = df[group_column]

# -----------------------------
# 3. REMOVE LEAKAGE COLUMNS
# -----------------------------

exclude_columns = [
    "EventID",
    "GaugeID",
    target,
    "Start Date",
    "End Date",
    "Peak Flood Level (m)",
    "Peak FL Date",
    "Num Peak FL",
    "Peak Discharge Q (cumec)",
    "Peak Discharge Date",
    "Flood Volume (cumec)",
    "Event Duration (days)",
    "Time to Peak (days)",
    "Recession Time (day)"
]

X = df.drop(columns=exclude_columns, errors="ignore")

# Remove columns containing only missing values
X = X.dropna(axis=1, how="all")

# Remove rows with missing target or group
valid_rows = y.notna() & groups.notna()
X = X.loc[valid_rows].copy()
y = y.loc[valid_rows].copy()
groups = groups.loc[valid_rows].copy()

# -----------------------------
# 4. IDENTIFY FEATURE TYPES
# -----------------------------

numerical_features = X.select_dtypes(include=["number"]).columns.tolist()

categorical_features = X.select_dtypes(
    include=["object", "category", "str"]
).columns.tolist()

print("\nNumerical features:", len(numerical_features))
print("Categorical features:", len(categorical_features))
print("Total features:", len(X.columns))

# -----------------------------
# 5. PREPROCESSING
# -----------------------------

numerical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("num", numerical_pipeline, numerical_features),
    ("cat", categorical_pipeline, categorical_features)
])

# -----------------------------
# 6. BUILD MODEL
# -----------------------------

model = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", RandomForestClassifier(
        n_estimators=300,
        random_state=42,
        class_weight={
    "Flood": 1,
    "Severe Flood": 2
},
        n_jobs=-1
    ))
])

# -----------------------------
# 7. SPLIT BY GAUGE
# -----------------------------

splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.20,
    random_state=42
)

train_index, test_index = next(
    splitter.split(X, y, groups=groups)
)

X_train = X.iloc[train_index]
X_test = X.iloc[test_index]

y_train = y.iloc[train_index]
y_test = y.iloc[test_index]

print("\nTraining events:", len(X_train))
print("Testing events:", len(X_test))
print("Training gauges:", groups.iloc[train_index].nunique())
print("Testing gauges:", groups.iloc[test_index].nunique())

# -----------------------------
# 8. TRAIN MODEL
# -----------------------------

print("\nTraining FloodSense model...")

model.fit(X_train, y_train)

# -----------------------------
# 9. EVALUATE MODEL
# -----------------------------

predictions = model.predict(X_test)
from sklearn.metrics import balanced_accuracy_score
print("Balanced Accuracy:", round(balanced_accuracy_score(y_test, predictions) * 100, 2), "%")

print("\n========== MODEL EVALUATION ==========")

accuracy = accuracy_score(y_test, predictions)
print("Balanced Accuracy:", round(
    balanced_accuracy_score(y_test, predictions) * 100, 2
), "%")

print(f"\nAccuracy: {accuracy * 100:.2f}%")

print("\nClassification Report:")
print(classification_report(y_test, predictions, zero_division=0))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, predictions))

# ROC-AUC
try:
    severe_index = list(model.classes_).index("Severe Flood")
    probabilities = model.predict_proba(X_test)[:, severe_index]

    auc = roc_auc_score(
        (y_test == "Severe Flood").astype(int),
        probabilities
    )

    print(f"\nROC-AUC: {auc:.3f}")

except (ValueError, IndexError):
    print("\nROC-AUC could not be calculated.")

# -----------------------------
# 10. SAVE MODEL
# -----------------------------

os.makedirs("models", exist_ok=True)

joblib.dump({
    "model": model,
    "features": X.columns.tolist(),
    "classes": model.classes_.tolist()
}, "models/floodsense_model.joblib")

print("\nModel saved successfully!")

# FEATURE IMPORTANCE
import pandas as pd

feature_names = model.named_steps["preprocessor"].get_feature_names_out()
importances = model.named_steps["classifier"].feature_importances_

importance_df = pd.DataFrame({
    "Feature": feature_names,
    "Importance": importances
})

importance_df = importance_df.sort_values(
    by="Importance", ascending=False
)

print("\n========== TOP 15 IMPORTANT FEATURES ==========")
print(importance_df.head(15).to_string(index=False))
