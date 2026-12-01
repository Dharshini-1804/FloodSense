
import pandas as pd

from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    roc_auc_score
)

# Load dataset
df = pd.read_csv("data/floodsense_combined.csv")

# Rainfall features
rainfall_features = [f"T{i}d" for i in range(1, 11)]

X = df[rainfall_features]
y = df["Flood Type"]
groups = df["GaugeID"]

# Remove invalid target/group rows
valid = y.notna() & groups.notna()
X = X.loc[valid]
y = y.loc[valid]
groups = groups.loc[valid]

# Split by gauge
splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.20,
    random_state=42
)

train_idx, test_idx = next(
    splitter.split(X, y, groups=groups)
)

X_train = X.iloc[train_idx]
X_test = X.iloc[test_idx]
y_train = y.iloc[train_idx]
y_test = y.iloc[test_idx]

# Build model
model = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("classifier", RandomForestClassifier(
        n_estimators=300,
        random_state=42,
        class_weight="balanced",
        n_jobs=-1
    ))
])

# Train
print("Training rainfall-only model...")
model.fit(X_train, y_train)

# Evaluate
predictions = model.predict(X_test)

print("\n========== RAINFALL MODEL RESULTS ==========")
print("Accuracy:", round(accuracy_score(y_test, predictions) * 100, 2), "%")
print("Balanced Accuracy:", round(
    balanced_accuracy_score(y_test, predictions) * 100, 2
), "%")

print("\nClassification Report:")
print(classification_report(y_test, predictions, zero_division=0))

print("ROC-AUC:", round(
    roc_auc_score(
        (y_test == "Severe Flood").astype(int),
        model.predict_proba(X_test)[:, list(model.classes_).index("Severe Flood")]
    ), 3
))

print("\nRainfall-only model training completed.")
