
import pandas as pd

from sklearn.model_selection import GroupShuffleSplit
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score
)

# Load dataset
df = pd.read_csv("data/floodsense_combined.csv")

target = "Flood Type"
group_column = "GaugeID"

# Remove leakage columns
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
X = X.dropna(axis=1, how="all")

y = df[target]
groups = df[group_column]

# Keep valid rows
valid = y.notna() & groups.notna()
X = X.loc[valid]
y = y.loc[valid]
groups = groups.loc[valid]

# Same train-test split as FloodSense
splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.20,
    random_state=42
)

train_index, test_index = next(
    splitter.split(X, y, groups=groups)
)

y_train = y.iloc[train_index]
y_test = y.iloc[test_index]

# Majority-class baseline
baseline = DummyClassifier(strategy="most_frequent")
baseline.fit(X.iloc[train_index], y_train)

predictions = baseline.predict(X.iloc[test_index])

print("\n========== BASELINE EVALUATION ==========")

print(f"\nAccuracy: {accuracy_score(y_test, predictions) * 100:.2f}%")

print("\nClassification Report:")
print(classification_report(y_test, predictions, zero_division=0))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, predictions))

print("\nBaseline model always predicts:", baseline.classes_[0])
