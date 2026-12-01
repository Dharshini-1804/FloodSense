
import pandas as pd

# Load datasets
events = pd.read_csv("data/floodevents_indofloods.csv")
precipitation = pd.read_csv("data/precipitation_variables_indofloods.csv")
catchment = pd.read_csv("data/catchment_characteristics_indofloods.csv")

# Extract gauge ID
events["GaugeID"] = events["EventID"].str.rsplit("-", n=1).str[0]

# Combine datasets
df = events.merge(
    precipitation,
    on="EventID",
    validate="one_to_one"
)

df = df.merge(
    catchment,
    on="GaugeID",
    how="left",
    validate="many_to_one"
)

# Remove columns that could leak the target
leakage_columns = [
    "Recession Time (day)"
]

df = df.drop(columns=leakage_columns, errors="ignore")

# Save combined dataset
df.to_csv("data/floodsense_combined.csv", index=False)

print("Combined dataset created!")
print("Shape:", df.shape)
print("\nFlood Type Distribution:")
print(df["Flood Type"].value_counts())
