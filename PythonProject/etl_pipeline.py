import pandas as pd
import numpy as np

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, LabelEncoder

# =========================
# LOAD DATASET
# =========================

print("Loading Dataset...")

df = pd.read_csv("data.csv")

print("\nOriginal Dataset:")
print(df.head())

# =========================
# HANDLE MISSING VALUES
# =========================

numerical_cols = df.select_dtypes(include=['int64', 'float64']).columns
categorical_cols = df.select_dtypes(include=['object']).columns

# Fill missing numerical values
num_imputer = SimpleImputer(strategy='mean')
df[numerical_cols] = num_imputer.fit_transform(df[numerical_cols])

# Fill missing categorical values
cat_imputer = SimpleImputer(strategy='most_frequent')
df[categorical_cols] = cat_imputer.fit_transform(df[categorical_cols])

print("\nMissing values handled!")

# =========================
# ENCODE CATEGORICAL DATA
# =========================

label_encoders = {}

for col in categorical_cols:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    label_encoders[col] = le

print("\nCategorical data encoded!")

# =========================
# FEATURE SCALING
# =========================

scaler = StandardScaler()

df[numerical_cols] = scaler.fit_transform(df[numerical_cols])

print("\nFeature scaling completed!")

# =========================
# SAVE PROCESSED DATA
# =========================

df.to_csv("processed_data.csv", index=False)

print("\nProcessed dataset saved successfully!")

print("\nFinal Dataset:")
print(df.head())

print("\nETL Pipeline Completed Successfully!")