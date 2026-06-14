import os
import warnings
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")


df = pd.read_csv(r"C:\Users\User\Desktop\AI PROJECT\creditcard.csv")

print(df.shape)
print(df.dtypes)
print(df.describe())

print(df.isnull().sum())
df.dropna(inplace=True)

print(f"Duplicates: {df.duplicated().sum()}")
df.drop_duplicates(inplace=True)
df.reset_index(drop=True, inplace=True)

print(df["Class"].value_counts())

scaler = StandardScaler()
df["Amount"] = scaler.fit_transform(df[["Amount"]])
df["Time"]   = scaler.fit_transform(df[["Time"]])

non_numeric = df.select_dtypes(exclude=[np.number]).columns.tolist()
if non_numeric:
    for col in non_numeric:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df.dropna(inplace=True)

df = df[df["Class"].isin([0, 1])]

print(df.shape)
print(df.isnull().sum().sum())

df.to_csv("cleaned_data.csv", index=False)
print("Saved: cleaned_data.csv")