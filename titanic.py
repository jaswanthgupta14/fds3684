# TITANIC DATASET - EDA

# Import libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# 1. Read Dataset
df = pd.read_csv("Titanic-Dataset-selected-columns.csv")

print("First 5 Rows")
print(df.head())

# 2. Basic EDA

print("\nShape:")
print(df.shape)

print("\nColumns:")
print(df.columns)

print("\nDataset Info:")
df.info()

print("\nMissing Values:")
print(df.isnull().sum())

print("\nStatistical Summary:")
print(df.describe())

# 3. Data Visualization

# Age Distribution
plt.figure(figsize=(6,4))
plt.hist(df["Age"].dropna(), bins=20)
plt.title("Age Distribution")
plt.xlabel("Age")
plt.ylabel("Frequency")
plt.show()

# Gender Count
plt.figure(figsize=(6,4))
sns.countplot(x="Sex", data=df)
plt.title("Gender Count")
plt.show()

# Survival Count
plt.figure(figsize=(6,4))
sns.countplot(x="Survived", data=df)
plt.title("Survival Count")
plt.show()

# Correlation Heatmap
plt.figure(figsize=(8,6))
sns.heatmap(df.select_dtypes(include=np.number).corr(),
            annot=True,
            cmap="coolwarm")
plt.title("Correlation Heatmap")
plt.show()

# 4. Attribute Types

print("\nNominal Attributes:")
print("Name, Sex, Ticket, Cabin, Embarked")

print("\nNumeric Attributes:")
print("PassengerId, Age, SibSp, Parch, Fare")

print("\nBinary Attributes:")
print("Survived, Sex")

print("\nOrdinal Attribute:")
print("Pclass")

# 5. Nominal Dissimilarity
# Using first two passengers from dataset

nominal = df[["Sex", "Embarked"]].dropna()

person1 = nominal.iloc[0]
person2 = nominal.iloc[1]

mismatch = sum(a != b for a, b in zip(person1, person2))
dissimilarity = mismatch / len(person1)

print("\nPerson 1:")
print(person1)

print("\nPerson 2:")
print(person2)

print("\nNominal Dissimilarity =", dissimilarity)

# 6. Numeric Dissimilarity
# Using first two passengers from dataset

numeric = df[["Age", "Fare"]].dropna()

p1 = numeric.iloc[0].values
p2 = numeric.iloc[1].values

distance = np.linalg.norm(p1 - p2)

print("\nPassenger 1 (Age, Fare):", p1)
print("Passenger 2 (Age, Fare):", p2)

print("Numeric Dissimilarity (Euclidean Distance) =", distance)