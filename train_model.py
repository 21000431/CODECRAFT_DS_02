import pandas as pd
import pickle
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier

# Load dataset
df = pd.read_csv("train.csv")

# -----------------------
# DATA CLEANING
# -----------------------

# Fill missing values properly (NO inplace chaining)
df["Age"] = df["Age"].fillna(df["Age"].median())
df["Embarked"] = df["Embarked"].fillna(df["Embarked"].mode()[0])
df["Fare"] = df["Fare"].fillna(df["Fare"].median())

# -----------------------
# FEATURE ENGINEERING
# -----------------------

# Family size
df["FamilySize"] = df["SibSp"] + df["Parch"] + 1

# Fare groups (safe)
df["FareGroup"] = pd.qcut(
    df["Fare"],
    q=4,
    labels=False,
    duplicates="drop"
)

# Convert categoricals
df["Sex"] = df["Sex"].map({"male": 0, "female": 1})
df["Embarked"] = df["Embarked"].map({"S": 0, "C": 1, "Q": 2})

# -----------------------
# MODEL DATA
# -----------------------

features = [
    "Pclass",
    "Sex",
    "Age",
    "Fare",
    "FamilySize",
    "FareGroup",
    "Embarked"
]

X = df[features]
y = df["Survived"]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Scaling
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)

# Model
model = RandomForestClassifier(
    n_estimators=200,
    random_state=42
)
model.fit(X_train_scaled, y_train)

# -----------------------
# SAVE ARTIFACTS
# -----------------------

with open("model.pkl", "wb") as f:
    pickle.dump(model, f)

with open("scaler.pkl", "wb") as f:
    pickle.dump(scaler, f)

print("Model and scaler saved successfully.")
