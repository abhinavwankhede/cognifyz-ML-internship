import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
np.random.seed(42)
n_samples = 500

raw_data = {
    "average_cost_two": np.random.randint(200, 3000, size=n_samples).astype(
        float
    ),
    "rating": np.random.uniform(2.0, 5.0, size=n_samples),
    "ambiance": np.random.choice(
        ["Casual", "Fine Dining", "Fast Food", None],
        size=n_samples,
        p=[0.5, 0.2, 0.2, 0.1],
    ),
    "city_zone": np.random.choice(
        ["North", "South", "East", "West"], size=n_samples
    ),
    "cuisine": np.random.choice(
        ["Italian", "Indian", "Mexican", "Chinese"],
        size=n_samples,
        p=[0.4, 0.3, 0.2, 0.1],
    ),  
}
df = pd.DataFrame(raw_data)

df.loc[df["rating"] < 2.5, "average_cost_two"] = np.nan
df["average_cost_two"] = df["average_cost_two"].fillna(
    df["average_cost_two"].median()
)
df["ambiance"] = df["ambiance"].fillna("Unknown")

X = df.drop("cuisine", axis=1)
y = df["cuisine"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_split=0.2, random_state=42, stratify=y
)
numeric_features = ["average_cost_two", "rating"]
categorical_features = ["ambiance", "city_zone"]
preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), numeric_features),
        (
            "cat",
            OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            categorical_features,
        ),
    ]
)
pipeline = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), numeric_features),
        (
            "cat",
            OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            categorical_features,
        ),
    ]
)
X_train_processed = preprocessor.fit_transform(X_train)
X_test_processed = preprocessor.transform(X_test)

model = RandomForestClassifier(
    n_estimators=100, class_weight="balanced", random_state=42
)
model.fit(X_train_processed, y_train)
y_pred = model.predict(X_test_processed)

print("=== CLASSIFICATION REPORT ===")
print(classification_report(y_test, y_pred))