
import pandas as pd
import joblib

df = pd.read_csv("credit_risk_dataset.csv")
X = df.drop("loan_status", axis=1)

feature_names = joblib.load("feature_names.pkl")

categorical_cols = [
    "person_home_ownership",
    "loan_intent",
    "loan_grade",
    "cb_person_default_on_file"
]

# Original training preprocessing
training_encoded = pd.get_dummies(
    X,
    columns=categorical_cols,
    drop_first=True
).reindex(columns=feature_names)

# Corrected inference preprocessing
inference_encoded = pd.get_dummies(
    X,
    columns=categorical_cols,
    drop_first=False
).reindex(columns=feature_names, fill_value=0)

# Compare both encoded datasets
pd.testing.assert_frame_equal(
    training_encoded,
    inference_encoded,
    check_dtype=False
)

print("PASS: Training and inference encoding match.")
print("Number of samples tested:", len(X))
print("Number of features:", len(feature_names))
