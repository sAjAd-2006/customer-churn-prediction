from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler


DATA_PATH = Path("data/customer_churn.csv")
TARGET_COLUMN = "churn"
ID_COLUMN = "customer_id"


def load_and_preprocess_data(data_path=DATA_PATH, test_size=0.2, random_state=42):
    data = pd.read_csv(data_path)

    X = data.drop(columns=[TARGET_COLUMN, ID_COLUMN])
    y = data[TARGET_COLUMN]

    numerical_columns = X.select_dtypes(include=["int64", "float64"]).columns.tolist()
    categorical_columns = X.select_dtypes(include=["object"]).columns.tolist()

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numerical_columns),
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_columns),
        ]
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )

    return X_train, X_test, y_train, y_test, preprocessor
