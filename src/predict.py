from pathlib import Path

import joblib
import pandas as pd


MODEL_PATH = Path("models/best_model.joblib")


def main():
    model = joblib.load(MODEL_PATH)

    sample_customer = pd.DataFrame(
        [
            {
                "age": 29,
                "gender": "Female",
                "tenure_months": 7,
                "monthly_charges": 86.50,
                "total_charges": 605.50,
                "contract_type": "Month-to-month",
                "payment_method": "Electronic check",
                "internet_service": "Fiber optic",
                "support_tickets": 4,
                "late_payments": 2,
                "usage_score": 42.0,
            }
        ]
    )

    predicted_class = model.predict(sample_customer)[0]
    churn_probability = model.predict_proba(sample_customer)[0, 1]
    label = "Churn" if predicted_class == 1 else "No Churn"

    print(f"Predicted churn class: {label} ({predicted_class})")
    print(f"Churn probability: {churn_probability:.4f}")


if __name__ == "__main__":
    main()
