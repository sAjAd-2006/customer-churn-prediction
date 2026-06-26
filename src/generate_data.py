from pathlib import Path

import numpy as np
import pandas as pd


RANDOM_SEED = 42
N_CUSTOMERS = 1500
DATA_PATH = Path("data/customer_churn.csv")


def sigmoid(values):
    return 1 / (1 + np.exp(-values))


def generate_customer_churn_data(n_customers=N_CUSTOMERS, random_seed=RANDOM_SEED):
    rng = np.random.default_rng(random_seed)

    customer_id = [f"CUST-{i:05d}" for i in range(1, n_customers + 1)]
    age = rng.integers(18, 76, size=n_customers)
    gender = rng.choice(["Female", "Male"], size=n_customers)
    tenure_months = rng.integers(1, 73, size=n_customers)
    contract_type = rng.choice(
        ["Month-to-month", "One year", "Two year"],
        size=n_customers,
        p=[0.52, 0.28, 0.20],
    )
    payment_method = rng.choice(
        ["Electronic check", "Credit card", "Bank transfer", "Mailed check"],
        size=n_customers,
        p=[0.36, 0.27, 0.25, 0.12],
    )
    internet_service = rng.choice(
        ["Fiber optic", "DSL", "No"],
        size=n_customers,
        p=[0.46, 0.42, 0.12],
    )

    base_charge = np.select(
        [internet_service == "Fiber optic", internet_service == "DSL", internet_service == "No"],
        [72, 52, 28],
    )
    monthly_charges = np.clip(base_charge + rng.normal(0, 12, size=n_customers), 18, 120).round(2)
    total_charges = (monthly_charges * tenure_months * rng.normal(1.0, 0.05, size=n_customers)).round(2)

    support_tickets = rng.poisson(lam=1.2, size=n_customers)
    late_payments = rng.poisson(lam=0.8, size=n_customers)
    usage_score = np.clip(rng.normal(68, 18, size=n_customers), 1, 100).round(1)

    churn_score = (
        -1.15
        + 1.25 * (tenure_months <= 12)
        - 0.75 * (tenure_months >= 36)
        + 1.05 * (contract_type == "Month-to-month")
        - 0.55 * (contract_type == "Two year")
        + 0.34 * support_tickets
        + 0.48 * late_payments
        - 0.025 * usage_score
        + 0.35 * (payment_method == "Electronic check")
        + 0.20 * (internet_service == "Fiber optic")
    )
    churn_probability = sigmoid(churn_score)
    churn = rng.binomial(1, churn_probability)

    return pd.DataFrame(
        {
            "customer_id": customer_id,
            "age": age,
            "gender": gender,
            "tenure_months": tenure_months,
            "monthly_charges": monthly_charges,
            "total_charges": total_charges,
            "contract_type": contract_type,
            "payment_method": payment_method,
            "internet_service": internet_service,
            "support_tickets": support_tickets,
            "late_payments": late_payments,
            "usage_score": usage_score,
            "churn": churn,
        }
    )


def main():
    DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    data = generate_customer_churn_data()
    data.to_csv(DATA_PATH, index=False)

    print(f"Dataset saved to {DATA_PATH}")
    print(f"Dataset shape: {data.shape}")
    print("Churn distribution:")
    print(data["churn"].value_counts(normalize=True).rename("proportion").round(3))


if __name__ == "__main__":
    main()
