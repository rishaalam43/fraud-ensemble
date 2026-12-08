"""Regenerate the synthetic example files (seeded, standard library only).

    python examples/make_examples.py

transactions.csv      3000 labelled card transactions, about 3% fraud (is_fraud)
new_transactions.csv   300 unlabelled transactions with a txn_id, for fraudscore

Fraud rows are drawn from shifted distributions (larger amounts, night hours,
riskier merchants, bursts of activity, far from home, card not present, young
accounts), but each shift is partial and noisy, so the classes overlap.
"""
import csv
import os
import random

FIELDS = ["amount", "hour", "merchant_risk", "txn_velocity_1h",
          "distance_from_home_km", "card_present", "account_age_days"]
HERE = os.path.dirname(os.path.abspath(__file__))


def transaction(rng: random.Random, fraud: bool) -> dict:
    if fraud:
        amount = rng.lognormvariate(4.2, 1.1)
        hour = rng.randint(0, 5) if rng.random() < 0.45 else int(rng.gauss(14, 4)) % 24
        merchant_risk = rng.betavariate(4, 6)
        velocity = int(rng.expovariate(1 / 3.0))
        distance = rng.lognormvariate(2.7, 1.4)
        card_present = 1 if rng.random() < 0.35 else 0
        age = rng.randint(1, 180) if rng.random() < 0.45 else rng.randint(30, 3650)
    else:
        amount = rng.lognormvariate(3.6, 0.9)
        hour = rng.randint(0, 5) if rng.random() < 0.04 else int(rng.gauss(14, 4)) % 24
        merchant_risk = rng.betavariate(2, 8)
        velocity = int(rng.expovariate(1 / 1.2))
        distance = rng.lognormvariate(1.5, 1.2)
        card_present = 1 if rng.random() < 0.7 else 0
        age = rng.randint(30, 3650)
    return {"amount": round(amount, 2), "hour": hour, "merchant_risk": round(merchant_risk, 3),
            "txn_velocity_1h": velocity, "distance_from_home_km": round(distance, 1),
            "card_present": card_present, "account_age_days": age}


def write(path: str, fields: list, rows: list) -> None:
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    rng = random.Random(2026)
    labelled = []
    for _ in range(3000):
        fraud = rng.random() < 0.03
        row = transaction(rng, fraud)
        row["is_fraud"] = int(fraud)
        labelled.append(row)
    write(os.path.join(HERE, "transactions.csv"), FIELDS + ["is_fraud"], labelled)

    rng = random.Random(7)
    new = []
    for k in range(300):
        row = {"txn_id": f"T{k + 1:05d}"}
        row.update(transaction(rng, rng.random() < 0.03))
        new.append(row)
    write(os.path.join(HERE, "new_transactions.csv"), ["txn_id"] + FIELDS, new)


if __name__ == "__main__":
    main()
