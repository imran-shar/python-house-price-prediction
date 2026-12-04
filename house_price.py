#!/usr/bin/env python3
"""House Price Prediction — Day 16.

Predict a house price (in PKR lakh) from its area, number of bedrooms
and age, using linear regression trained on a small built-in dataset.

The regression is implemented from scratch with the normal equations —
no machine-learning library, no download: pure Python standard library.

How it works
------------
price = intercept + w_area * area + w_bedrooms * bedrooms + w_age * age

The weights are found by solving the normal equations
(X^T X) w = X^T y with Gaussian elimination. The dataset is 24 houses
(area 850–3200 sq ft, 2–5 bedrooms, 0–20 years old, price 63–215 lakh).

Usage
-----
    python house_price.py --area 1500 --bedrooms 3 --age 5
    python house_price.py --demo        # a few sample predictions
    python house_price.py --evaluate    # MAE / RMSE / R-squared on a test split
    python house_price.py --coefficients
"""

import argparse
import random
import sys

# (area_sqft, bedrooms, age_years, price_lakh)
HOUSES = [
    (900, 2, 2, 67.8),
    (1100, 2, 5, 83.0),
    (1200, 3, 1, 95.4),
    (1350, 3, 8, 105.7),
    (1500, 3, 5, 109.0),
    (1600, 4, 3, 128.2),
    (1750, 3, 12, 115.3),
    (1800, 4, 6, 138.4),
    (2000, 4, 2, 146.8),
    (2100, 4, 10, 142.0),
    (2200, 5, 4, 166.6),
    (2400, 4, 15, 157.0),
    (2500, 5, 7, 181.8),
    (2600, 5, 1, 183.4),
    (2800, 5, 9, 194.6),
    (3000, 5, 12, 200.8),
    (850, 2, 10, 63.5),
    (1000, 2, 0, 83.0),
    (1400, 3, 20, 93.0),
    (1900, 4, 18, 133.2),
    (2300, 4, 0, 167.0),
    (2700, 5, 20, 179.0),
    (3200, 5, 5, 215.0),
    (950, 3, 15, 79.5),
]

FEATURE_NAMES = ("area_sqft", "bedrooms", "age_years")


def validate_inputs(area, bedrooms, age):
    """Check one house description; raise ValueError on bad input."""
    if not isinstance(area, (int, float)) or isinstance(area, bool):
        raise ValueError("area must be a number")
    if area <= 0:
        raise ValueError("area must be greater than 0 sq ft")
    if not isinstance(bedrooms, int) or isinstance(bedrooms, bool):
        raise ValueError("bedrooms must be a whole number")
    if bedrooms < 1 or bedrooms > 10:
        raise ValueError("bedrooms must be between 1 and 10")
    if not isinstance(age, (int, float)) or isinstance(age, bool):
        raise ValueError("age must be a number")
    if age < 0 or age > 100:
        raise ValueError("age must be between 0 and 100 years")


def solve_linear_system(matrix, vector):
    """Solve matrix * x = vector by Gaussian elimination (partial pivoting).

    Returns the solution as a list of floats. Raises ValueError if the
    system has no unique solution.
    """
    n = len(vector)
    aug = [list(matrix[i]) + [vector[i]] for i in range(n)]
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(aug[r][col]))
        if abs(aug[pivot][col]) < 1e-12:
            raise ValueError("system has no unique solution")
        aug[col], aug[pivot] = aug[pivot], aug[col]
        for row in range(col + 1, n):
            factor = aug[row][col] / aug[col][col]
            for k in range(col, n + 1):
                aug[row][k] -= factor * aug[col][k]
    solution = [0.0] * n
    for i in range(n - 1, -1, -1):
        total = aug[i][n] - sum(aug[i][j] * solution[j] for j in range(i + 1, n))
        solution[i] = total / aug[i][i]
    return solution


def train_model(rows):
    """Fit linear regression on rows of (area, bedrooms, age, price).

    Returns a model dict: {"coefficients": [intercept, w_area, w_bed,
    w_age], "n": number of training rows}.
    """
    if len(rows) < 5:
        raise ValueError("need at least 5 houses to train")
    # Design matrix with an intercept column, then X^T X and X^T y.
    dim = 4
    xtx = [[0.0] * dim for _ in range(dim)]
    xty = [0.0] * dim
    for area, bedrooms, age, price in rows:
        x = [1.0, float(area), float(bedrooms), float(age)]
        for i in range(dim):
            xty[i] += x[i] * price
            for j in range(dim):
                xtx[i][j] += x[i] * x[j]
    coefficients = solve_linear_system(xtx, xty)
    return {"coefficients": coefficients, "n": len(rows)}


def predict(model, area, bedrooms, age):
    """Predict the price (PKR lakh) for one house."""
    validate_inputs(area, bedrooms, age)
    intercept, w_area, w_bed, w_age = model["coefficients"]
    return intercept + w_area * area + w_bed * bedrooms + w_age * age


def split_data(rows, test_size=0.25, seed=42):
    """Deterministic train/test split. Returns (train_rows, test_rows)."""
    if not 0 < test_size < 1:
        raise ValueError("test_size must be between 0 and 1")
    shuffled = list(rows)
    random.Random(seed).shuffle(shuffled)
    cut = int(len(shuffled) * (1 - test_size))
    return shuffled[:cut], shuffled[cut:]


def evaluate(model, rows):
    """Return MAE, RMSE and R-squared of the model on the given rows."""
    if not rows:
        raise ValueError("need at least one row to evaluate")
    errors = [predict(model, a, b, g) - price for a, b, g, price in rows]
    mae = sum(abs(e) for e in errors) / len(errors)
    rmse = (sum(e * e for e in errors) / len(errors)) ** 0.5
    mean_price = sum(price for _, _, _, price in rows) / len(rows)
    total = sum((price - mean_price) ** 2 for _, _, _, price in rows)
    residual = sum(e * e for e in errors)
    r2 = 1.0 - residual / total if total else 0.0
    return {"mae": mae, "rmse": rmse, "r2": r2}


def format_price(price_lakh):
    """Format a price in lakh as a readable PKR string."""
    return f"Rs {price_lakh:,.1f} lakh"


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Predict a house price (PKR lakh) from area, bedrooms and age."
    )
    parser.add_argument("--area", type=float, help="area in square feet")
    parser.add_argument("--bedrooms", type=int, help="number of bedrooms")
    parser.add_argument("--age", type=float, default=0.0, help="age in years")
    parser.add_argument("--demo", action="store_true", help="show sample predictions")
    parser.add_argument("--evaluate", action="store_true", help="show test-set metrics")
    parser.add_argument("--coefficients", action="store_true", help="show learned weights")
    args = parser.parse_args(argv)

    model = train_model(HOUSES)

    if args.coefficients:
        names = ["intercept"] + list(FEATURE_NAMES)
        print("Learned model: price = ", end="")
        print(" + ".join(f"{c:+.4f} * {n}" for c, n in zip(model["coefficients"], names)))
        print(f"Trained on {model['n']} houses.")
        return 0

    if args.evaluate:
        train_rows, test_rows = split_data(HOUSES)
        test_model = train_model(train_rows)
        metrics = evaluate(test_model, test_rows)
        print(f"Test set: {len(test_rows)} houses")
        print(f"MAE:  {metrics['mae']:.2f} lakh")
        print(f"RMSE: {metrics['rmse']:.2f} lakh")
        print(f"R²:   {metrics['r2']:.3f}")
        return 0

    if args.demo:
        samples = [(1200, 3, 5), (2000, 4, 2), (850, 2, 10), (2800, 5, 9)]
        for area, bedrooms, age in samples:
            price = predict(model, area, bedrooms, age)
            print(f"{area} sq ft, {bedrooms} bed, {age} yrs old -> {format_price(price)}")
        return 0

    if args.area is None or args.bedrooms is None:
        parser.print_help()
        print("\nTip: try --demo for sample predictions.")
        return 0

    price = predict(model, args.area, args.bedrooms, args.age)
    print(
        f"Estimated price for {args.area:g} sq ft, "
        f"{args.bedrooms} bed, {args.age:g} yrs old: {format_price(price)}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
