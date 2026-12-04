# House Price Prediction — Day 16

Predict a house price (in **PKR lakh**) from its area, bedrooms and age,
using linear regression trained on a small built-in dataset of 24 houses.

No machine-learning library, no API key, no download: pure Python
standard library, runs anywhere. The regression is implemented from
scratch with the normal equations and Gaussian elimination.

## How to run

```bash
# Predict one house
python house_price.py --area 1500 --bedrooms 3 --age 5

# Try the built-in examples
python house_price.py --demo

# See the learned weights
python house_price.py --coefficients

# See test-set accuracy (MAE / RMSE / R-squared)
python house_price.py --evaluate
```

Example output:

```
Estimated price for 1500 sq ft, 3 bed, 5 yrs old: Rs 110.5 lakh
```

## How it works

```
price = intercept + w_area * area + w_bedrooms * bedrooms + w_age * age
```

The weights are found by solving the normal equations
`(X^T X) w = X^T y`. On the built-in data the model learns roughly:

- area: **+0.05 lakh per sq ft** (bigger house, higher price)
- bedrooms: **+10 lakh per bedroom**
- age: **−0.6 lakh per year** (older house, lower price)

Test-set accuracy: **R² 0.987**, MAE 3.33 lakh.

## Run the tests

```bash
python -m unittest test_house_price.py -v
```

35 tests: dataset, linear solver, learned weights, prediction sanity
(bigger / more bedrooms = pricier, older = cheaper), input validation,
train/test split, evaluation metrics and the CLI.
