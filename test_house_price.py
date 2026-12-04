#!/usr/bin/env python3
"""Tests for the Day 16 House Price Prediction (linear regression, stdlib only)."""

import subprocess
import sys
import unittest

from house_price import (
    HOUSES,
    evaluate,
    format_price,
    predict,
    solve_linear_system,
    split_data,
    train_model,
    validate_inputs,
)


class TestDataset(unittest.TestCase):
    def test_has_24_houses(self):
        self.assertEqual(len(HOUSES), 24)

    def test_all_fields_in_sane_ranges(self):
        for area, bedrooms, age, price in HOUSES:
            self.assertGreater(area, 0)
            self.assertGreaterEqual(bedrooms, 1)
            self.assertLessEqual(bedrooms, 10)
            self.assertGreaterEqual(age, 0)
            self.assertGreater(price, 0)

    def test_prices_vary(self):
        prices = [p for *_, p in HOUSES]
        self.assertGreater(max(prices) - min(prices), 100)


class TestSolveLinearSystem(unittest.TestCase):
    def test_identity_system(self):
        self.assertEqual(solve_linear_system([[1, 0], [0, 1]], [3, 4]), [3, 4])

    def test_known_2x2_solution(self):
        # 2x + y = 5 ; x + 3y = 10  ->  x = 1, y = 3
        result = solve_linear_system([[2, 1], [1, 3]], [5, 10])
        self.assertAlmostEqual(result[0], 1.0)
        self.assertAlmostEqual(result[1], 3.0)

    def test_singular_system_raises(self):
        with self.assertRaises(ValueError):
            solve_linear_system([[1, 1], [2, 2]], [1, 2])


class TestTrainModel(unittest.TestCase):
    def setUp(self):
        self.model = train_model(HOUSES)

    def test_returns_four_coefficients(self):
        self.assertEqual(len(self.model["coefficients"]), 4)
        self.assertEqual(self.model["n"], 24)

    def test_area_weight_is_positive(self):
        self.assertGreater(self.model["coefficients"][1], 0)

    def test_bedroom_weight_is_positive(self):
        self.assertGreater(self.model["coefficients"][2], 0)

    def test_age_weight_is_negative(self):
        self.assertLess(self.model["coefficients"][3], 0)

    def test_recovered_slopes_are_close_to_true_values(self):
        # True model: price = 8 + 0.05*area + 10*bedrooms - 0.6*age (+noise)
        _, w_area, w_bed, w_age = self.model["coefficients"]
        self.assertAlmostEqual(w_area, 0.05, delta=0.02)
        self.assertAlmostEqual(w_bed, 10.0, delta=4.0)
        self.assertAlmostEqual(w_age, -0.6, delta=0.4)

    def test_too_few_rows_raises(self):
        with self.assertRaises(ValueError):
            train_model(HOUSES[:3])


class TestPredict(unittest.TestCase):
    def setUp(self):
        self.model = train_model(HOUSES)

    def test_known_house_is_close_to_actual(self):
        # (1500 sq ft, 3 bed, 5 yrs) actually sold for 109.0 lakh
        self.assertAlmostEqual(predict(self.model, 1500, 3, 5), 109.0, delta=8.0)

    def test_bigger_area_costs_more(self):
        self.assertGreater(
            predict(self.model, 2000, 3, 5), predict(self.model, 1200, 3, 5)
        )

    def test_more_bedrooms_cost_more(self):
        self.assertGreater(
            predict(self.model, 1500, 4, 5), predict(self.model, 1500, 2, 5)
        )

    def test_older_house_costs_less(self):
        self.assertLess(
            predict(self.model, 1500, 3, 20), predict(self.model, 1500, 3, 0)
        )


class TestValidateInputs(unittest.TestCase):
    def test_zero_area_raises(self):
        with self.assertRaises(ValueError):
            validate_inputs(0, 3, 5)

    def test_negative_area_raises(self):
        with self.assertRaises(ValueError):
            validate_inputs(-100, 3, 5)

    def test_zero_bedrooms_raises(self):
        with self.assertRaises(ValueError):
            validate_inputs(1500, 0, 5)

    def test_too_many_bedrooms_raises(self):
        with self.assertRaises(ValueError):
            validate_inputs(1500, 11, 5)

    def test_negative_age_raises(self):
        with self.assertRaises(ValueError):
            validate_inputs(1500, 3, -1)

    def test_age_over_100_raises(self):
        with self.assertRaises(ValueError):
            validate_inputs(1500, 3, 101)


class TestSplitData(unittest.TestCase):
    def test_split_sizes(self):
        train_rows, test_rows = split_data(HOUSES)
        self.assertEqual(len(train_rows), 18)
        self.assertEqual(len(test_rows), 6)

    def test_split_is_deterministic(self):
        self.assertEqual(split_data(HOUSES), split_data(HOUSES))

    def test_split_covers_all_rows_without_overlap(self):
        train_rows, test_rows = split_data(HOUSES)
        self.assertEqual(len(set(train_rows) | set(test_rows)), 24)
        self.assertEqual(len(set(train_rows) & set(test_rows)), 0)

    def test_bad_test_size_raises(self):
        with self.assertRaises(ValueError):
            split_data(HOUSES, test_size=1.5)


class TestEvaluate(unittest.TestCase):
    def test_metrics_on_full_data(self):
        model = train_model(HOUSES)
        metrics = evaluate(model, HOUSES)
        self.assertGreater(metrics["r2"], 0.8)
        self.assertLess(metrics["mae"], 10)
        self.assertGreaterEqual(metrics["rmse"], metrics["mae"])

    def test_metrics_on_unseen_test_split(self):
        train_rows, test_rows = split_data(HOUSES)
        model = train_model(train_rows)
        metrics = evaluate(model, test_rows)
        self.assertGreater(metrics["r2"], 0.7)

    def test_empty_rows_raise(self):
        model = train_model(HOUSES)
        with self.assertRaises(ValueError):
            evaluate(model, [])


class TestFormatPrice(unittest.TestCase):
    def test_formats_with_rs_and_lakh(self):
        self.assertEqual(format_price(95.2), "Rs 95.2 lakh")


class TestCLI(unittest.TestCase):
    def run_cli(self, *args):
        return subprocess.run(
            [sys.executable, "house_price.py", *args],
            capture_output=True,
            text=True,
            cwd=".",
        )

    def test_predict_command(self):
        result = self.run_cli("--area", "1500", "--bedrooms", "3", "--age", "5")
        self.assertEqual(result.returncode, 0)
        self.assertIn("Rs", result.stdout)
        self.assertIn("lakh", result.stdout)

    def test_demo_command(self):
        result = self.run_cli("--demo")
        self.assertEqual(result.returncode, 0)
        self.assertIn("sq ft", result.stdout)

    def test_evaluate_command(self):
        result = self.run_cli("--evaluate")
        self.assertEqual(result.returncode, 0)
        self.assertIn("R", result.stdout)
        self.assertIn("MAE", result.stdout)

    def test_coefficients_command(self):
        result = self.run_cli("--coefficients")
        self.assertEqual(result.returncode, 0)
        self.assertIn("intercept", result.stdout)

    def test_no_args_shows_help(self):
        result = self.run_cli()
        self.assertEqual(result.returncode, 0)
        self.assertIn("usage", result.stdout.lower())


if __name__ == "__main__":
    unittest.main()
