"""Known-answer tests for the evaluation harness."""

import json

import numpy as np

from evalkit.metrics import evaluate, expected_calibration_error, production_precision, sweep_thresholds


def test_perfect_classifier():
    r = evaluate([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9], threshold=0.5)
    assert r["auc_roc"] == 1.0
    assert r["confusion_matrix"]["fp"] == 0 and r["confusion_matrix"]["fn"] == 0
    assert r["classification_report"]["1"]["recall"] == 1.0


def test_random_classifier_auc_near_half():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 10_000)
    p = rng.random(10_000)
    assert 0.45 < evaluate(y, p)["auc_roc"] < 0.55


def test_inverted_scores_auc_zero():
    """The fixture that catches positive-class index bugs."""
    assert evaluate([0, 0, 1, 1], [0.9, 0.8, 0.2, 0.1])["auc_roc"] == 0.0


def test_ece_zero_when_constant_and_calibrated():
    y = np.array([0, 1] * 500)
    p = np.full(1000, 0.5)
    assert expected_calibration_error(y, p, n_bins=10) < 1e-9


def test_json_serializable():
    json.dumps(evaluate([0, 0, 1, 1], [0.1, 0.9, 0.2, 0.8]))


def test_production_precision_matches_manual_calc():
    y_true = np.array([0] * 100 + [1] * 10)
    proba = np.array([0.1] * 100 + [0.9] * 8 + [0.1] * 2)
    threshold = 0.5
    assert ((proba >= threshold) & (y_true == 1)).sum() == 8
    assert (proba >= threshold).sum() == 8

    precision = 0.9
    recall = 0.8
    base_rate = 0.001
    fpr = (recall * 10 * (1 / precision - 1)) / 100
    expected = (recall * base_rate) / (recall * base_rate + fpr * (1 - base_rate))
    result = production_precision(precision, recall, n_pos=10, n_neg=100, base_rate=base_rate)
    assert abs(result["production_precision"] - expected) <= 1e-9


def test_production_precision_floor_optimal():
    y_true = np.array([0] * 100 + [1] * 10)
    proba = np.array([0.1] * 99 + [0.9] + [0.8] * 10)
    sweep = sweep_thresholds(
        y_true,
        proba,
        production_precision_floor=0.7,
        base_rate=0.1,
        n_pos=10,
        n_neg=100,
    )
    selected = sweep["production_precision_floor_optimal"]
    assert selected["threshold"] == 0.8
    assert selected["production_precision"] >= 0.7 - 1e-9
    next_grid_step = 0.9
    next_operating_point = production_precision(0.0, 0.0, 10, 100, 0.1)
    assert next_grid_step > selected["threshold"]
    assert next_operating_point["production_precision"] < 0.7


def test_production_f1_optimal():
    y_true = np.array([0] * 100 + [1] * 10)
    proba = np.array([0.1] * 100 + [0.9] + [0.8] * 9)
    sweep = sweep_thresholds(
        y_true,
        proba,
        production_precision_floor=0.7,
        base_rate=0.1,
        n_pos=10,
        n_neg=100,
    )
    selected = sweep["production_f1_optimal"]
    floor_selected = sweep["production_precision_floor_optimal"]
    assert selected["threshold"] == 0.8
    assert floor_selected["threshold"] == 0.9
    assert selected["production_f1"] > floor_selected["production_f1"]
