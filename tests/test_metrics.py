"""Known-answer tests for the evaluation harness."""

import json

import numpy as np

from evalkit.metrics import evaluate, expected_calibration_error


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
