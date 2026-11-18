"""Small, reproducible evaluation harness for binary SOC models."""

from .metrics import evaluate, expected_calibration_error, sweep_thresholds

__all__ = ["evaluate", "expected_calibration_error", "sweep_thresholds"]
