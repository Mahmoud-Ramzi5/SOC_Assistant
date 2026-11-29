"""Regression test for parquet support in the evaluation CLI."""

import pandas as pd

from evalkit.cli import load_frame


def test_load_frame_parquet(tmp_path):
    path = tmp_path / "toy.parquet"
    expected = pd.DataFrame({"feature": [1, 2, 3], "label": [0, 1, 0]})
    expected.to_parquet(path, index=False)

    actual = load_frame(str(path))

    assert list(actual.columns) == list(expected.columns)
    assert len(actual) == len(expected)
