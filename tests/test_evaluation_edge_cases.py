"""Regression tests for decision and evaluation edge cases."""
import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "ds"))
from dskit import evaluate  # noqa: E402


def test_zero_budget_never_selects_a_customer():
    t = evaluate.threshold_table([1, 0], [0.9, 0.1], shares=[0, 1], cost_fn=2)
    assert t.loc[0, "alerts"] == t.loc[0, "tp"] == t.loc[0, "fp"] == 0
    assert t.loc[0, "net_value"] == -2
    assert np.isnan(t.loc[0, "precision"])
    assert np.isnan(t.loc[0, "threshold"])
    assert t.loc[1, "alerts"] == 2


@pytest.mark.parametrize("share", [-0.1, 1.1, float("nan")])
def test_invalid_budget_is_rejected(share):
    with pytest.raises(ValueError, match="target shares"):
        evaluate.threshold_table([1, 0], [0.9, 0.1], shares=[share])


def test_segment_report_preserves_schema_if_no_group_is_eligible():
    df = pd.DataFrame({"group": ["a", "a"], "y": [0, 1], "p": [0.1, 0.9]})
    t = evaluate.segment_performance(df, "group", "y", "p", min_n=3)
    assert t.empty and t.index.name == "group"
    assert list(t.columns) == ["rows", "base_rate", "mean_pred", "calibration_ratio", "auc"]


def test_zero_actual_forecast_percentage_errors_are_undefined():
    m = evaluate.regression_metrics([0, 0], [1, 2])
    assert m["mae"] == 1.5
    for k in ("mape", "wape", "rmspe", "bias_pct"):
        assert np.isnan(m[k])
