"""
CrostonSBA is an intermittent-demand model. It is skipped when demand is dense
(ADI below the Syntetos-Boylan threshold) because on dense data it measured
~30 RMSE against ~2 for the noise floor in the holdout benchmark.
"""
import numpy as np
import pandas as pd

from services.model_runner import (
    run_all_models, _average_demand_interval, INTERMITTENT_ADI_THRESHOLD,
)


def _fake(name):
    def _fn(series, horizon):
        return {"model_name": name, "rmse": 1.0, "mae": 1.0, "mape": 0.01, "r2": 0.9,
                "forecast": [float(series.iloc[-1])] * horizon,
                "train_time_sec": 0.01, "pred_time_sec": 0.01}
    return _fn


def _registry():
    return {
        "CrostonSBA": (_fake("CrostonSBA"), 5, "statistical"),
        "FakeStat": (_fake("FakeStat"), 5, "statistical"),
    }


def test_adi_dense_series_is_one():
    s = pd.Series(np.arange(1, 101, dtype=float))
    assert _average_demand_interval(s) == 1.0


def test_adi_intermittent_series_is_high():
    s = pd.Series([0.0, 0.0, 0.0, 5.0] * 25)
    assert _average_demand_interval(s) == 4.0 > INTERMITTENT_ADI_THRESHOLD


def test_croston_skipped_on_dense_series():
    series = pd.Series(np.random.RandomState(0).rand(120) * 10 + 50,
                       index=pd.date_range("2020-01-01", periods=120, freq="W"))
    results, run_info = run_all_models(series, forecast_horizon=4, include_dl=False,
                                       models=_registry())
    assert run_info["intermittent"] is False
    names = [r["model_name"] for r in results]
    assert "CrostonSBA" not in names
    assert "FakeStat" in names


def test_croston_runs_on_intermittent_series():
    values = np.zeros(120)
    values[::4] = 3.0
    series = pd.Series(values, index=pd.date_range("2020-01-01", periods=120, freq="W"))
    results, run_info = run_all_models(series, forecast_horizon=4, include_dl=False,
                                       models=_registry())
    assert run_info["intermittent"] is True
    assert "CrostonSBA" in [r["model_name"] for r in results]
