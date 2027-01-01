import numpy as np
import pytest

from pamcal.data import (
    r_squared,
    sensitive_keff,
    simulate,
    weighted_error,
)


def test_error_is_zero_for_the_model_that_made_the_data(toy, toy_data):
    toy.set_keff(np.array([np.nan, 8.0, 8.0, np.nan, np.nan]))
    assert weighted_error(toy, toy_data) == pytest.approx(0.0, abs=1e-9)


def test_error_is_positive_for_a_wrong_model(toy, toy_data):
    assert weighted_error(toy, toy_data) > 0


def test_unmeasured_variables_are_skipped(toy, toy_data):
    """O2 and CO2 are all NaN here; dropping the columns must not change the error."""
    without = toy_data.drop(columns=["EX_o2_e", "EX_co2_e"])
    assert weighted_error(toy, without) == pytest.approx(weighted_error(toy, toy_data))


def test_infeasible_conditions_are_penalised(toy, toy_data):
    toy.set_sectors(np.array([0.0, 0.0, 10.0, 0.0]))
    error = weighted_error(toy, toy_data)
    assert np.isfinite(error) and error > 0


def test_simulate_gives_one_row_per_condition(toy, toy_data):
    assert len(simulate(toy, toy_data)) == len(toy_data)


def test_r_squared_is_one_for_a_perfect_fit(toy, toy_data):
    toy.set_keff(np.array([np.nan, 8.0, 8.0, np.nan, np.nan]))
    assert r_squared(toy, toy_data)["mu"] == pytest.approx(1.0, abs=1e-6)


def test_r_squared_is_nan_without_measurements(toy, toy_data):
    assert np.isnan(r_squared(toy, toy_data)["EX_o2_e"])


def test_sensitivity_finds_the_only_enzyme(toy, toy_data):
    assert sensitive_keff(toy, toy_data, n=4) == ["R1"]
