import numpy as np
import pytest

from pamcal.data import weighted_error
from pamcal.optimizers import ALGORITHMS
from pamcal.schemes import Settings, calibrate, summarise

FAST = Settings(n_keff=1, max_iter=2, evals_keff=40, evals_sectors=40)


@pytest.mark.parametrize("mode", ["alternating", "simultaneous", "keff_only", "sectors_only"])
def test_every_mode_runs_and_never_makes_the_fit_worse(toy, toy_data, mode):
    before = weighted_error(toy, toy_data)
    history = calibrate(toy, toy_data, mode, seed=1, settings=FAST)
    assert history["error"].min() <= before + 1e-12
    assert len(history) >= 2


@pytest.mark.parametrize("name", sorted(ALGORITHMS))
def test_every_algorithm_runs(toy, toy_data, name):
    history = calibrate(toy, toy_data, "alternating", ALGORITHMS[name], seed=1, settings=FAST)
    assert np.isfinite(history["error"]).all()


def test_alternating_improves_a_deliberately_wrong_model(toy, toy_data):
    before = weighted_error(toy, toy_data)
    calibrate(toy, toy_data, "alternating", seed=1,
              settings=Settings(n_keff=1, max_iter=3, evals_keff=120, evals_sectors=60))
    assert weighted_error(toy, toy_data) < before / 2


def test_sectors_only_leaves_the_keff_untouched(toy, toy_data):
    before = toy.keff.copy()
    calibrate(toy, toy_data, "sectors_only", seed=1, settings=FAST)
    np.testing.assert_array_equal(
        np.nan_to_num(before), np.nan_to_num(toy.keff))


def test_keff_only_leaves_the_sectors_untouched(toy, toy_data):
    before = toy.theta.copy()
    calibrate(toy, toy_data, "keff_only", seed=1, settings=FAST)
    np.testing.assert_allclose(before, toy.theta)


def test_same_seed_gives_the_same_result(toy, toy_data):
    first = calibrate(toy.copy(), toy_data, "alternating", seed=7, settings=FAST)
    second = calibrate(toy.copy(), toy_data, "alternating", seed=7, settings=FAST)
    assert first["error"].min() == pytest.approx(second["error"].min())


def test_run_stops_early_when_the_error_stops_moving(toy, toy_data):
    history = calibrate(toy, toy_data, "alternating", seed=1,
                        settings=Settings(n_keff=1, max_iter=20, patience=1,
                                          evals_keff=40, evals_sectors=40))
    assert len(history) - 1 < 20


def test_unknown_mode_is_rejected(toy, toy_data):
    with pytest.raises(ValueError, match="unknown mode"):
        calibrate(toy, toy_data, "magic", settings=FAST)


def test_summary_has_the_reporting_fields(toy, toy_data):
    history = calibrate(toy, toy_data, "alternating", seed=1, settings=FAST)
    record = summarise(toy, history, toy_data, algorithm="PSO")
    for key in ("error_initial", "error_final", "iterations", "minutes",
                "phi_UE0", "keff_moved", "R2_mu"):
        assert key in record
