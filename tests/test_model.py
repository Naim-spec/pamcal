import numpy as np
import pytest
import scipy.io as sio

from pamcal.model import PAMCore, free_indices, full_theta

from .conftest import TOY_KEFF, TOY_RXNS, TOY_S


def test_reversible_pair_shares_one_enzyme(toy):
    assert list(toy.groups) == ["R1"]
    assert toy.groups["R1"] == [1, 2]


def test_solve_returns_flux_and_shadow_price(toy):
    v, shadow_price = toy.solve(5.0)
    assert v is not None
    assert v[toy.i_bio] > 0
    assert shadow_price >= 0


def test_growth_increases_with_enzyme_efficiency(toy):
    slow = toy.solve(5.0)[0][toy.i_bio]
    toy.set_keff(np.array([np.nan, 50.0, 50.0, np.nan, np.nan]))
    fast = toy.solve(5.0)[0][toy.i_bio]
    assert fast > slow


def test_growth_is_capped_by_the_protein_budget(toy):
    lean = toy.solve(5.0)[0][toy.i_bio]
    rich = PAMCore(S=TOY_S.copy(), lb=np.zeros(5), ub=toy.ub.copy(),
                   keff=TOY_KEFF.copy(), rxns=list(TOY_RXNS), p_tot=toy.p_tot * 2)
    assert rich.solve(5.0)[0][toy.i_bio] > lean


def test_infeasible_problem_returns_none(toy):
    toy.set_sectors(np.array([0.0, 0.0, 10.0, 0.0]))  # sectors exceed the budget
    v, shadow_price = toy.solve(5.0)
    assert v is None and shadow_price is None


def test_secretion_is_positive_and_uptake_negative(toy):
    v, _ = toy.solve(5.0)
    assert toy.net_flux(v, "EX_ac_e") >= 0
    assert toy.net_flux(v, "EX_glc__D_e") <= 0


def test_alter_rule_ties_w_ue_to_phi_ue0(toy):
    assert toy.theta[3] == pytest.approx(-toy.theta[2] / toy.v_glc_max)


def test_full_theta_keeps_fixed_entries():
    theta = full_theta(np.array([0.2]))
    assert theta[0] == pytest.approx(0.0499)
    assert theta[1] == pytest.approx(0.0368)
    assert theta[2] == pytest.approx(0.2)
    assert free_indices() == [2]


def test_copy_is_independent(toy):
    clone = toy.copy()
    clone.set_keff(np.full(5, 1.0))
    assert np.isnan(toy.keff[0])


def test_from_mat_round_trip(tmp_path, toy):
    path = tmp_path / "toy.mat"
    sio.savemat(path, {
        "S": TOY_S, "lb": np.zeros((5, 1)), "ub": toy.ub.reshape(-1, 1),
        "keff": TOY_KEFF.reshape(-1, 1),
        "rxns": np.array([np.array([name]) for name in TOY_RXNS],
                         dtype=object).reshape(-1, 1),
    })
    loaded = PAMCore.from_mat(path)
    assert loaded.rxns == TOY_RXNS
    assert loaded.solve(5.0)[0] is not None
