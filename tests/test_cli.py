"""End-to-end test of the command line interface, on generated toy files."""

import numpy as np
import pandas as pd
import pytest
import scipy.io as sio

from pamcal.experiments import main

from .conftest import TOY_KEFF, TOY_RXNS, TOY_S


@pytest.fixture
def toy_files(tmp_path):
    """Write a .mat model and an .xlsx of phenotypes in the expected layout."""
    model = tmp_path / "model.mat"
    sio.savemat(model, {
        "S": TOY_S,
        "lb": np.zeros((5, 1)),
        "ub": np.array([[10.0], [1e3], [1e3], [1e3], [1e3]]),
        "keff": TOY_KEFF.reshape(-1, 1),
        "rxns": np.array([np.array([n]) for n in TOY_RXNS], dtype=object).reshape(-1, 1),
    })

    v_glc = np.linspace(1.0, 9.0, 6)
    yields = pd.DataFrame({
        "EX_glc__D_e": -v_glc,
        "BIOMASS_Ec_iML1515_core_75p37M": 0.06 * v_glc,
        "EX_ac_e": np.maximum(0.0, v_glc - 5),
        "Reference": ["study A"] * 3 + ["study B"] * 3,
    })
    fluxes = pd.DataFrame({
        "Reaction_ID": ["EX_glc__D_e", "R1"],
        "pad1": 0, "pad2": 0, "study A": [5.0, 2.0],
    })
    phenotypes = tmp_path / "phenotypes.xlsx"
    with pd.ExcelWriter(phenotypes) as writer:
        yields.to_excel(writer, sheet_name="Yields", index=False)
        fluxes.to_excel(writer, sheet_name="Fluxes", index=False)
    return model, phenotypes


def _run(experiment, toy_files, tmp_path, *extra):
    model, phenotypes = toy_files
    return main([
        experiment, "--model", str(model), "--phenotypes", str(phenotypes),
        "--outdir", str(tmp_path / "out"), "--n-keff", "1", "--max-iter", "1",
        *extra,
    ])


def test_baseline_writes_its_tables_and_figures(toy_files, tmp_path):
    assert _run("baseline", toy_files, tmp_path) == 0
    out = tmp_path / "out"
    for name in ["baseline.csv", "baseline_history.csv", "fit.png",
                 "convergence.png", "keff_change.png"]:
        assert (out / name).exists(), name
    table = pd.read_csv(out / "baseline.csv")
    assert table.loc[0, "error_final"] <= table.loc[0, "error_initial"]


@pytest.mark.parametrize("experiment", ["algorithms", "hypothesis", "keff-count"])
def test_comparison_experiments_run(experiment, toy_files, tmp_path):
    assert _run(experiment, toy_files, tmp_path, "--seeds", "1") == 0
    assert (tmp_path / "out" / f"{experiment.replace('-', '_')}.csv").exists()


def test_cross_validation_scores_every_held_out_group(toy_files, tmp_path):
    assert _run("cross-validation", toy_files, tmp_path) == 0
    table = pd.read_csv(tmp_path / "out" / "cross_validation.csv")
    assert set(table["group"]) == {"study A", "study B"}


def test_13c_experiment_runs(toy_files, tmp_path):
    assert _run("fluxes-13c", toy_files, tmp_path, "--flux-reactions", "R1") == 0
    assert (tmp_path / "out" / "fluxes_13c.csv").exists()


def test_13c_rejects_reactions_the_model_lacks(toy_files, tmp_path):
    with pytest.raises(SystemExit):
        _run("fluxes-13c", toy_files, tmp_path, "--flux-reactions", "NOPE")


def test_missing_data_file_is_reported(tmp_path, capsys):
    with pytest.raises(SystemExit):
        main(["baseline", "--model", str(tmp_path / "nope.mat")])
    assert "not found" in capsys.readouterr().err
