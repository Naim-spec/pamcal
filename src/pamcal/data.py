"""Loading of the experimental phenotypes and the weighted objective function."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .model import V_GLC_MAX, PAMCore

#: Weight of each measured variable in the objective function.
WEIGHTS = {"mu": 1.0, "EX_ac_e": 0.5, "EX_o2_e": 1.0, "EX_co2_e": 1.0}
#: Exchanges that are not measured but that the model could secrete; compared against 0.
INACTIVE = ["EX_etoh_e", "EX_for_e", "EX_lac__D_e", "EX_succ_e", "EX_acald_e", "EX_pyr_e"]
#: Weight given to each inactive exchange.
INACTIVE_WEIGHT = 1.0
#: References that report the same cultures, merged so cross-validation does not leak.
REFERENCE_GROUPS = {
    "Monk 2016": "Monk 2016",
    "10.1016/j.cels.2016.08.013": "Monk 2016",
    "Folsom 2014": "Folsom 2014/2015",
    "Folsom 2015": "Folsom 2014/2015",
    "10.1002/bit.25133": "McCloskey 2013",
    "10.1128/AEM.02246-14": "LaCroix 2014",
    "10.1016/j.cels.2015.09.008": "Gerosa 2015",
}

FIT_COLUMNS = ("mu", "EX_ac_e", "EX_o2_e", "EX_co2_e")


def error_columns() -> dict[str, float]:
    """Measured variables and their weights, inactive exchanges included."""
    return {**WEIGHTS, **{rxn: INACTIVE_WEIGHT for rxn in INACTIVE}}


def load_phenotypes(
    path: str | Path = "data/Ecoli_phenotypes_py_rev.xls",
    glucose_range: tuple[float, float] = (0.1, V_GLC_MAX),
) -> pd.DataFrame:
    """Read the ``Yields`` sheet and keep the conditions inside the glucose range."""
    excel = pd.read_excel(str(path), sheet_name="Yields")
    data = pd.DataFrame({
        "v_glc": excel["EX_glc__D_e"].abs(),
        "mu": excel["BIOMASS_Ec_iML1515_core_75p37M"].abs(),
    })
    for rxn in WEIGHTS:
        if rxn == "mu":
            continue
        # Keep the column even when the sheet lacks it, so every caller can
        # index it; an absent measurement is simply NaN everywhere.
        data[rxn] = excel[rxn] if rxn in excel.columns else np.nan
    for rxn in INACTIVE:
        data[rxn] = 0.0
    data["reference"] = excel["Reference"]
    low, high = glucose_range
    data = data[(data["v_glc"] >= low) & (data["v_glc"] <= high)]
    data = data.sort_values("v_glc").reset_index(drop=True)
    data["group"] = data["reference"].map(lambda r: REFERENCE_GROUPS.get(r, r))
    return data


def simulate(pam: PAMCore, data: pd.DataFrame) -> pd.DataFrame:
    """Solve the PAM at every condition.

    Infeasible conditions stay NaN. Variables the model does not carry are
    left out of the result rather than returned as NaN, so that the objective
    function can tell a missing reaction from an infeasible solve.
    """
    columns = [c for c in error_columns() if c == "mu" or c in pam.idx]
    sim = pd.DataFrame(np.nan, index=data.index, columns=columns)
    for i, v_glc in zip(data.index, data["v_glc"], strict=True):
        v, _ = pam.solve(v_glc)
        if v is None:
            continue
        for column in columns:
            sim.loc[i, column] = v[pam.i_bio] if column == "mu" else pam.net_flux(v, column)
    return sim


def weighted_error(pam: PAMCore, data: pd.DataFrame) -> float:
    """Weighted mean squared error, each variable scaled by its largest measurement.

    Only measured entries contribute. An infeasible condition is penalised with 1.
    """
    sim = simulate(pam, data)
    total = 0.0
    for column, weight in error_columns().items():
        if column not in data.columns or column not in sim.columns:
            continue
        measured = data[column].to_numpy(dtype=float)
        seen = ~np.isnan(measured)
        if not seen.any():
            continue
        floor = 1e-6 if column == "mu" else 1.0
        scale = max(np.abs(measured[seen]).max(), floor)
        residual = ((measured[seen] - sim[column].to_numpy()[seen]) / scale) ** 2
        residual[np.isnan(residual)] = 1.0
        total += weight * residual.mean()
    return float(total)


def r_squared(pam: PAMCore, data: pd.DataFrame, columns=FIT_COLUMNS) -> dict[str, float]:
    """Coefficient of determination per variable, over the measured points."""
    sim = simulate(pam, data)
    out = {}
    for column in columns:
        if column not in data.columns or column not in sim.columns:
            out[column] = float("nan")
            continue
        measured = data[column].to_numpy(dtype=float)
        simulated = sim[column].to_numpy()
        ok = ~np.isnan(measured) & ~np.isnan(simulated)
        if ok.sum() < 2:
            out[column] = float("nan")
            continue
        residual = np.sum((measured[ok] - simulated[ok]) ** 2)
        total = np.sum((measured[ok] - measured[ok].mean()) ** 2)
        out[column] = float(1 - residual / total) if total > 0 else float("nan")
    return out


def sensitive_keff(pam: PAMCore, data: pd.DataFrame, n: int = 4) -> list[str]:
    """Rank enzymes by the control their keff exerts on growth.

    From the dual of the LP, ``d mu / d ln(keff_i) = lambda * v_i / keff_i``,
    normalised by mu and maximised over conditions. This mirrors the sEnz
    analysis of PAModelpy (van den Bogaard et al., 2024).
    """
    sensitivity: dict[str, float] = {}
    for v_glc in data["v_glc"]:
        v, shadow_price = pam.solve(v_glc)
        if v is None or v[pam.i_bio] <= 0:
            continue
        for group, indices in pam.groups.items():
            control = shadow_price * sum(v[i] / pam.keff[i] for i in indices) / v[pam.i_bio]
            sensitivity[group] = max(sensitivity.get(group, 0.0), abs(control))
    return sorted(sensitivity, key=sensitivity.get, reverse=True)[:n]
