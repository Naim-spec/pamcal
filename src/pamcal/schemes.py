"""Calibration schemes: alternating, simultaneous, keff-only and sector-only."""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .data import sensitive_keff, weighted_error
from .model import PAMCore
from .optimizers import (
    JointProblem,
    KeffProblem,
    SectorProblem,
    run_pso,
)


@dataclass(frozen=True)
class Settings:
    """Stopping rules and evaluation budget of a calibration run."""

    n_keff: int | str = 4          #: enzymes per iteration, or "all"
    dynamic: bool = True           #: re-rank the enzymes at every iteration
    max_iter: int = 10
    tol: float = 1e-3              #: relative improvement below which an iteration counts as flat
    patience: int = 2              #: flat iterations tolerated before stopping
    evals_keff: int = 300
    evals_sectors: int = 200

    def keff_budget(self, n_selected: int) -> int:
        """Scale the budget with the number of free keff (20 evaluations each)."""
        return max(self.evals_keff, 20 * n_selected)


#: Settings used when a caller passes none.
DEFAULT = Settings()


def optimize_keff(pam, data, selection, algorithm=run_pso, seed=1, settings=DEFAULT):
    """Fit the selected keff with the sectors held fixed. Never accepts a worse model."""
    if not selection:
        return pam.keff.copy(), weighted_error(pam, data)
    problem = KeffProblem(pam, data, selection)
    current = weighted_error(pam, data)
    result = algorithm(
        problem, np.zeros(len(selection)), seed=seed,
        n_eval=settings.keff_budget(len(selection)),
    )
    if result.X is None or float(result.F[0]) > current:
        problem.apply(np.zeros(len(selection)))
        return pam.keff.copy(), current
    problem.apply(result.X)
    return pam.keff.copy(), float(result.F[0])


def optimize_sectors(pam, data, algorithm=run_pso, seed=1, settings=DEFAULT):
    """Fit the free sector parameters with the keff held fixed."""
    from .model import free_indices, full_theta

    theta_before = pam.theta.copy()
    current = weighted_error(pam, data)
    result = algorithm(
        SectorProblem(pam, data), theta_before[free_indices()],
        seed=seed, n_eval=settings.evals_sectors,
    )
    if result.X is None or float(result.F[0]) > current:
        pam.set_sectors(theta_before)
        return theta_before, current
    theta = full_theta(result.X)
    pam.set_sectors(theta)
    return theta, float(result.F[0])


def calibrate(
    pam: PAMCore,
    data: pd.DataFrame,
    mode: str = "alternating",
    algorithm=run_pso,
    seed: int = 1,
    settings: Settings = DEFAULT,
    verbose: bool = False,
) -> pd.DataFrame:
    """Calibrate the model and return one row of history per iteration.

    Modes
    -----
    ``alternating``   keff, then sectors, in turn (the proposed scheme).
    ``simultaneous``  both sets in a single optimisation, same total budget.
    ``keff_only``     sectors held at their initial values.
    ``sectors_only``  keff held at their initial values.

    Iterating stops once the relative improvement stays under ``tol`` for
    ``patience`` iterations in a row. The criterion is on the error and not on
    the parameters: because the problem is non-identifiable the parameters keep
    moving even when the fit no longer improves.
    """
    if mode not in {"alternating", "simultaneous", "keff_only", "sectors_only"}:
        raise ValueError(f"unknown mode: {mode}")
    if isinstance(settings.n_keff, str) and settings.n_keff != "all":
        raise ValueError("n_keff must be an integer or 'all'")

    n_keff = len(pam.groups) if settings.n_keff == "all" else settings.n_keff
    error = weighted_error(pam, data)
    history = [{
        "iteration": -1, "error": error, "error_keff": np.nan,
        "theta": pam.theta.copy(), "selection": [], "seconds": 0.0,
    }]
    selection = [] if mode == "sectors_only" else sensitive_keff(pam, data, n=n_keff)
    flat = 0

    for k in range(settings.max_iter):
        started = time.time()
        if settings.dynamic and mode != "sectors_only":
            selection = sensitive_keff(pam, data, n=n_keff)

        if mode == "alternating":
            _, error_keff = optimize_keff(pam, data, selection, algorithm, seed + k, settings)
            _, step_error = optimize_sectors(pam, data, algorithm, seed + k, settings)
        elif mode == "keff_only":
            _, step_error = optimize_keff(pam, data, selection, algorithm, seed + k, settings)
            error_keff = step_error
        elif mode == "sectors_only":
            _, step_error = optimize_sectors(pam, data, algorithm, seed + k, settings)
            error_keff = np.nan
        else:  # simultaneous
            error_keff = np.nan
            theta_before, keff_before = pam.theta.copy(), pam.keff.copy()
            problem = JointProblem(pam, data, selection)
            x0 = np.concatenate([theta_before[problem.free], np.zeros(len(selection))])
            result = algorithm(
                problem, x0, seed=seed + k,
                n_eval=settings.keff_budget(len(selection)) + settings.evals_sectors,
            )
            if result.X is None or float(result.F[0]) > error:
                pam.set_sectors(theta_before)
                pam.set_keff(keff_before)
                step_error = error
            else:
                problem.apply(result.X)
                step_error = float(result.F[0])

        history.append({
            "iteration": k, "error": step_error, "error_keff": error_keff,
            "theta": pam.theta.copy(), "selection": list(selection),
            "seconds": time.time() - started,
        })
        if verbose:
            print(f"iter {k}: error {step_error:.3e} ({time.time() - started:.1f} s)")

        if (error - step_error) / max(error, 1e-12) < settings.tol:
            flat += 1
            if flat >= settings.patience:
                break
        else:
            flat = 0
        error = min(error, step_error)

    return pd.DataFrame(history)


def summarise(pam: PAMCore, history: pd.DataFrame, data: pd.DataFrame, **extra) -> dict:
    """One flat record per run, for the result tables."""
    from .data import r_squared

    record = dict(extra)
    record.update({
        "error_initial": history["error"].iloc[0],
        "error_final": history["error"].min(),
        "iterations": len(history) - 1,
        "minutes": history["seconds"].sum() / 60,
        "phi_UE0": pam.theta[2],
        "w_UE": pam.theta[3],
        "keff_moved": len({g for s in history["selection"] for g in s}),
    })
    record.update({f"R2_{k}": v for k, v in r_squared(pam, data).items()})
    return record
