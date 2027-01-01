"""Protein Allocation Model (PAM) of E. coli core metabolism.

The model extends FBA with a single proteome constraint::

    sum_i v_i / keff_i  +  (phi_T0 + w_T * mu)  +  (phi_UE0 + w_UE * v_glc)  <=  P_tot

The three terms are the active-enzyme, translational and unused-enzyme
sectors (Alter et al., 2021). Each condition is one linear program solved
with HiGHS through :func:`scipy.optimize.linprog`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import scipy.io as sio
from scipy.optimize import linprog

#: Default sector parameters [phi_T0, w_T, phi_UE0, w_UE].
THETA_0 = np.array([0.0499, 0.0368, 0.114491, -0.008943])
#: Total protein budget, g/gDW.
P_TOT = 0.258
#: Maximum glucose uptake used by the Alter constraint, mmol/gDW/h.
V_GLC_MAX = 9.82
#: Sector parameters held fixed (index -> value), from proteomics.
FIXED_SECTORS = {0: 0.0499, 1: 0.0368}
#: Search bounds for the sector parameters.
SECTOR_LB = np.array([0.0, 0.0, 0.0, -1.0])
SECTOR_UB = np.array([0.1, 0.1, 0.4, 0.0])

BIOMASS = "BIOMASS_Ecoli_core_w_GAM"
GLUCOSE = "EX_glc__D_e"


def free_indices(fixed: dict[int, float] = FIXED_SECTORS, alter: bool = True) -> list[int]:
    """Return the positions of theta the optimiser is allowed to move."""
    free = [i for i in range(4) if i not in fixed]
    if alter and 3 in free:
        free.remove(3)  # w_UE follows from phi_UE0
    return free


def full_theta(
    x_free: np.ndarray,
    fixed: dict[int, float] = FIXED_SECTORS,
    alter: bool = True,
    v_glc_max: float = V_GLC_MAX,
) -> np.ndarray:
    """Build the 4-vector theta from the free entries, the fixed ones and Alter's rule."""
    theta = np.zeros(4)
    for i, value in fixed.items():
        theta[i] = value
    theta[free_indices(fixed, alter)] = x_free
    if alter:
        theta[3] = -theta[2] / v_glc_max  # unused sector vanishes at maximum uptake
    return theta


def _name(entry) -> str:
    """Unwrap a reaction name from the nested arrays a MATLAB cell array becomes."""
    while not isinstance(entry, str):
        entry = np.asarray(entry).ravel()
        if entry.size == 0:
            raise ValueError("empty reaction name in the MATLAB file")
        entry = entry[0]
    return entry


@dataclass
class PAMCore:
    """PAM built from a MATLAB file holding ``S``, ``lb``, ``ub``, ``keff`` and ``rxns``.

    Reversible reactions are split into ``RXN`` and ``RXN_neg``; both share one
    enzyme and so are always scaled together.
    """

    S: np.ndarray
    lb: np.ndarray
    ub: np.ndarray
    keff: np.ndarray
    rxns: list[str]
    theta: np.ndarray = field(default_factory=lambda: THETA_0.copy())
    p_tot: float = P_TOT
    v_glc_max: float = V_GLC_MAX

    def __post_init__(self) -> None:
        self.idx = {name: i for i, name in enumerate(self.rxns)}
        self.i_bio = self.idx[BIOMASS]
        self.i_glc = self.idx[GLUCOSE]
        self.lb = self.lb.copy()
        self.lb[self.i_glc] = 0.0
        if "GLCpts" in self.idx:
            self.lb[self.idx["GLCpts"]] = 0.0
        self.groups: dict[str, list[int]] = {}
        for i, name in enumerate(self.rxns):
            if np.isfinite(self.keff[i]):
                self.groups.setdefault(name.replace("_neg", ""), []).append(i)
        self.theta = np.asarray(self.theta, dtype=float).copy()
        for i, value in FIXED_SECTORS.items():
            self.theta[i] = value
        self.theta[3] = -self.theta[2] / self.v_glc_max

    @classmethod
    def from_mat(cls, path: str | Path = "data/model_data.mat", **kwargs) -> PAMCore:
        """Load the model from ``model_data.mat`` (see data/README.md)."""
        mat = sio.loadmat(str(path))
        return cls(
            S=mat["S"].astype(float),
            lb=mat["lb"][:, 0].astype(float),
            ub=mat["ub"][:, 0].astype(float),
            keff=mat["keff"][:, 0].astype(float),
            rxns=[_name(r) for r in mat["rxns"]],
            **kwargs,
        )

    def copy(self) -> PAMCore:
        """Return an independent model with the same parameters."""
        return PAMCore(
            S=self.S, lb=self.lb.copy(), ub=self.ub.copy(), keff=self.keff.copy(),
            rxns=list(self.rxns), theta=self.theta.copy(),
            p_tot=self.p_tot, v_glc_max=self.v_glc_max,
        )

    def set_sectors(self, theta) -> None:
        self.theta = np.asarray(theta, dtype=float).copy()

    def set_keff(self, keff) -> None:
        self.keff = np.asarray(keff, dtype=float).copy()

    def protein_row(self) -> tuple[np.ndarray, float]:
        """Coefficients and right-hand side of the proteome constraint."""
        phi_t0, w_t, phi_ue0, w_ue = self.theta
        a = np.where(np.isfinite(self.keff) & (self.keff > 0), 1.0 / self.keff, 0.0)
        a[self.i_bio] += w_t
        a[self.i_glc] += w_ue
        return a, self.p_tot - phi_t0 - phi_ue0

    def solve(self, v_glc: float) -> tuple[np.ndarray | None, float | None]:
        """Maximise growth at one glucose uptake rate.

        Returns the flux vector and the shadow price of the proteome
        constraint, or ``(None, None)`` if the LP is infeasible.
        """
        ub = self.ub.copy()
        ub[self.i_glc] = v_glc
        c = np.zeros(len(self.rxns))
        c[self.i_bio] = -1.0
        a, b = self.protein_row()
        res = linprog(
            c, A_ub=a[None, :], b_ub=[b],
            A_eq=self.S, b_eq=np.zeros(self.S.shape[0]),
            bounds=np.column_stack([self.lb, ub]), method="highs",
        )
        if res.status != 0:
            return None, None
        return res.x, -res.ineqlin.marginals[0]

    def net_flux(self, v: np.ndarray, rxn: str) -> float:
        """Net exchange flux, with the cobra sign convention (uptake negative)."""
        i = self.idx[rxn]
        reverse = self.idx.get(rxn + "_neg")
        net = v[i] - (v[reverse] if reverse is not None else 0.0)
        column = self.S[:, i]
        sign = column[column != 0][0]
        return -sign * net
