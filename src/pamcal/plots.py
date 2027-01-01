"""Figures of the study. Every function takes an axis or returns a figure."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .data import simulate
from .model import PAMCore

DATA_COLOR, INITIAL_COLOR, FINAL_COLOR = "#1f1f1e", "#8a8a85", "#2a78d6"
VARIABLES = [
    ("mu", r"$\mu$ [1/h]"),
    ("EX_ac_e", "Acetate [mmol/gDW/h]"),
    ("EX_o2_e", r"O$_2$ [mmol/gDW/h]"),
    ("EX_co2_e", r"CO$_2$ [mmol/gDW/h]"),
]

STYLE = {
    "font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.axisbelow": True,
    "grid.color": "#e6e6e3", "grid.linewidth": 0.8,
}


def plot_fit(initial: PAMCore, calibrated: PAMCore, data: pd.DataFrame, by_reference=True):
    """Measured against simulated exchange fluxes, before and after calibration."""
    with plt.rc_context(STYLE):
        grid = pd.DataFrame({"v_glc": np.linspace(data["v_glc"].min(), data["v_glc"].max(), 40)})
        sim_initial, sim_final = simulate(initial, grid), simulate(calibrated, grid)
        references = sorted(data["reference"].unique())
        markers = ["o", "s", "D", "^", "v", "P", "*", "X", "h", "p", "<", ">", "8"]

        fig, axes = plt.subplots(2, 2, figsize=(11, 8), sharex=True)
        for ax, (column, label) in zip(axes.flat, VARIABLES, strict=False):
            if column in sim_initial.columns:
                ax.plot(grid["v_glc"], sim_initial[column], "--", color=INITIAL_COLOR, lw=2,
                        label="Initial model")
                ax.plot(grid["v_glc"], sim_final[column], "-", color=FINAL_COLOR, lw=2,
                        label="Calibrated model")
            if column not in data.columns:
                ax.set_ylabel(label)
                continue
            if by_reference:
                for k, reference in enumerate(references):
                    subset = data[data["reference"] == reference]
                    ax.plot(subset["v_glc"], subset[column], markers[k % len(markers)],
                            color=DATA_COLOR, mfc="white", ms=6, mew=1.2, label=reference)
            else:
                ax.plot(data["v_glc"], data[column], "o", color=DATA_COLOR,
                        mfc="white", ms=7, mew=1.6, label="Data")
            ax.set_ylabel(label)
        for ax in axes[1]:
            ax.set_xlabel("Glucose uptake [mmol/gDW/h]")
        axes[0, 0].legend(frameon=False, fontsize=8)
        fig.tight_layout()
    return fig


def plot_convergence(history: pd.DataFrame):
    """Error after each keff step and each sector step."""
    with plt.rc_context(STYLE):
        steps = history[history["iteration"] >= 0]
        x, y = [-1], [history["error"].iloc[0]]
        for _, row in steps.iterrows():
            if not np.isnan(row["error_keff"]):
                x.append(row["iteration"] - 0.5)
                y.append(row["error_keff"])
            x.append(row["iteration"])
            y.append(row["error"])

        fig, ax = plt.subplots(figsize=(7, 4.5))
        ax.plot(x, y, "-", color=FINAL_COLOR, lw=2)
        ax.plot(steps["iteration"], steps["error"], "s", color=FINAL_COLOR, ms=8,
                label="After sectors")
        if not steps["error_keff"].isna().all():
            ax.plot(steps["iteration"] - 0.5, steps["error_keff"], "o", color=FINAL_COLOR,
                    ms=8, mfc="white", mew=1.6, label=r"After k$_{eff}$")
        ax.plot([-1], [history["error"].iloc[0]], "o", color=INITIAL_COLOR, ms=8,
                label="Initial")
        ax.set_yscale("log")
        ax.set_xlabel("Iteration")
        ax.set_ylabel("Weighted error")
        ax.legend(frameon=False)
        fig.tight_layout()
    return fig


def plot_keff_change(calibrated: PAMCore, keff_initial: np.ndarray, threshold: float = 1e-3):
    """log10 ratio between calibrated and initial keff, for the enzymes that moved."""
    with plt.rc_context(STYLE):
        groups = list(calibrated.groups)
        first = [calibrated.groups[g][0] for g in groups]
        change = np.log10(calibrated.keff[first] / keff_initial[first])
        shown = sorted(
            [i for i in range(len(groups)) if abs(change[i]) > threshold],
            key=lambda i: change[i],
        )
        fig, ax = plt.subplots(figsize=(8, 0.42 * max(len(shown), 1) + 1.5))
        ax.barh(np.arange(len(shown)), change[shown], height=0.6, color=FINAL_COLOR,
                edgecolor="white", linewidth=1.5)
        ax.axvline(0, color=DATA_COLOR, lw=0.8)
        ax.set_yticks(np.arange(len(shown)))
        ax.set_yticklabels([groups[i] for i in shown], fontsize=9)
        ax.set_xlabel(r"log$_{10}$(k$_{eff}$ / k$_{eff,0}$)")
        ax.grid(axis="y", visible=False)
        fig.tight_layout()
    return fig


def plot_runs(table: pd.DataFrame, by: str, columns=("error_final", "phi_UE0", "minutes")):
    """One panel per metric, one column of points per group of runs."""
    labels = {
        "error_final": "Weighted error",
        "phi_UE0": r"$\varphi_{UE,0}$ [g/gDW]",
        "minutes": "Time [min]",
        "keff_moved": "Enzymes moved",
        "R2_EX_ac_e": "R² acetate",
    }
    with plt.rc_context(STYLE):
        names = list(dict.fromkeys(table[by]))
        fig, axes = plt.subplots(1, len(columns), figsize=(4.6 * len(columns), 4))
        axes = np.atleast_1d(axes)
        for ax, column in zip(axes, columns, strict=True):
            for j, name in enumerate(names):
                values = table.loc[table[by] == name, column].to_numpy(dtype=float)
                offset = np.linspace(-0.12, 0.12, max(len(values), 1))
                ax.plot(j + offset, values, "o", color=FINAL_COLOR, ms=8, mec="white", mew=1.5)
            ax.set_xticks(range(len(names)))
            ax.set_xticklabels(names, fontsize=9)
            ax.set_xlim(-0.5, len(names) - 0.5)
            ax.set_ylabel(labels.get(column, column))
            ax.grid(axis="x", visible=False)
        fig.tight_layout()
    return fig
