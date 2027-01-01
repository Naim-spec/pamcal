"""Command line interface reproducing the experiments of the report.

Run ``python -m pamcal.experiments --help`` for the list of experiments.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from .data import load_phenotypes, simulate, weighted_error
from .model import PAMCore
from .optimizers import ALGORITHMS
from .plots import plot_convergence, plot_fit, plot_keff_change, plot_runs
from .schemes import Settings, calibrate, summarise

MODES = ["alternating", "simultaneous", "keff_only", "sectors_only"]
KEFF_CASES = {
    "top4-dynamic": (4, True),
    "top10-dynamic": (10, True),
    "top15-dynamic": (15, True),
    "top15-fixed": (15, False),
    "all-47": ("all", True),
}


def _save(frame: pd.DataFrame, outdir: Path, name: str) -> None:
    outdir.mkdir(parents=True, exist_ok=True)
    frame.to_csv(outdir / f"{name}.csv", index=False)
    print(f"wrote {outdir / f'{name}.csv'}")


def _save_figure(figure, outdir: Path, name: str) -> None:
    outdir.mkdir(parents=True, exist_ok=True)
    figure.savefig(outdir / f"{name}.png", dpi=150)
    print(f"wrote {outdir / f'{name}.png'}")


def baseline(args) -> None:
    """Calibrate once and write the fit, convergence and keff figures."""
    data = load_phenotypes(args.phenotypes)
    initial = PAMCore.from_mat(args.model)
    calibrated = PAMCore.from_mat(args.model)
    keff_initial = calibrated.keff.copy()
    settings = Settings(n_keff=args.n_keff, max_iter=args.max_iter)

    print(f"initial error: {weighted_error(initial, data):.3e}")
    history = calibrate(
        calibrated, data, "alternating", ALGORITHMS[args.algorithm],
        seed=args.seed, settings=settings, verbose=True,
    )
    record = summarise(calibrated, history, data, algorithm=args.algorithm, seed=args.seed)
    print(pd.Series(record))

    _save(pd.DataFrame([record]), args.outdir, "baseline")
    history.drop(columns=["theta", "selection"]).to_csv(
        Path(args.outdir) / "baseline_history.csv", index=False)
    _save_figure(plot_fit(initial, calibrated, data), args.outdir, "fit")
    _save_figure(plot_convergence(history), args.outdir, "convergence")
    _save_figure(plot_keff_change(calibrated, keff_initial), args.outdir, "keff_change")


def algorithms(args) -> None:
    """Compare PSO, GA and NRBO over several seeds."""
    data = load_phenotypes(args.phenotypes)
    rows = []
    for name, algorithm in ALGORITHMS.items():
        for seed in range(1, args.seeds + 1):
            pam = PAMCore.from_mat(args.model)
            history = calibrate(pam, data, "alternating", algorithm, seed=seed,
                                settings=Settings(n_keff=args.n_keff, max_iter=args.max_iter))
            record = summarise(pam, history, data, algorithm=name, seed=seed)
            rows.append(record)
            print(f"{name} seed {seed}: {record['error_final']:.2e} "
                  f"({record['minutes']:.1f} min)")
    table = pd.DataFrame(rows)
    _save(table, args.outdir, "algorithms")
    _save_figure(plot_runs(table, "algorithm"), args.outdir, "algorithms")
    print(table.groupby("algorithm")[["error_final", "phi_UE0", "minutes"]].agg(["median", "std"]))


def keff_count(args) -> None:
    """Vary how many keff are free and whether the ranking is refreshed."""
    data = load_phenotypes(args.phenotypes)
    rows = []
    for case, (n_keff, dynamic) in KEFF_CASES.items():
        for seed in range(1, args.seeds + 1):
            pam = PAMCore.from_mat(args.model)
            history = calibrate(
                pam, data, "alternating", ALGORITHMS[args.algorithm], seed=seed,
                settings=Settings(n_keff=n_keff, dynamic=dynamic, max_iter=args.max_iter),
            )
            record = summarise(pam, history, data, case=case, seed=seed)
            rows.append(record)
            print(f"{case} seed {seed}: {record['error_final']:.2e} "
                  f"({record['keff_moved']} enzymes)")
    table = pd.DataFrame(rows)
    _save(table, args.outdir, "keff_count")
    _save_figure(plot_runs(table, "case", ("error_final", "keff_moved", "minutes")),
                 args.outdir, "keff_count")


def hypothesis(args) -> None:
    """Joint calibration against calibrating either set on its own."""
    data = load_phenotypes(args.phenotypes)
    rows = []
    for mode in MODES:
        for seed in range(1, args.seeds + 1):
            pam = PAMCore.from_mat(args.model)
            history = calibrate(pam, data, mode, ALGORITHMS[args.algorithm], seed=seed,
                                settings=Settings(n_keff=args.n_keff, max_iter=args.max_iter))
            record = summarise(pam, history, data, mode=mode, seed=seed)
            rows.append(record)
            print(f"{mode} seed {seed}: {record['error_final']:.2e} "
                  f"| phi_UE0 {record['phi_UE0']:.3f}")
    table = pd.DataFrame(rows)
    _save(table, args.outdir, "hypothesis")
    _save_figure(plot_runs(table, "mode", ("error_final", "phi_UE0", "R2_EX_ac_e")),
                 args.outdir, "hypothesis")


def cross_validation(args) -> None:
    """Leave one reference out, calibrate on the rest, score the held-out one."""
    data = load_phenotypes(args.phenotypes)
    rows = []
    for group in sorted(data["group"].unique()):
        train = data[data["group"] != group].reset_index(drop=True)
        test = data[data["group"] == group].reset_index(drop=True)
        initial = PAMCore.from_mat(args.model)
        calibrated = PAMCore.from_mat(args.model)
        calibrate(calibrated, train, "alternating", ALGORITHMS[args.algorithm],
                  seed=args.seed, settings=Settings(n_keff=args.n_keff, max_iter=args.max_iter))
        sim_initial, sim_calibrated = simulate(initial, test), simulate(calibrated, test)
        record = {
            "group": group, "n_test": len(test),
            "test_initial": weighted_error(initial, test),
            "test_calibrated": weighted_error(calibrated, test),
            "train_calibrated": weighted_error(calibrated, train),
            "phi_UE0": calibrated.theta[2],
        }
        for column in ["mu", "EX_ac_e", "EX_o2_e", "EX_co2_e"]:
            measured = test[column].to_numpy(dtype=float)
            seen = ~np.isnan(measured)
            for label, sim in [("initial", sim_initial), ("calibrated", sim_calibrated)]:
                record[f"MAE_{column}_{label}"] = (
                    float(np.abs(measured[seen] - sim[column].to_numpy()[seen]).mean())
                    if seen.any() else np.nan
                )
        rows.append(record)
        print(f"{group}: {record['test_initial']:.2e} -> {record['test_calibrated']:.2e}")
    table = pd.DataFrame(rows)
    improved = int((table["test_calibrated"] < table["test_initial"]).sum())
    print(f"improved in {improved} of {len(table)} datasets")
    _save(table, args.outdir, "cross_validation")


def fluxes_13c(args) -> None:
    """Score intracellular fluxes that never entered the objective function."""
    data = load_phenotypes(args.phenotypes)
    initial = PAMCore.from_mat(args.model)
    calibrated = PAMCore.from_mat(args.model)
    calibrate(calibrated, data, "alternating", ALGORITHMS[args.algorithm], seed=args.seed,
              settings=Settings(n_keff=args.n_keff, max_iter=args.max_iter))

    sheet = pd.read_excel(args.phenotypes, sheet_name="Fluxes")
    measured = set(sheet["Reaction_ID"])
    wanted = args.flux_reactions
    reactions = [r for r in wanted if r in initial.idx and r in measured]
    if not reactions:
        raise SystemExit(
            "none of the requested reactions are both measured and in the model")
    rows = []
    for study in sheet.columns[3:]:
        v_glc = float(sheet.loc[sheet.Reaction_ID == "EX_glc__D_e", study].iloc[0])
        for label, pam in [("initial", initial), ("calibrated", calibrated)]:
            v, _ = pam.solve(v_glc)
            if v is None:
                continue
            for reaction in reactions:
                reverse = pam.idx.get(reaction + "_neg")
                rows.append({
                    "study": study, "model": label, "reaction": reaction,
                    "measured": float(sheet.loc[sheet.Reaction_ID == reaction, study].iloc[0]),
                    "simulated": v[pam.idx[reaction]] - (v[reverse] if reverse else 0.0),
                })
    table = pd.DataFrame(rows)
    for label in ["initial", "calibrated"]:
        subset = table[table.model == label]
        mae = np.abs(subset.measured - subset.simulated).mean()
        r = np.corrcoef(subset.measured, subset.simulated)[0, 1]
        print(f"{label}: MAE {mae:.2f} mmol/gDW/h | r {r:.2f}")
    _save(table, args.outdir, "fluxes_13c")


EXPERIMENTS = {
    "baseline": baseline,
    "algorithms": algorithms,
    "keff-count": keff_count,
    "hypothesis": hypothesis,
    "cross-validation": cross_validation,
    "fluxes-13c": fluxes_13c,
}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="pamcal", description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("experiment", choices=sorted(EXPERIMENTS))
    parser.add_argument("--model", default="data/model_data.mat")
    parser.add_argument("--phenotypes", default="data/Ecoli_phenotypes_py_rev.xls")
    parser.add_argument("--outdir", default="results", type=Path)
    parser.add_argument("--algorithm", default="PSO", choices=sorted(ALGORITHMS))
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--seeds", type=int, default=3, help="number of seeds per setting")
    parser.add_argument("--n-keff", dest="n_keff", type=int, default=4)
    parser.add_argument("--max-iter", dest="max_iter", type=int, default=10)
    parser.add_argument(
        "--flux-reactions", dest="flux_reactions", nargs="+",
        default=["PGI", "G6PDH2r", "CS", "ICL", "PPC", "ME1", "ME2"],
        help="intracellular reactions scored by the fluxes-13c experiment",
    )
    args = parser.parse_args(argv)

    for path in (args.model, args.phenotypes):
        if not Path(path).exists():
            parser.error(f"{path} not found. See data/README.md for how to obtain it.")
    EXPERIMENTS[args.experiment](args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
