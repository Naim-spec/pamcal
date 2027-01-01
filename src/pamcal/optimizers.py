"""pymoo problems and the three global optimisers compared in the study."""

from __future__ import annotations

import numpy as np
import pandas as pd
from pymoo.algorithms.soo.nonconvex.ga import GA
from pymoo.algorithms.soo.nonconvex.nrbo import NRBO
from pymoo.algorithms.soo.nonconvex.pso import PSO
from pymoo.core.problem import Problem
from pymoo.operators.crossover.sbx import SBX
from pymoo.operators.mutation.pm import PM
from pymoo.optimize import minimize

from .data import weighted_error
from .model import SECTOR_LB, SECTOR_UB, PAMCore, free_indices, full_theta

#: Each keff may move between keff/10**F and keff*10**F within one iteration.
LOG_FACTOR = 1.0
#: Population size of every algorithm.
POP_SIZE = 20


def _initial_population(problem: Problem, x0: np.ndarray, seed: int) -> np.ndarray:
    """Random population inside the bounds, with the previous solution first.

    Keeping x0 means each iteration restarts where the last one stopped.
    """
    rng = np.random.default_rng(seed)
    population = rng.uniform(problem.xl, problem.xu, size=(POP_SIZE, problem.n_var))
    population[0] = x0
    return population


def run_pso(problem, x0, seed=1, n_eval=400):
    algorithm = PSO(pop_size=POP_SIZE, sampling=_initial_population(problem, x0, seed))
    return minimize(problem, algorithm, ("n_eval", n_eval), seed=seed, verbose=False)


def run_ga(problem, x0, seed=1, n_eval=400):
    algorithm = GA(
        pop_size=POP_SIZE, sampling=_initial_population(problem, x0, seed),
        crossover=SBX(prob=0.8, eta=15), mutation=PM(prob=0.9, eta=20),
    )
    return minimize(problem, algorithm, ("n_eval", n_eval), seed=seed, verbose=False)


def run_nrbo(problem, x0, seed=1, n_eval=400):
    algorithm = NRBO(
        pop_size=POP_SIZE, deciding_factor=0.6,
        sampling=_initial_population(problem, x0, seed),
    )
    return minimize(problem, algorithm, ("n_eval", n_eval), seed=seed, verbose=False)


#: Optimisers available by name.
ALGORITHMS = {"PSO": run_pso, "GA": run_ga, "NRBO": run_nrbo}


class KeffProblem(Problem):
    """Decision variables are log10 scaling factors on the selected keff."""

    def __init__(self, pam: PAMCore, data: pd.DataFrame, selection: list[str]):
        n = len(selection)
        super().__init__(
            n_var=n, n_obj=1,
            xl=-LOG_FACTOR * np.ones(n), xu=LOG_FACTOR * np.ones(n),
        )
        self.pam = pam
        self.data = data
        self.selection = selection
        self.base = pam.keff.copy()

    def apply(self, log_factors) -> np.ndarray:
        """Write the scaled keff into the model; RXN and RXN_neg move together."""
        keff = self.base.copy()
        for group, factor in zip(self.selection, log_factors, strict=True):
            for i in self.pam.groups[group]:
                keff[i] = self.base[i] * 10 ** factor
        self.pam.set_keff(keff)
        return keff

    def _evaluate(self, x, out, *args, **kwargs):
        errors = []
        for individual in x:
            self.apply(individual)
            errors.append(weighted_error(self.pam, self.data))
        out["F"] = np.array(errors)


class SectorProblem(Problem):
    """Decision variables are the free entries of theta, with phi_UE >= 0 at max uptake."""

    def __init__(self, pam: PAMCore, data: pd.DataFrame):
        free = free_indices()
        super().__init__(
            n_var=len(free), n_obj=1, n_ieq_constr=1,
            xl=SECTOR_LB[free], xu=SECTOR_UB[free],
        )
        self.pam = pam
        self.data = data

    def _evaluate(self, x, out, *args, **kwargs):
        errors, constraints = [], []
        for individual in x:
            theta = full_theta(individual)
            self.pam.set_sectors(theta)
            errors.append(weighted_error(self.pam, self.data))
            constraints.append(-(theta[2] + self.pam.v_glc_max * theta[3]))
        out["F"] = np.array(errors)
        out["G"] = np.array(constraints)


class JointProblem(Problem):
    """Sector parameters and keff in a single vector, for the simultaneous mode."""

    def __init__(self, pam: PAMCore, data: pd.DataFrame, selection: list[str]):
        self.free = free_indices()
        self.keff_problem = KeffProblem(pam, data, selection)
        n = len(selection)
        xl = np.concatenate([SECTOR_LB[self.free], -LOG_FACTOR * np.ones(n)])
        xu = np.concatenate([SECTOR_UB[self.free], LOG_FACTOR * np.ones(n)])
        super().__init__(n_var=len(xl), n_obj=1, n_ieq_constr=1, xl=xl, xu=xu)
        self.pam = pam
        self.data = data

    def apply(self, individual) -> np.ndarray:
        n_free = len(self.free)
        theta = full_theta(individual[:n_free])
        self.pam.set_sectors(theta)
        self.keff_problem.apply(individual[n_free:])
        return theta

    def _evaluate(self, x, out, *args, **kwargs):
        errors, constraints = [], []
        for individual in x:
            theta = self.apply(individual)
            errors.append(weighted_error(self.pam, self.data))
            constraints.append(-(theta[2] + self.pam.v_glc_max * theta[3]))
        out["F"] = np.array(errors)
        out["G"] = np.array(constraints)
