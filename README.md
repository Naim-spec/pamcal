# pamcal — calibrating protein allocation models by global optimisation

[![tests](https://github.com/Naim-spec/pamcal/actions/workflows/ci.yml/badge.svg)](https://github.com/Naim-spec/pamcal/actions/workflows/ci.yml)

Protein allocation models (PAMs) extend flux balance analysis with a proteome
budget, which lets them reproduce phenomena such as acetate overflow in
*Escherichia coli*. Their parameters — the turnover numbers and the size of the
translational and unused-enzyme sectors — cannot be measured directly.

This package calibrates **both sets at once**, alternating between them and
re-ranking the enzymes by their control over growth at every iteration. It was
written for the course *IIQ3823 Optimización de Redes Metabólicas* at the
Pontificia Universidad Católica de Chile.

## What it does

```
sum_i v_i / keff_i  +  (phi_T0 + w_T * mu)  +  (phi_UE0 + w_UE * v_glc)  <=  P_tot
```

Each experimental condition is one linear program (HiGHS). A global optimiser
(PSO, GA or NRBO, through [pymoo](https://pymoo.org)) minimises the weighted
squared error between measured and simulated growth and exchange fluxes.

Enzymes are ranked by `d mu / d ln(keff)`, read off the dual of the LP, so the
optimiser only moves the few that actually control growth.

## Results on *E. coli* core, 52 conditions from 11 studies

| | Initial model | Calibrated (alternating, PSO, top-4) |
|---|---|---|
| Weighted error | 1.12·10⁻¹ | 4.1·10⁻² |
| R² growth rate | 0.945 | 0.931 |
| R² acetate | −0.39 | 0.87 |
| R² O₂ | 0.80 | 0.89 |
| R² CO₂ | −0.05 | 0.44 |
| keff modified | — | 6 |

The initial model secretes no acetate at any uptake rate; the calibrated one
places the onset of overflow near 5.7 mmol/gDW/h, where the data put it.

**What the calibration does not give you.** Runs that fit equally well end up
with very different values of `phi_UE0` and of the individual keff, and
intracellular fluxes stay poorly predicted against ¹³C data (r = 0.18). The
problem is not identifiable from exchange data alone, so the fitted keff are one
solution among many and should not be read as in vivo turnover numbers.

## Install

```bash
git clone https://github.com/<your-account>/pamcal.git
cd pamcal
pip install -e ".[dev]"
pytest            # 40 tests, no study data needed
```

Python 3.10 or newer.

## Data

The two input files are not redistributed here; see
[`data/README.md`](data/README.md) for how to obtain them.

## Use

```bash
pamcal baseline                      # calibrate once, write tables and figures
pamcal algorithms --seeds 4          # compare PSO, GA and NRBO
pamcal keff-count --seeds 3          # 4, 10, 15 or all 47 enzymes free
pamcal hypothesis --seeds 3          # joint vs keff-only vs sectors-only
pamcal cross-validation              # leave one study out
pamcal fluxes-13c                    # score intracellular fluxes
```

Everything lands in `results/`. Add `--help` for the options.

As a library:

```python
from pamcal import PAMCore, calibrate, load_phenotypes, weighted_error

data = load_phenotypes("data/Ecoli_phenotypes_py_rev.xls")
pam = PAMCore.from_mat("data/model_data.mat")
history = calibrate(pam, data, mode="alternating", seed=1)
print(weighted_error(pam, data))
```

## Layout

```
src/pamcal/
  model.py        PAM and its linear program
  data.py         phenotypes, objective function, enzyme sensitivity
  optimizers.py   pymoo problems, PSO/GA/NRBO
  schemes.py      the four calibration modes
  plots.py        figures
  experiments.py  command line interface
tests/            toy network, so the suite runs without the study data
```

## Method notes

- **Alternating vs simultaneous.** Both reach ≈4.1·10⁻², but alternating is far
  more reproducible across seeds (8·10⁻⁵ vs 4·10⁻³), as it splits a coupled
  5-variable problem into subproblems of 4 and 1.
- **Sectors alone are not enough.** Fitting only `phi_UE0` leaves the error at
  1.11·10⁻¹: overflow cannot appear without moving the keff.
- **More free keff does not help.** 4, 15 and all 47 give the same error; the
  larger sets only add dispersion and runtime.
- **Gas measurements matter.** Holding out the study that carries most of the
  O₂ and CO₂ data degrades the fit sharply (3.6·10⁻² → 1.6).
- A run never accepts a worse model than it started from.

## Credits and licence

Course project by Naïm Moukawane, Donnatella Monardes Choque, Antonia Moya Vergara, Ana Pavlovic López, Ana Rodelo Gaitán. 
Published with their agreement. The alternating scheme, the code and the experiments are ours; the
PAM formulation is from Alter et al. (2021) and the benchmark is
PAMparametrizer (van den Bogaard et al., 2026).

Code under the MIT licence (see `LICENSE`). The input data are not covered by
it and belong to their authors.

### References

- Alter, Blank & Ebert (2021). *mSystems* 6, e00625-20.
- van den Bogaard, Saa & Alter (2024). *Bioinformatics*, btae691.
- van den Bogaard et al. (2026). Preprint, doi:10.21203/rs.3.rs-9383378/v1.
- Orth, Thiele & Palsson (2010). *Nat. Biotechnol.* 28, 245–248.
