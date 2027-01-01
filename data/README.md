# Input data

Neither file is redistributed here. Both belong to their authors.

## `model_data.mat`

The *E. coli* core network in matrix form: `S`, `lb`, `ub`, `keff` and `rxns`.
Supplied by the course teacher (Prof. Pedro Saa, PUC). Ask him for a copy.

`keff` is `kcat / M_e` in mmol/g/h, so the protein cost of a reaction is
`v_i / keff_i` directly. `NaN` marks a reaction without an enzyme. Reversible
reactions appear as `RXN` and `RXN_neg`, which share one enzyme.

The network itself is the published `e_coli_core` model of Orth, Thiele &
Palsson (2010), available from [BiGG](http://bigg.ucsd.edu/models/e_coli_core).

## `Ecoli_phenotypes_py_rev.xls`

Growth rates and exchange fluxes from 11 studies, plus a `Fluxes` sheet of ¹³C
intracellular fluxes. It ships with
[PAMparametrizer](https://github.com/iAMB-RWTH-Aachen/PAModelpy).

Sheets used:

- `Yields`: one row per condition, with `EX_glc__D_e`,
  `BIOMASS_Ec_iML1515_core_75p37M`, `EX_ac_e`, `EX_o2_e`, `EX_co2_e` and
  `Reference`.
- `Fluxes`: `Reaction_ID` and one column per study.

Put both files in this directory, or pass `--model` and `--phenotypes`.
