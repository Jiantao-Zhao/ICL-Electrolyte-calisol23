# `data/` — How to obtain CALiSol-23

The CALiSol-23 dataset is **not redistributed in this repository**. Please download
it from the original source and place the two CSV files here so the scripts find
them at the expected default paths:

```
data/
├── calisol23.csv          ← the cleaned conductivity table
├── calisolsmile.csv       ← SMILES strings for salts and solvents
└── README.md              ← this file
```

## Source

CALiSol-23 was published in *Scientific Data* (2024) under the CC BY 4.0
license. The dataset's permanent record (with all data files) is reachable
through the paper's DOI:

> *CALiSol-23: Experimental electrolyte conductivity data for various Li-salts
> and solvent combinations.* Scientific Data (2024). DOI:
> [10.1038/s41597-024-03575-8](https://doi.org/10.1038/s41597-024-03575-8).

Open the DOI page, locate the **"Data Records" / "Data availability"** section
of the paper — it links to the deposit (typically Figshare or a similar
repository) where the raw CSV and supplementary metadata files are hosted.

## Why we don't include the data

CC BY 4.0 *does* permit redistribution with attribution, but we choose not to
re-host the dataset here so that:

- there is no ambiguity about whether the file in this repo has been altered,
- users always pull the canonical, version-stamped record from the upstream
  publisher, and
- the repository stays small.

## What the scripts expect

`scripts/icl_experiment.py` calls `load_data("data/calisol23.csv")`. Concretely
the loader (`load_data` in `scripts/icl_experiment.py`) drops rows with missing
or non-positive `k`, normalises the salt-name column, and filters to rows with
at least one solvent fraction > 0. After cleaning the dataset has **13 270
rows** with seed=42, matching every number reported in `RESULTS.md`.

If your downloaded CSV differs in column naming, see the field reference in
`CLAUDE.md` (§"Dataset: CALiSol-23") to map your version onto the columns
this repo expects: `k, T, c, c units, salt, solvent ratio type, EC, PC, DMC,
EMC, DEC, …` (37 solvent columns total).

## Citation

When using CALiSol-23, please cite the *Scientific Data* paper above. When using
this repository's analysis on top of it, an additional citation to this repo
is appreciated but not required — the MIT license imposes no such constraint.
