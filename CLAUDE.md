# ICL-Electrolyte Project

## Goal

Evaluate whether **in-context learning (ICL)** with a frozen LLM (DeepSeek) can serve as an effective surrogate model for predicting **ionic conductivity** of lithium battery electrolyte formulations, and compare it against conventional ML baselines (KNN, potentially bamboo-mixer as SOTA).

The longer-term goal is to adapt the **BO-ICL** framework (Ramos et al., ACS Central Science 2026) to the electrolyte design space, enabling sample-efficient Bayesian optimization of electrolyte formulations without explicit model training or feature engineering.

---

## Key Reference Paper

**"Bayesian Optimization of Catalysis with In-Context Learning"**
Ramos, Michtavy, White, Porosoff — ACS Central Science, accepted March 2026
DOI: https://doi.org/10.1021/acscentsci.5c02418
File: `bayesian-optimization-of-catalysis-with-in-context-learning.pdf`

### Core ideas from the paper

- LLMs used as **frozen surrogate models** via ICL — no weight updates needed
- Materials represented as **natural language** (synthesis conditions, reaction parameters)
- **AskTell loop**: Ask (query a candidate) → Tell (append observed result to context) → repeat
- Uncertainty estimated from LLM output distribution (entropy or dispersion of the predicted value)
- Benchmarks: GPT-3.5, GPT-4o, Gemini-2.5-flash vs. KNN, KRR, GPR
- Key hyperparameters: k (few-shot examples), temperature T=0.7, uncertainty scaling factor=5
- `gpt-4o-2024-08-06` generally outperforms other LLMs on regression; KRR achieves highest correlation but lacks uncertainty estimates
- GitHub: https://github.com/ur-whitelab/BO-ICL

---

## Dataset: CALiSol-23

**Source**: DTU / Scientific Data 2024
**Paper**: "CALiSol-23: Experimental electrolyte conductivity data for various Li-salts and solvent combinations"
DOI: https://doi.org/10.1038/s41597-024-03575-8
**License**: CC BY

### File: `calisol23.csv`

| Field | Description |
|---|---|
| `k` | Ionic conductivity (mS/cm) — **target variable** |
| `T` | Temperature (K), range 194–477 K |
| `c` | Salt concentration, range 0–4 |
| `c units` | `mol/kg` (86%) or `mol/l` (14%) |
| `salt` | Li salt name (14 unique: LiPF6, LiBOB, LiBF4, LiAsF6, ...) |
| `solvent ratio type` | `w` (wt%, 83%), `v` (vol%), `mol` (mol%) |
| `EC`, `PC`, `DMC`, ... (38 cols) | Solvent fraction in the mixture (0 = absent) |

**Stats after cleaning** (k > 0, no NaN):
- 13,270 rows
- Most common solvents: PC (82%), DEC (46%), EC (28%)
- Most common salts: LiPF6 (35%), LiBOB (28%), LiBF4 (22%)
- k range: ~0.001–38 mS/cm; mostly binary solvent systems (73%), some single (17%) and ternary/quaternary (10%)

### File: `calisolsmile.csv`

SMILES strings for 51 Li salts and solvents. Useful if molecular features are needed for encoding.

---

## ICL Experimental Setup

### Prompt format (LIFT-style, from BO-ICL paper)

Each in-context example is a natural language sentence:

```
Electrolyte: LiPF6 in EC (33 wt%) / DEC (67 wt%), 1.0 mol/kg, 298.1 K
Ionic conductivity: 6.8200 mS/cm
```

The query has `?` in place of the target value. The LLM replies with a single float.

### Few-shot example selection strategies

- **Similarity** (default): KNN in feature space (solvent vector + one-hot salt + c + T). Finds chemically similar formulations.
- **Random**: random sample from training set.

### Hyperparameters to sweep (per BO-ICL paper Section 5.3)

| Parameter | Recommended start | Notes |
|---|---|---|
| `n_shot` (k) | 8 | Paper uses 5 for catalysis; electrolytes may benefit from more |
| Temperature | 0.0 for regression | Set to 0.7 if uncertainty estimation needed |
| Selector | similarity | Mimics KNN-like mechanism shown to underlie ICL efficacy |

---

## Files

```
ICL-Electrolyte/
├── CLAUDE.md                  ← this file
├── README.md                  ← public-facing entry point
├── ARTICLE.md                 ← Zhihu-style narrative writeup
├── RESULTS.md                 ← experiment log
├── scripts/                   ← icl_experiment.py + analyze_traces.py + fit_uncertainty_proxy.py + bo_loop.py
├── data/                      ← README.md (calisol23.csv NOT in repo — download per data/README.md)
├── tests/                     ← test_deepseek_api.py, test_outlier_prompt.py
└── results/                   ← *.json, *.csv, *.jsonl outputs (derived from CALiSol-23)
```

---

## Running Experiments

### Install dependencies

```bash
pip install openai pandas numpy scikit-learn tqdm
```

### Dry run (inspect prompt, no API call)

```bash
python scripts/icl_experiment.py --dry_run
```

### KNN baseline only

```bash
python scripts/icl_experiment.py --n_test 200
```

### Full ICL experiment

```bash
export DEEPSEEK_API_KEY=sk-...

python scripts/icl_experiment.py \
  --api_key $DEEPSEEK_API_KEY \
  --n_shot 8 \
  --n_test 200 \
  --selector similarity \
  --max_tokens 32768 \
  --output results/icl_results.json
```

### Key CLI arguments

| Argument | Default | Description |
|---|---|---|
| `--n_shot` | 8 | Number of few-shot examples per query |
| `--n_test` | 50 | Number of test samples (-1 = full test set) |
| `--selector` | similarity | `similarity` or `random` |
| `--test_size` | 0.1 | Fraction held out for testing |
| `--model` | `deepseek-chat` | Any OpenAI-compatible model string |
| `--dry_run` | False | Print example prompt only |

---

## Evaluation Metrics

| Metric | Description |
|---|---|
| MAE (mS/cm) | Mean absolute error in original units |
| RMSE (mS/cm) | Root mean squared error |
| log-MAE | MAE in log₁₀ space — more meaningful across orders of magnitude |
| R² | Coefficient of determination |

**KNN baseline** (k=5, n=200): MAE=0.55, RMSE=1.47, log-MAE=0.09, R²=0.84

---

## Planned Comparisons

| Model | Type | Status |
|---|---|---|
| KNN (k=5) | Classical ML baseline | Done |
| DeepSeek ICL (similarity, k=8) | LLM ICL | Pending — needs API key |
| DeepSeek ICL (random, k=8) | LLM ICL ablation | Pending |
| bamboo-mixer | SOTA (Nature MI 2025) | Future — HuggingFace: `ByteDance-Seed/bamboo_mixer` |

---

## BO Optimization Benchmark: Virtual Screening Protocol

The ultimate evaluation goal is not regression accuracy alone, but **optimization efficiency** — how quickly can BO-ICL identify the highest-conductivity formulations from a candidate pool, simulating a real experimental campaign.

### Holdout pool construction

From the full cleaned dataset (13,270 rows), set aside a **holdout pool of 2,000 points** before any model training. This pool is constructed via **stratified sampling by ionic conductivity (k)**:

- Divide the k distribution into quantile-based bins (e.g. 5 bins: 0–20%, 20–40%, 40–60%, 60–80%, 80–100% of the k range)
- Sample ~400 points per bin so that the holdout contains a balanced mix of low-, mid-, and high-conductivity formulations
- The remaining ~11,270 points form the **context pool** (played as the LLM's memory / initial training data for baselines)

Rationale: stratified sampling prevents the holdout from being dominated by mid-range values and ensures that high-conductivity "hits" are present in sufficient number to measure convergence.

### BO virtual screening simulation

The holdout pool acts as the **unknown candidate library** — analogous to a real lab's shelf of untested formulations. The BO loop proceeds as follows:

```
Initialise: reveal a small seed set (e.g. 10 random points) to the model.

For each round r = 1, 2, ..., R:
  1. Ask  — score all remaining candidates using the surrogate (ICL or baseline).
             Rank by acquisition function (e.g. Upper Confidence Bound: μ + β·σ).
  2. Select — pick the top-b candidates (batch size b, e.g. b = 10 or 20).
  3. Tell  — reveal their true k values from the holdout; append to context.
  4. Record — log which fraction of the true top-K% have been found so far.
```

This mirrors a real R&D scenario where a team runs a batch of experiments per week, and wants to find the best electrolytes with as few experiments as possible.

### Primary BO evaluation metrics

| Metric | Definition |
|---|---|
| **Hit rate @ round r** | Fraction of true top-5% (or top-10%) candidates found after r rounds |
| **Best-so-far curve** | Max k observed as a function of cumulative experiments run |
| **Rounds to 90% of max** | How many rounds to discover a candidate within 10% of the holdout's global maximum k |
| **Area Under the Discovery Curve (AUDC)** | Area under the best-so-far curve, normalised — higher = faster convergence |

### Baselines for BO comparison

| Strategy | Description |
|---|---|
| Random | Uniform random selection each round (lower bound) |
| Greedy KNN | KNN regression score, no uncertainty, pure exploitation |
| BO-KNN (UCB) | KNN mean + bootstrap uncertainty, UCB acquisition |
| **BO-ICL (DeepSeek)** | LLM ICL surrogate + dispersion-based uncertainty, UCB acquisition |
| bamboo-mixer + UCB | SOTA regression model as surrogate (future) |

### Implementation notes

- Batch size `b`: start with 10 (reflects a realistic weekly experiment throughput)
- Acquisition function: UCB with β=1.0; sweep β ∈ {0.5, 1.0, 2.0} to balance explore/exploit
- Uncertainty for ICL: sample the LLM `n_samples=10` times at T=0.7, take std of predictions as σ
- Uncertainty scaling factor: 5 (per BO-ICL paper Section 5.2)
- Seed set: 10 randomly chosen points from the holdout, same across all methods for fair comparison
- Repeat each method with 3–5 independent random seeds; report mean ± std of AUDC

---

## Notes & Observations

- The dataset is heavily concentrated around PC + DEC binary systems with LiBOB/LiPF6, which creates distribution shift risk for rare solvent combos.
- Concentration units are inconsistent (mol/kg vs mol/l) — the current script does not normalise between units. Consider converting everything to mol/l if the model is sensitive to this.
- Negative k values (0.7% of rows) and NaN are dropped during loading.
- Per the BO-ICL paper, ICL accuracy improves significantly with more context examples (N); the electrolyte regression task may require k > 5 to match KNN.
- Temperature scaling (T=0.7 in the LLM call) + multiple samples → uncertainty estimate for BO acquisition function.
