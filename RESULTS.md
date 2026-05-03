# ICL-Electrolyte: Experiment Log

Runs completed on **2026-05-02**, model **deepseek-v4-flash**, dataset **CALiSol-23** (13,270 rows after cleaning), seed=42, test_size=0.1, n_test=50, n_shot=8.

---

## 1. Three-way comparison (n=50 same test set)

| Metric         | KNN (k=5) | **ICL similarity** (32k tok) | ICL random (32k tok) |
|----------------|-----------|------------------------------|----------------------|
| n parsed       | 50/50     | **50/50**                    | **50/50**            |
| MAE (mS/cm)    | 0.542     | **0.190**                    | 1.504                |
| RMSE           | 1.171     | **0.728**                    | 2.286                |
| log-MAE        | 0.081     | **0.027**                    | 0.237                |
| R²             | 0.866     | **0.948**                    | 0.489                |
| Wall time      | <1s       | 72 min                       | 159 min              |
| Mean s/call    | n/a       | 87 s                         | 191 s                |

**Headline finding**: ICL with similarity selector dominates (R² 0.948); replacing the selector with random sampling collapses ICL to **R² 0.489 — worse than the KNN baseline (0.866)**. The few-shot retrieval mechanism, not raw LLM capacity, is the dominant performance driver. Random selector also runs ~2.2× slower per call because the model spends 3× more reasoning tokens trying to compensate for irrelevant examples.

**Random at 16k tokens (preliminary)** had 14/50 timeouts and apparent R²=0.17 — the 14 missing samples were the hardest cases, biasing the surviving 36 toward "easy" examples. With 32k budget all 50 succeed, and the apparent R² rises to 0.489 (still well below KNN).

### Reasoning model gotcha

`deepseek-v4-flash` is a reasoning model: completion tokens cover both the hidden reasoning trace and the final answer. With small `max_tokens` the visible content is empty (`finish_reason='length'`). The original script's `max_tokens=16` produced 0 parses; we iterated:

| max_tokens | Parse rate (similarity, n=50) |
|---|---|
| 16   | 0%   |
| 512  | 0%   |
| 2048 | 0%   |
| 8192 | 40%  |
| 16384 | 92% |
| **32768** | **100%** |

Most "easy" calls finish in 5–10k completion tokens; outliers spend 15–18k on cross-checks. Random selector's reasoning is ~3× longer (40–55k chars vs 14–18k), driving wall time up ~2×.

---

## 2. Pattern mining on n=20 reasoning traces (similarity selector)

### 2a. Pattern frequency — what does the LLM actually do?

| Pattern | % traces using | Mean mentions/trace |
|---|---|---|
| Explicit equations (= ..., 10^x, exp(...)) | 85% | **149** |
| Hedging language ("approximately", "around") | 95% | 46 |
| **Arrhenius fit** (`log σ ~ -Ea/T`) | **80%** | **27** |
| Self-correction ("wait, actually") | 95% | 19 |
| Linear interpolation | 85% | 10 |
| Cross-check / sanity-check | 95% | 5 |
| Polynomial / quadratic fit | 70% | 4 |
| Salt-specific chem (LiPF6, LiBF4, ...) | 80% | 3 |
| **VTF fallback** | **40%** | 1.5 |
| Monotonicity check | 70% | 2 |
| Uncertainty marker | 40% | 0.6 |
| Ion pairing | 30% | 0.6 |
| Viscosity | 25% | 0.4 |
| Solvation / coordination | 0–20% | low |

**Takeaway**: Arrhenius is the absolute default (80%); VTF is the secondary fallback (40%). Self-correction is near-universal (95%, ~19/trace) — model is highly self-reflective, not pattern-matching.

### 2b. Pattern → mean abs error (the most actionable table)

Filter to medium-frequency patterns (n_used between 5 and 14) to avoid confounding from "almost everyone uses it":

| Pattern | n_used | err when used | err when unused | Δ |
|---|---|---|---|---|
| 🟢 **Temperature window analysis** | 7 | 0.085 | 0.216 | **−0.132** |
| 🟢 Viscosity reasoning | 5 | 0.128 | 0.185 | −0.057 |
| 🔴 **VTF fallback** | 8 | 0.304 | 0.081 | **+0.223** |
| 🔴 **Uncertainty marker** | 8 | 0.330 | 0.064 | **+0.266** |
| 🔴 **Ion pairing physics** | 6 | 0.393 | 0.075 | **+0.318** |

**Interpretation**:
- 🟢 When the model **partitions T into regimes** or **invokes viscosity**, its predictions are *more* accurate. These are signals it is doing the right physics.
- 🔴 When the model invokes **VTF**, **uncertainty language**, or **ion-pairing physics**, error spikes 3–5×. These are *struggle markers* — the model retreats to less-confident frameworks when Arrhenius interpolation fails.

### 2c. Reasoning length vs error

| Reasoning chars | n | mean abs_err |
|---|---|---|
| 0.8–9.6k | 4 | 0.071 |
| 9.6–21k | 4 | 0.067 |
| 21–25k | 4 | 0.126 |
| 25–33k | 4 | **0.026** |
| **33–61k** | **4** | **0.562** |

Above 33k characters, error explodes ~8×. Long reasoning ≠ careful reasoning — it indicates the model is stuck.

---

## 3. Worst-trace case study: idx=9 (error 1.82 mS/cm, vs median 0.07)

**Query**: LiBF4 in PC(70%)/DEC(30%), 0.76 mol/kg, 282.9 K. True σ = **2.41**, predicted **0.595**.

**8 in-context neighbors**:

| c (mol/kg) | T (K) | σ (mS/cm) | Note |
|---|---|---|---|
| 0.67 | 282.9 | 2.47 | consistent cluster |
| 0.68 | 282.9 | 2.50 | consistent cluster |
| 0.77 | 282.9 | **0.37** | ⚠️ outlier |
| 0.87 | 282.9 | 2.34 | consistent cluster |
| 0.88 | 282.9 | 2.38 | consistent cluster |
| 0.75 | 292.6 | 2.99 | — |
| 0.76 | 292.6 | **0.64** | ⚠️ outlier |
| 0.77 | 272.9 | 1.91 | — |

**The truth (2.41) ≈ median of the 4 cluster points at 282.9 K (2.42).** Outliers are noise.

**Reasoning trace shows the model identified the outliers**:
> "Could it be that the 0.77 measurement at 282.9 is actually a different temperature? Or perhaps an **experimental error**?"

**But used them anyway** via proximity-weighted linear interpolation:
> "Slope from (0.68, 2.50) to (0.77, 0.37) = −23.7. At x=0.76: 0.61. I'll output 0.595."

### Three lessons from this single trace

1. **Model has the discrimination but lacks the courage**: it can name an outlier as "experimental error" but defaults to using all 8 in-context points anyway. **Possible fix**: prompt instruction explicitly granting permission to drop inconsistent points.
2. **Inverse-distance weighting ≠ robust statistics**: with noisy in-context examples, median of the cluster would have been correct. **Possible fix**: pre-filter selector outputs with MAD (median absolute deviation), or teach robustness in the prompt.
3. **Long reasoning ≈ struggle**: this trace is 45,248 chars — squarely in the 33–61k bucket where mean error is 0.56. Length confirmed as a usable uncertainty proxy.

---

## 4. Implications for the BO roadmap

The original BO-ICL approach (Ramos et al. 2026) obtains uncertainty by **sampling each query 10× at T=0.7** and taking std — slow and costly. Our trace analysis suggests a **cheaper proxy** computable from a *single* deterministic call:

```
σ_unc ≈ f(reasoning_chars, has_VTF, has_uncertainty_marker, has_ion_pairing)
```

A simple linear regression on these four features (fitted on labeled traces) could give a UCB-style uncertainty estimate at ~10× lower API cost. **TODO**: validate this on the 50-trace dataset once random patch completes (gives 50 + 20 = 70 labeled traces total).

---

## 5. File map

| File | Contents |
|---|---|
| `icl_experiment.py` | Main runner. Saves aggregate JSON + per-sample CSV + reasoning JSONL. |
| `analyze_traces.py` | Pattern miner (regex-based feature extraction + error stratification). |
| `results/icl_results_similarity.json` | Aggregate metrics, similarity selector, n=50, 32k tokens. |
| `results/icl_results_similarity_predictions.csv` | Per-sample predictions (idx, true_k, pred_k, tokens). |
| `results/icl_results_random.json` | Aggregate, random selector, n=50, 32k tokens. |
| `results/icl_traces_similarity_traces.jsonl` | 20 full reasoning traces (early batch) with `reasoning_content`. |
| `results/icl_traces_similarity50_traces.jsonl` | 50 full reasoning traces (later batch) — primary dataset for trace mining. |

---

## 6. Open TODOs

- [x] Random-selector patch run (32k tok, n=50) — done, 50/50 parsed, R²=0.489.
- [ ] Random-selector trace collection (current random run did NOT save reasoning — script was launched before trace-saving was added).
- [ ] Fit `σ_unc = f(features)` regressor on combined trace dataset.
- [ ] Read the worst 3–5 random-selector traces — compare failure modes to similarity's.
- [ ] BO virtual-screening protocol (CLAUDE.md §"BO Optimization Benchmark") — uses this surrogate.
- [ ] Try selector improvements: SMILES embeddings, cosine distance, learned weights.
- [ ] Try prompt change: explicit permission to discard outliers (test on idx=9 first).
