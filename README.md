# ICL-Electrolyte

Can a frozen reasoning LLM serve as a surrogate model for predicting **ionic conductivity of lithium battery electrolytes** — and ultimately drive Bayesian optimisation of formulations? This repo is a focused, honest exploration of that question on the [CALiSol-23 dataset](https://doi.org/10.1038/s41597-024-03575-8), using **DeepSeek-V4-Flash** (a reasoning model) for in-context learning.

The work is inspired by Ramos et al., *Bayesian Optimization of Catalysis with In-Context Learning* (ACS Cent. Sci. 2026, [DOI](https://doi.org/10.1021/acscentsci.5c02418); [BO-ICL repo](https://github.com/ur-whitelab/BO-ICL)). Where they applied ICL to catalysis, we apply it to lithium battery electrolytes — and dig into the LLM's reasoning traces to see *what* the model is actually doing.

For the narrative version with reflections, see [`ARTICLE.md`](ARTICLE.md).

---

## TL;DR results (same 50 test points, n_shot=8, deepseek-v4-flash)

| Strategy | MAE (mS/cm) | RMSE | log-MAE | R² |
|---|---|---|---|---|
| KNN baseline (k=5) | 0.542 | 1.171 | 0.081 | 0.866 |
| **ICL + similarity selector** | **0.184** | **0.767** | **0.016** | **0.942** |
| ICL + random selector (ablation) | 1.504 | 2.286 | 0.237 | 0.489 |

- **ICL with KNN-based example selection beats the KNN baseline cleanly** (MAE −66%).
- **Replacing the selector with random sampling collapses ICL to below the KNN baseline.** The retrieval mechanism, not raw LLM capacity, is the dominant performance driver.
- A single sentence in the prompt — *"you may exclude inconsistent outliers"* — turns the worst-case test sample's error from **1.82 → 0.021 mS/cm** (≈87× reduction).
- Reasoning-trace pattern mining surfaces interpretable signals (Arrhenius / VTF use, self-correction count, "data suspicion" markers), but a cheap σ-proxy built from these features held up at n=20 (Spearman ρ ≈ 0.60) and **collapsed at n=50** (ρ ≈ 0.15) — different test points trigger different failure modes.

Full numbers, per-sample CSVs, and reasoning JSONLs are committed in this repo.

---

## Quick start

```bash
# 1. Set up env
cp .env.example .env
# Edit .env to add your DEEPSEEK_API_KEY (get one at https://platform.deepseek.com)

pip install -r requirements.txt

# 2. Download the CALiSol-23 dataset (we don't redistribute it; see data/README.md)
#    Place the two files at: data/calisol23.csv and data/calisolsmile.csv

# 3. Sanity-check the API connection
python tests/test_deepseek_api.py

# 4. Inspect a sample prompt (no API call)
python scripts/icl_experiment.py --dry_run

# 5. Run a small batch (≈ 30 minutes for n=20)
python scripts/icl_experiment.py \
    --n_shot 8 --n_test 20 \
    --selector similarity \
    --max_tokens 32768 \
    --output results/my_run.json

# 6. Mine the reasoning traces for patterns
python scripts/analyze_traces.py results/my_run_traces.jsonl

# 7. Fit + validate the σ-proxy
python scripts/fit_uncertainty_proxy.py results/my_run_traces.jsonl
```

Run all commands from the **repository root** (the scripts use paths
relative to it).

> **Reasoning model gotcha.** `deepseek-v4-flash` consumes 5–18 k completion tokens *per query* on hidden reasoning before emitting the final number. The original Ramos-et-al-style script uses `max_tokens=16` — that produces empty `content` and 0% parse rate on a reasoning model. Default in this repo is **32768**, which gives ≥ 99% parse on this dataset.

---

## File layout

```
ICL-Electrolyte/
├── README.md                       ← this file
├── ARTICLE.md                      ← Zhihu-style narrative writeup (Chinese)
├── RESULTS.md                      ← detailed experiment log
├── LICENSE                         ← MIT (code) + CC-BY (CALiSol-23 data)
├── requirements.txt                ← Python dependencies
├── .env.example                    ← copy to .env, fill DEEPSEEK_API_KEY
│
├── scripts/
│   ├── icl_experiment.py           ← main runner (KNN + ICL inference, trace saving)
│   ├── analyze_traces.py           ← regex-based pattern miner over reasoning_content
│   ├── fit_uncertainty_proxy.py    ← σ-proxy regression + LOO CV
│   └── bo_loop.py                  ← BO scaffolding (random / greedy-KNN / UCB-KNN strategies, ICL stub)
│
├── data/
│   ├── README.md                   ← how to download CALiSol-23 from upstream
│   ├── calisol23.csv               ← (you fetch this; not redistributed)
│   └── calisolsmile.csv            ← (you fetch this; not redistributed)
│
├── tests/
│   ├── test_deepseek_api.py        ← single-call connectivity test
│   └── test_outlier_prompt.py      ← single-point study: outlier-permission prompt fix
│
└── results/
    ├── icl_results_similarity.json         ← aggregate metrics (similarity, n=50, 32k tok)
    ├── icl_results_similarity_predictions.csv
    ├── icl_results_random.json             ← aggregate metrics (random, n=50)
    ├── icl_results_random_predictions.csv
    ├── icl_traces_similarity50_traces.jsonl   ← 50 full reasoning traces
    ├── icl_traces_similarity50_predictions.csv
    ├── icl_traces_similarity_traces.jsonl     ← 20 traces (smaller earlier batch)
    ├── outlier_prompt_test.json            ← v1 vs v2 prompt comparison on idx=9
    └── uncertainty_proxy_features.csv      ← per-sample features + LOO σ-proxy predictions
```

The `icl_results_*.json` aggregates are tiny; the `_traces.jsonl` files (≈ 1 MB at n=50) carry the full chain-of-thought per query — these are the heart of the interpretability analysis.

---

## What this repo does NOT do (yet)

- **Full BO virtual-screening protocol**. The scaffolding (pool construction, UCB acquisition, KNN baselines) is in `bo_loop.py` and runs end-to-end on the baselines, but on this dataset KNN saturates at AUDC = 1.0 because near-duplicate measurements make ICL's headroom for improvement vanish. A harder benchmark (e.g. top-quantile holdout) is needed to make the BO comparison informative.
- **Cheap σ-proxy that scales**. The trace-feature proxy works on n=20 but fails at n=50 because different test queries trigger different failure modes (outlier-induced vs extrapolation-induced). The `bo_loop.py` ICL strategy is therefore stubbed; finishing it requires either (a) richer features (neighbour-statistics in addition to trace patterns), or (b) the BO-ICL paper's expensive sample-10 method.

The Open TODOs section in `RESULTS.md` carries the full follow-up list.

---

## Reproducibility

All experiments use `seed=42` for the train/test split and the stratified holdout. Generation is deterministic (`temperature=0`), so per-sample predictions are exactly reproducible given the same prompt and model snapshot. The `results/icl_traces_*_traces.jsonl` files include the prompts, the predictions, and the reasoning traces — enough to re-derive every number in `RESULTS.md` without making any new API call.

---

## Acknowledgements & citation

- **Dataset**: Bjørnar Larsen, Anne Ladegaard Skov, et al. *CALiSol-23: Experimental electrolyte conductivity data for various Li-salts and solvent combinations*. Sci. Data 11, 558 (2024). DOI: [10.1038/s41597-024-03575-8](https://doi.org/10.1038/s41597-024-03575-8). CC BY 4.0.
- **Method inspiration**: Ramos M.C., Michtavy S.S., White A.D., Porosoff M.D. *Bayesian Optimization of Catalysis with In-Context Learning*. ACS Cent. Sci. (2026). DOI: [10.1021/acscentsci.5c02418](https://doi.org/10.1021/acscentsci.5c02418).
- **Model**: DeepSeek-V4-Flash, served via the [DeepSeek API](https://platform.deepseek.com).
