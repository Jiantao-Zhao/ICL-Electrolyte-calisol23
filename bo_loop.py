"""BO virtual screening on CALiSol-23 with pluggable surrogates.

Implements the protocol described in CLAUDE.md §"BO Optimization Benchmark":
    1. Stratified holdout construction (k-quantile bins)
    2. Seed init (n random reveals)
    3. AskTell loop:
        - Ask: score remaining candidates (μ, σ) via plug-in strategy
        - Acquire: UCB = μ + β·σ; pick top-b
        - Tell: reveal true k; append to surrogate context
    4. Metrics: hit-rate@round, best-so-far, AUDC, rounds-to-90% of holdout max

Strategies (pluggable):
    - RandomStrategy           — random selection (lower bound)
    - GreedyKNNStrategy        — KNN regression, no σ (pure exploit)
    - UCBKNNStrategy           — KNN mean + bootstrap KNN std, UCB acquisition
    - ICLStrategy   (stub)     — LLM ICL with σ-proxy from reasoning trace features

Usage:
    python bo_loop.py --strategy random --holdout 50 --batch 5 --rounds 4 \
                      --seed 0 --output bo_random_seed0.json
"""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import pandas as pd
from sklearn.neighbors import KNeighborsRegressor, NearestNeighbors
from sklearn.preprocessing import StandardScaler

from icl_experiment import SOLVENT_COLS, load_data


# ─── Pool construction ────────────────────────────────────────────────────────

def make_pools(df: pd.DataFrame, holdout_size: int = 200, n_bins: int = 5,
               pool_seed: int = 42) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Stratified holdout sampling by k-quantile bins.

    Per CLAUDE.md: 'Divide the k distribution into quantile-based bins and
    sample ~holdout_size/n_bins per bin so the holdout contains a balanced
    mix of low-, mid-, and high-conductivity formulations.'

    Returns (context_df, holdout_df).  context_df = remaining rows.
    """
    df = df.copy()
    df["__k_bin"] = pd.qcut(df["k"], q=n_bins, labels=False, duplicates="drop")
    rng = np.random.default_rng(pool_seed)
    per_bin = holdout_size // n_bins
    holdout_global_idx: list[int] = []
    for b in sorted(df["__k_bin"].dropna().unique()):
        bin_idx = df.index[df["__k_bin"] == b].to_numpy()
        take = min(per_bin, len(bin_idx))
        chosen = rng.choice(bin_idx, size=take, replace=False)
        holdout_global_idx.extend(chosen.tolist())
    holdout = df.loc[holdout_global_idx].drop(columns="__k_bin").reset_index(drop=True)
    context = df.drop(index=holdout_global_idx).drop(columns="__k_bin").reset_index(drop=True)
    return context, holdout


# ─── Feature encoding (shared across strategies) ──────────────────────────────

def _encode_design_matrix(df: pd.DataFrame, salt_categories: list[str] | None = None
                          ) -> tuple[np.ndarray, list[str]]:
    """Solvent fractions + one-hot salt + c + T → numeric matrix."""
    salt_dummies = pd.get_dummies(df["salt"].str.strip(), prefix="salt")
    if salt_categories is None:
        salt_categories = list(salt_dummies.columns)
    else:
        salt_dummies = salt_dummies.reindex(columns=salt_categories, fill_value=0)
    num_feats = df[SOLVENT_COLS + ["c", "T"]].fillna(0)
    X = pd.concat([num_feats, salt_dummies], axis=1).values.astype(float)
    return X, salt_categories


# ─── Strategies ───────────────────────────────────────────────────────────────

class Strategy:
    """A surrogate that scores candidate rows.  Override `fit` and `score`."""

    name: str = "base"

    def fit(self, context_df: pd.DataFrame) -> None:
        self.context_df = context_df.reset_index(drop=True)

    def score(self, candidates_df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """Return (μ, σ) per candidate row."""
        raise NotImplementedError


class RandomStrategy(Strategy):
    name = "random"

    def __init__(self, rng_seed: int = 0):
        self.rng = np.random.default_rng(rng_seed)

    def score(self, candidates_df):
        n = len(candidates_df)
        # μ = 0 (no prediction); σ = random noise → UCB acquires uniformly at random
        return np.zeros(n), self.rng.random(n)


class GreedyKNNStrategy(Strategy):
    """KNN regression in standardised feature space.  σ ≡ 0 → pure exploit."""

    name = "greedy_knn"

    def __init__(self, k: int = 5):
        self.k = k

    def fit(self, context_df):
        super().fit(context_df)
        X, self.salt_cats = _encode_design_matrix(context_df)
        self.scaler = StandardScaler().fit(X)
        Xs = self.scaler.transform(X)
        self.knn = KNeighborsRegressor(n_neighbors=self.k, weights="distance")
        # Predict on log10(k) for fairer extrapolation across magnitudes
        y = np.log10(np.clip(context_df["k"].values, 1e-6, None))
        self.knn.fit(Xs, y)

    def score(self, candidates_df):
        Xc, _ = _encode_design_matrix(candidates_df, self.salt_cats)
        Xc = self.scaler.transform(Xc)
        log_mu = self.knn.predict(Xc)
        return 10 ** log_mu, np.zeros_like(log_mu)


class UCBKNNStrategy(Strategy):
    """KNN mean + bootstrap-KNN standard deviation."""

    name = "ucb_knn"

    def __init__(self, k: int = 5, n_bootstrap: int = 20, bootstrap_seed: int = 0):
        self.k = k
        self.n_bootstrap = n_bootstrap
        self.bootstrap_seed = bootstrap_seed

    def fit(self, context_df):
        super().fit(context_df)
        X, self.salt_cats = _encode_design_matrix(context_df)
        self.scaler = StandardScaler().fit(X)
        self.X = self.scaler.transform(X)
        self.y = np.log10(np.clip(context_df["k"].values, 1e-6, None))
        # Pre-fit bootstrap regressors; sample with replacement
        rng = np.random.default_rng(self.bootstrap_seed)
        self.boots: list[KNeighborsRegressor] = []
        n = len(self.X)
        for _ in range(self.n_bootstrap):
            idx = rng.integers(0, n, size=n)
            m = KNeighborsRegressor(n_neighbors=self.k, weights="distance")
            m.fit(self.X[idx], self.y[idx])
            self.boots.append(m)

    def score(self, candidates_df):
        Xc, _ = _encode_design_matrix(candidates_df, self.salt_cats)
        Xc = self.scaler.transform(Xc)
        preds = np.stack([m.predict(Xc) for m in self.boots], axis=0)  # (B, n)
        log_mu = preds.mean(axis=0)
        log_sigma = preds.std(axis=0, ddof=1)
        # σ in original units via delta method approximation: σ ≈ μ · ln(10) · σ_log
        mu = 10 ** log_mu
        sigma = mu * np.log(10) * log_sigma
        return mu, sigma


class ICLStubStrategy(Strategy):
    """Placeholder for the LLM-backed ICL strategy.  Wired up after σ-proxy
    is validated on the n=50 trace dataset (see fit_uncertainty_proxy.py)."""

    name = "icl_stub"

    def fit(self, context_df):
        super().fit(context_df)

    def score(self, candidates_df):
        n = len(candidates_df)
        return np.full(n, np.nan), np.full(n, np.nan)


STRATEGIES: dict[str, Callable[..., Strategy]] = {
    "random": RandomStrategy,
    "greedy_knn": GreedyKNNStrategy,
    "ucb_knn": UCBKNNStrategy,
    "icl_stub": ICLStubStrategy,
}


# ─── BO loop ──────────────────────────────────────────────────────────────────

@dataclass
class BORound:
    round: int
    n_revealed: int
    selected_idx: list[int]
    best_so_far: float
    cumulative_top5pct_hit: float
    fraction_top10pct_found: float


def hit_rate_top_pct(holdout_df: pd.DataFrame, revealed_idx: set, pct: float) -> float:
    """Fraction of true top-pct candidates already revealed."""
    n_top = max(1, int(np.ceil(pct * len(holdout_df))))
    top_global = set(np.argsort(-holdout_df["k"].values)[:n_top])
    return len(top_global & revealed_idx) / n_top


def audc(history: list[BORound], holdout_max: float) -> float:
    """Area under the best-so-far curve, normalised to [0, 1] by the trapezoid rule."""
    if not history:
        return 0.0
    xs = [0.0] + [h.n_revealed for h in history]
    ys = [history[0].best_so_far] + [h.best_so_far for h in history]
    norm_ys = [y / holdout_max for y in ys]
    # Trapezoid integral over revealed counts, normalised by the total "experiment span"
    area = np.trapz(norm_ys, xs)
    span = xs[-1] - xs[0] if xs[-1] > xs[0] else 1.0
    return area / span


def run_bo(strategy: Strategy, context_df: pd.DataFrame, holdout_df: pd.DataFrame,
           seed_n: int, batch: int, rounds: int, beta: float, run_seed: int,
           verbose: bool = True) -> dict:
    rng = np.random.default_rng(run_seed)

    # Seed reveal: random points across the whole holdout
    seed_idx = rng.choice(len(holdout_df), size=seed_n, replace=False).tolist()
    revealed: set[int] = set(seed_idx)

    # Effective context: pool ∪ revealed seed
    eff_context = pd.concat([context_df, holdout_df.iloc[seed_idx]],
                            ignore_index=True)

    history: list[BORound] = []
    for r in range(1, rounds + 1):
        candidate_idx = [i for i in range(len(holdout_df)) if i not in revealed]
        if not candidate_idx:
            break
        candidates = holdout_df.iloc[candidate_idx].reset_index(drop=True)

        strategy.fit(eff_context)
        mu, sigma = strategy.score(candidates)
        # Replace NaN sigma with 0 (e.g. for stubbed ICL)
        sigma = np.where(np.isfinite(sigma), sigma, 0.0)
        mu = np.where(np.isfinite(mu), mu, 0.0)
        ucb = mu + beta * sigma

        order = np.argsort(-ucb)[:batch]
        selected_local = [candidate_idx[i] for i in order]

        # Tell
        revealed.update(selected_local)
        eff_context = pd.concat([eff_context, holdout_df.iloc[selected_local]],
                                ignore_index=True)

        revealed_k = holdout_df.iloc[list(revealed)]["k"].values
        history.append(BORound(
            round=r,
            n_revealed=len(revealed),
            selected_idx=selected_local,
            best_so_far=float(revealed_k.max()),
            cumulative_top5pct_hit=hit_rate_top_pct(holdout_df, revealed, 0.05),
            fraction_top10pct_found=hit_rate_top_pct(holdout_df, revealed, 0.10),
        ))
        if verbose:
            h = history[-1]
            print(f"  R{r:>2d}  revealed={h.n_revealed:>3d}/{len(holdout_df)}  "
                  f"best={h.best_so_far:.3f}  "
                  f"top5%hit={h.cumulative_top5pct_hit:.2f}  "
                  f"top10%hit={h.fraction_top10pct_found:.2f}")

    holdout_max = float(holdout_df["k"].max())
    return {
        "strategy": strategy.name,
        "run_seed": run_seed,
        "beta": beta,
        "seed_n": seed_n,
        "batch": batch,
        "rounds": rounds,
        "holdout_size": len(holdout_df),
        "holdout_max": holdout_max,
        "audc": audc(history, holdout_max),
        "history": [vars(h) for h in history],
    }


# ─── CLI ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv",        default="data/calisol23.csv")
    parser.add_argument("--strategy",   choices=list(STRATEGIES.keys()), required=True)
    parser.add_argument("--holdout",    type=int, default=50)
    parser.add_argument("--seed_n",     type=int, default=10,
                        help="Number of randomly revealed seed points")
    parser.add_argument("--batch",      type=int, default=5)
    parser.add_argument("--rounds",     type=int, default=4)
    parser.add_argument("--beta",       type=float, default=1.0)
    parser.add_argument("--run_seed",   type=int, default=0)
    parser.add_argument("--pool_seed",  type=int, default=42,
                        help="Seed for stratified holdout — keep fixed across runs!")
    parser.add_argument("--output",     default=None)
    args = parser.parse_args()

    print(f"Loading {args.csv} ...")
    df = load_data(args.csv)
    context_df, holdout_df = make_pools(df, holdout_size=args.holdout,
                                        pool_seed=args.pool_seed)
    print(f"  context pool: {len(context_df)}   holdout: {len(holdout_df)}")
    print(f"  holdout k stats: min={holdout_df['k'].min():.3f} "
          f"median={holdout_df['k'].median():.3f} "
          f"max={holdout_df['k'].max():.3f}")

    # Build strategy
    if args.strategy == "random":
        strat = RandomStrategy(rng_seed=args.run_seed)
    elif args.strategy == "greedy_knn":
        strat = GreedyKNNStrategy(k=5)
    elif args.strategy == "ucb_knn":
        strat = UCBKNNStrategy(k=5, n_bootstrap=20, bootstrap_seed=args.run_seed)
    elif args.strategy == "icl_stub":
        strat = ICLStubStrategy()
    else:
        raise ValueError(args.strategy)

    print(f"\nRunning BO  strategy={args.strategy}  β={args.beta}  "
          f"seed={args.run_seed}  batch={args.batch}  rounds={args.rounds}")
    print(f"  seed reveal: {args.seed_n} points")
    out = run_bo(strat, context_df, holdout_df,
                 seed_n=args.seed_n, batch=args.batch, rounds=args.rounds,
                 beta=args.beta, run_seed=args.run_seed)

    print(f"\nholdout max k    : {out['holdout_max']:.3f}")
    print(f"final best-so-far: {out['history'][-1]['best_so_far']:.3f}")
    print(f"AUDC (norm)      : {out['audc']:.3f}")
    print(f"top-5%  hit rate : {out['history'][-1]['cumulative_top5pct_hit']:.2f}")
    print(f"top-10% hit rate : {out['history'][-1]['fraction_top10pct_found']:.2f}")

    if args.output is None:
        args.output = f"bo_{args.strategy}_seed{args.run_seed}.json"
    with open(args.output, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved to {args.output}")


if __name__ == "__main__":
    main()
