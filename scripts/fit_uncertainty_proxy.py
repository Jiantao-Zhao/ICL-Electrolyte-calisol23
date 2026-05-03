"""Fit a cheap σ-proxy from a single ICL call's trace features.

Target: |true_k − pred_k|, the per-sample regression error we'd want a UCB-style
acquisition function to anticipate.

Features must be computable from one deterministic call (no extra LLM samples,
no truth-leakage):
  - reasoning_chars                 (length is a struggle proxy)
  - completion_tokens               (same, in tokenizer-aware units)
  - has_<pattern>                   (binary indicators for the 16 regex patterns)
  - count_<pattern>                 (mention counts, log1p-scaled)

Why rank correlation, not R²: under UCB acquisition the σ proxy is used to
*rank* candidates, not to predict error magnitude exactly. Spearman ρ is the
metric that matters for downstream BO performance.

n=20 is small — LOO cross-validation, with caveats reported.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import LeaveOneOut

sys.path.insert(0, str(Path(__file__).parent))
from analyze_traces import FUNCTIONAL_FORMS, PHYSICAL_CONCEPTS, REASONING_STYLE, count_pattern


# Newly added "data suspicion" patterns — captures the failure mode where the
# model recognises an in-context outlier but isn't sure what to do.
DATA_SUSPICION = {
    "outlier_word":       r"\boutlier|anomal|inconsisten|suspicious|suspect",
    "experimental_error": r"experimental error|measurement error|data (entry )?error|typo|wrong (data|measurement)",
    "exclude_data":       r"\bexclude\b|\bdrop\b|\bignore\b|\bdiscard",
    "doubt_data":         r"maybe (the )?(0|1|2|3)\.\d|might be (a )?(error|outlier|typo)",
}

PATTERNS = {**FUNCTIONAL_FORMS, **PHYSICAL_CONCEPTS, **REASONING_STYLE, **DATA_SUSPICION}


def featurize(trace: dict) -> dict:
    text = trace.get("reasoning_content", "") or ""
    feats = {
        "reasoning_chars": len(text),
        "log_reasoning_chars": np.log1p(len(text)),
        "completion_tokens": trace.get("completion_tokens") or 0,
    }
    for label, pat in PATTERNS.items():
        c = count_pattern(text, pat)
        feats[f"has_{label}"] = int(c > 0)
        feats[f"count_{label}"] = c
        feats[f"log_count_{label}"] = np.log1p(c)
    return feats


def loo_evaluate(model_factory, X: np.ndarray, y: np.ndarray, name: str):
    """Leave-one-out CV. Reports Spearman ρ on held-out predictions."""
    preds = np.zeros_like(y, dtype=float)
    for tr, te in LeaveOneOut().split(X):
        m = model_factory()
        m.fit(X[tr], y[tr])
        preds[te] = m.predict(X[te])
    rho, p = spearmanr(preds, y)
    r2 = r2_score(y, preds)
    mae = mean_absolute_error(y, preds)
    print(f"  {name:25s}  Spearman ρ = {rho:+.3f} (p={p:.3f})   "
          f"LOO R² = {r2:+.3f}   MAE = {mae:.3f}")
    return preds


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else "results/icl_traces_similarity50_traces.jsonl"
    with open(path) as f:
        traces = [json.loads(line) for line in f if line.strip()]

    rows = []
    for tr in traces:
        if tr.get("pred_k") is None:
            continue
        feats = featurize(tr)
        feats["true_k"] = tr["true_k"]
        feats["pred_k"] = tr["pred_k"]
        feats["abs_err"] = abs(tr["true_k"] - tr["pred_k"])
        feats["log_abs_err"] = np.log10(max(feats["abs_err"], 1e-4))
        rows.append(feats)

    df = pd.DataFrame(rows)
    print(f"Loaded {len(df)} parsable traces from {path}")
    print(f"abs_err range: [{df.abs_err.min():.4f}, {df.abs_err.max():.4f}]   "
          f"median = {df.abs_err.median():.4f}")
    print()

    # ── 1. Per-feature univariate correlation with abs_err
    feat_cols = [c for c in df.columns
                 if c not in ("true_k", "pred_k", "abs_err", "log_abs_err")]
    rows_corr = []
    for c in feat_cols:
        if df[c].nunique() < 2:
            continue
        rho_s, p_s = spearmanr(df[c], df["abs_err"])
        rho_p, _   = pearsonr(df[c], df["abs_err"])
        rows_corr.append({
            "feature": c, "spearman_rho": rho_s, "pearson_r": rho_p,
            "p_value": p_s,
            "abs_rho": abs(rho_s),
        })
    corr_df = pd.DataFrame(rows_corr).sort_values("abs_rho", ascending=False)
    print("=== Univariate feature → abs_err correlation (top 15 by |Spearman ρ|) ===")
    print(corr_df.head(15)[["feature", "spearman_rho", "pearson_r", "p_value"]]
          .to_string(index=False))
    print()

    # ── 2. Multivariate models (LOO CV)
    # Use a curated, moderate-size feature set to avoid overfitting at n=20.
    curated = [
        "log_reasoning_chars",
        "log_count_vtf",
        "log_count_ion_pairing",
        "log_count_uncertainty",
        "log_count_temperature_window",
        "log_count_viscosity",
        "log_count_self_correction",
        "log_count_monotone_check",
        "log_count_arrhenius",
        "log_count_outlier_word",
        "log_count_experimental_error",
        "log_count_exclude_data",
        "log_count_doubt_data",
    ]
    curated = [c for c in curated if c in df.columns]
    X = df[curated].values
    y = df["abs_err"].values
    print(f"=== LOO CV with curated features ({len(curated)}) ===")
    print(f"  features: {curated}")
    loo_evaluate(LinearRegression, X, y, "LinearRegression")
    loo_evaluate(lambda: Ridge(alpha=1.0), X, y, "Ridge(α=1.0)")
    loo_evaluate(lambda: Ridge(alpha=0.1), X, y, "Ridge(α=0.1)")
    loo_evaluate(lambda: RandomForestRegressor(n_estimators=200, max_depth=3,
                                               random_state=42),
                 X, y, "RandomForest(d=3)")
    print()

    # ── 3. Single best feature as poor man's σ
    best_single = corr_df.iloc[0]
    print(f"=== Best single feature: {best_single.feature} ===")
    print(f"  Spearman ρ = {best_single.spearman_rho:+.3f}")
    print(f"  → Using this column directly as σ_proxy ranks abs_err with ρ = "
          f"{best_single.spearman_rho:+.3f}")
    print()

    # ── 3b. Rank-ensemble σ-proxy (robust at small n; beats LOO regression)
    ENSEMBLE_FEATURES = [
        "count_doubt_data",
        "count_monotone_check",
        "count_arrhenius",
        "count_outlier_word",
        "has_uncertainty",
        "count_exclude_data",
    ]
    avail = [c for c in ENSEMBLE_FEATURES if c in df.columns]
    if avail:
        # Lower rank-sum = "more top-ranked across features" = higher uncertainty
        rank_sum = pd.concat([df[c].rank(ascending=False, method="min")
                              for c in avail], axis=1).sum(axis=1)
        sigma_ens = -rank_sum
        rho, p = spearmanr(sigma_ens, df["abs_err"])
        print(f"=== Rank-ensemble σ-proxy (features: {avail}) ===")
        print(f"  Spearman ρ vs abs_err: {rho:+.3f} (p={p:.3f})")
        df["sigma_ensemble"] = sigma_ens

        # How well does it surface the worst sample?
        worst_idx = df["abs_err"].idxmax()
        worst_rank_by_proxy = (df["sigma_ensemble"] >= df.loc[worst_idx, "sigma_ensemble"]).sum()
        print(f"  Worst sample (true_k={df.loc[worst_idx,'true_k']:.3f}, "
              f"abs_err={df.loc[worst_idx,'abs_err']:.3f}) ranked "
              f"{int(worst_rank_by_proxy)}/{len(df)} by ensemble proxy")
        # Top-5% precision: of the top-N by ensemble, how many are truly in top-5%?
        for k in (5, 10):
            top_proxy = set(df.nlargest(k, "sigma_ensemble").index)
            top_true  = set(df.nlargest(k, "abs_err").index)
            print(f"  Precision@{k}: {len(top_proxy & top_true)}/{k}")
    print()

    # ── 4. Save predictions for inspection
    Xc = df[curated].values
    rf = RandomForestRegressor(n_estimators=200, max_depth=3, random_state=42)
    preds = np.zeros(len(df))
    for tr, te in LeaveOneOut().split(Xc):
        rf.fit(Xc[tr], y[tr])
        preds[te] = rf.predict(Xc[te])
    df["sigma_proxy_rf"] = preds
    df["rank_pred"] = pd.Series(preds).rank(ascending=False).astype(int)
    df["rank_true"] = df["abs_err"].rank(ascending=False).astype(int)
    out = df[["true_k", "pred_k", "abs_err", "sigma_proxy_rf",
              "rank_pred", "rank_true"]].sort_values("abs_err", ascending=False)
    print("=== LOO predictions sorted by true abs_err (descending) ===")
    print(out.round(3).to_string())
    print()

    out_path = "results/uncertainty_proxy_features.csv"
    df.to_csv(out_path, index=False)
    print(f"Per-sample features + LOO predictions saved to {out_path}")


if __name__ == "__main__":
    main()
