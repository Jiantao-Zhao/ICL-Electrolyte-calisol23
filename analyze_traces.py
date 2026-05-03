"""Mine reasoning traces from icl_experiment runs.

For each trace, extract structured features:
- Functional forms invoked (Arrhenius, VTF, polynomial, linear, weighted average)
- Physical concepts cited (viscosity, dielectric constant, ion pairing, ...)
- Reasoning style markers (self-correction, cross-checking, hedging)
- Compute summary stats and per-pattern error stratification.

Usage:
    python analyze_traces.py icl_results_similarity_traces.jsonl
"""

import json
import re
import sys
from collections import Counter, defaultdict

import numpy as np
import pandas as pd


# ─── Pattern definitions ──────────────────────────────────────────────────────

# Each pattern: regex (case-insensitive) + short label
FUNCTIONAL_FORMS = {
    "arrhenius":  r"\barrhenius\b|\bea\b|activation energy|exp\(-?ea/|log.{0,3}(sigma|σ).{0,5}vs.{0,5}1/t",
    "vtf":        r"\bvtf\b|vogel.{0,5}tammann|vogel.{0,5}fulcher",
    "polynomial": r"\bpolynomial\b|quadratic.{0,5}fit|parabola|parabolic",
    "linear_interp": r"\blinear (interp|fit)|interpolat.{0,5}linear|simple average",
    "weighted_avg":  r"weighted (mean|average)|inverse[- ]distance",
    "monotone_check": r"increase.{0,5}with.{0,5}temperature|decrease.{0,5}with",
}

PHYSICAL_CONCEPTS = {
    "viscosity":          r"\bviscosity\b|\bviscous\b",
    "dielectric":         r"dielectric|permittivity|\bε\b",
    "ion_pairing":        r"ion[- ]pair|ion[- ]association|free ions?",
    "dissociation":       r"dissociat",
    "solvation":          r"solvation|coordination|solvate",
    "carbonate_chem":     r"carbonate.{0,10}(group|family)|cyclic.{0,5}carbonate|linear.{0,5}carbonate",
    "temperature_window": r"low[- ]temperature|high[- ]temperature|sub-?ambient",
    "salt_specific":      r"lipf6|libob|libf4|liasf6|litfsi",
    "max_conductivity":   r"maximum conductivity|peak.{0,5}conductivity|optimal (concentration|c)",
}

REASONING_STYLE = {
    "self_correction": r"\bwait\b|\bactually\b|let me re.?(check|consider|do|compute)|on second thought|hmm,? (let|so|wait)",
    "cross_check":     r"cross[- ]check|sanity[- ]check|verify|let's check|consistent with",
    "hedging":         r"approximately|roughly|around|maybe|might be|could be|estimate",
    "uncertainty":     r"uncertain|not sure|hard to (say|tell)|difficult to",
    "explicit_eqn":    r"=.{0,30}\d+\.\d+|10\^|exp\(",
}


def count_pattern(text: str, pattern: str) -> int:
    return len(re.findall(pattern, text, flags=re.IGNORECASE))


def featurize(trace: dict) -> dict:
    text = trace.get("reasoning_content", "") or ""
    feats = {}
    for cat, patterns in [
        ("form", FUNCTIONAL_FORMS),
        ("phys", PHYSICAL_CONCEPTS),
        ("style", REASONING_STYLE),
    ]:
        for label, pat in patterns.items():
            feats[f"{cat}__{label}"] = count_pattern(text, pat)
    feats["reasoning_chars"] = len(text)
    feats["reasoning_words"] = len(text.split())
    return feats


def main(path: str) -> None:
    with open(path) as f:
        traces = [json.loads(line) for line in f if line.strip()]

    if not traces:
        print(f"No traces in {path}")
        return

    rows = []
    for tr in traces:
        feats = featurize(tr)
        feats["idx"] = tr["idx"]
        feats["true_k"] = tr["true_k"]
        feats["pred_k"] = tr["pred_k"]
        feats["abs_err"] = (
            abs(tr["true_k"] - tr["pred_k"]) if tr["pred_k"] is not None else float("nan")
        )
        feats["completion_tokens"] = tr["completion_tokens"]
        feats["selector"] = tr.get("selector", "?")
        rows.append(feats)

    df = pd.DataFrame(rows)
    print(f"Loaded {len(df)} traces from {path}")
    print(f"Selector: {df['selector'].iloc[0] if len(df) else '?'}")
    print()

    # ── Pattern presence/frequency
    pattern_cols = [c for c in df.columns if c.startswith(("form__", "phys__", "style__"))]
    summary = []
    for col in pattern_cols:
        any_use = (df[col] > 0).sum()
        mean_count = df[col].mean()
        if any_use == 0:
            continue
        summary.append({
            "pattern": col,
            "n_traces_with": int(any_use),
            "frac_traces": any_use / len(df),
            "mean_mentions": round(mean_count, 2),
        })
    summary_df = pd.DataFrame(summary).sort_values("n_traces_with", ascending=False)
    print("=== Pattern frequency across traces ===")
    print(summary_df.to_string(index=False))
    print()

    # ── Error stratification: for each pattern, mean abs_err when used vs not
    print("=== Mean abs error: pattern used vs not ===")
    err_summary = []
    for col in pattern_cols:
        used = df[col] > 0
        if used.sum() == 0 or (~used).sum() == 0:
            continue
        err_used = df.loc[used, "abs_err"].mean()
        err_unused = df.loc[~used, "abs_err"].mean()
        err_summary.append({
            "pattern": col,
            "n_used": int(used.sum()),
            "err_when_used": round(err_used, 3),
            "err_when_unused": round(err_unused, 3),
            "delta": round(err_used - err_unused, 3),
        })
    err_df = pd.DataFrame(err_summary).sort_values("delta")
    print(err_df.to_string(index=False))
    print()

    # ── Reasoning length vs error
    print("=== Reasoning length deciles vs error ===")
    df["len_decile"] = pd.qcut(df["reasoning_chars"], q=min(5, len(df)), duplicates="drop")
    print(df.groupby("len_decile", observed=True).agg(
        n=("abs_err", "count"),
        mean_err=("abs_err", "mean"),
        mean_chars=("reasoning_chars", "mean"),
    ).round(3).to_string())


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "results/icl_traces_similarity50_traces.jsonl")
