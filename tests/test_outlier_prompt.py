"""Single-point experiment: does explicit outlier-rejection permission help?

Reproduces test_df idx=9 (the worst-error case from icl_traces_similarity_traces.jsonl):
LiBF4 in PC(70%)/DEC(30%), 0.76 mol/kg, 282.9 K, true σ = 2.4143 mS/cm.

The 8 in-context neighbors include two anomalous points (σ=0.37 at 0.77 mol/kg,
σ=0.64 at 0.76 mol/kg, 292.6 K) inconsistent with the surrounding cluster (~2.4).
The baseline run (header v1) predicted 0.595 — model identified the outliers but
used them anyway via proximity-weighted interpolation.

This script tests the same query with header v2 that explicitly grants
permission to drop inconsistent data points.
"""

import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
from icl_experiment import (
    DEEPSEEK_BASE_URL,
    SimilaritySelector,
    build_prompt,
    call_deepseek,
    load_data,
)
from openai import OpenAI
from sklearn.model_selection import train_test_split


HEADER_V2 = (
    "You are a materials scientist specialising in lithium battery electrolytes. "
    "Below are experimental ionic conductivity measurements. "
    "Each entry describes an electrolyte formulation followed by its measured ionic conductivity.\n\n"
    "Some measurements may be experimental outliers inconsistent with the surrounding "
    "cluster of values. If you identify such an outlier, you may exclude it from your "
    "interpolation and base your prediction on the consistent points.\n\n"
    "Predict the ionic conductivity (in mS/cm) for the final entry. "
    "Reply with ONLY a single number (no units, no explanation).\n\n"
    "---\n"
)


def build_prompt_v2(examples, query):
    from icl_experiment import row_to_text
    shots = "\n\n".join(row_to_text(ex, include_target=True) for ex in examples)
    query_text = row_to_text(query, include_target=False)
    return HEADER_V2 + shots + "\n\n" + query_text


def main():
    df = load_data("data/calisol23.csv")
    train_df, test_df = train_test_split(df, test_size=0.1, random_state=42)
    train_df, test_df = train_df.reset_index(drop=True), test_df.reset_index(drop=True)
    test_df = test_df.sample(n=50, random_state=42).reset_index(drop=True)

    selector = SimilaritySelector(train_df)
    query = test_df.iloc[9]
    examples = selector.select(query, 8)

    print(f"=== Query (idx=9) ===")
    print(f"  salt: {query['salt']}")
    print(f"  c   : {query['c']:.2f} {query['c units']}")
    print(f"  T   : {query['T']:.1f} K")
    print(f"  TRUE k: {query['k']:.4f} mS/cm")
    print()
    print(f"=== Baseline (from prior run) ===")
    print(f"  Header v1 pred: 0.595 mS/cm   (abs_err = 1.819)")
    print()

    client = OpenAI(api_key=os.environ["DEEPSEEK_API_KEY"], base_url=DEEPSEEK_BASE_URL)
    model = os.environ["DEEPSEEK_MODEL"]

    # Header v2: outlier-permission added
    prompt_v2 = build_prompt_v2(examples, query)
    print(f"=== Calling header v2 (outlier-permission added) ===")
    print(f"  prompt length: {len(prompt_v2)} chars")
    t0 = time.time()
    pred, meta = call_deepseek(client, prompt_v2, model=model, max_tokens=32768,
                               return_meta=True)
    elapsed = time.time() - t0

    print(f"  elapsed       : {elapsed:.1f} s")
    print(f"  finish_reason : {meta['finish_reason']}")
    print(f"  prompt_tokens : {meta['prompt_tokens']}")
    print(f"  completion_tok: {meta['completion_tokens']}")
    print(f"  reasoning_chars: {len(meta['reasoning_content'])}")
    print(f"  PRED          : {pred} mS/cm")
    abs_err = abs(query["k"] - pred) if pred is not None else None
    print(f"  abs_err       : {abs_err:.4f} mS/cm" if abs_err else "  abs_err: n/a")

    # Save full trace
    out = {
        "query_idx": 9,
        "true_k": float(query["k"]),
        "pred_v1": 0.595,
        "abs_err_v1": 1.819,
        "pred_v2": float(pred) if pred is not None else None,
        "abs_err_v2": float(abs_err) if abs_err is not None else None,
        "elapsed_s": elapsed,
        "meta_v2": meta,
        "prompt_v2": prompt_v2,
    }
    out_path = "results/outlier_prompt_test.json"
    with open(out_path, "w") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(f"\nFull trace saved to {out_path}")


if __name__ == "__main__":
    main()
