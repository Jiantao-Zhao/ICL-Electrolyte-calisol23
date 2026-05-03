"""
ICL Experiment for CALiSol-23: Ionic Conductivity Prediction
=============================================================
Uses DeepSeek (via OpenAI-compatible API) for in-context learning.
Compares against a simple baseline (nearest-neighbor mean) and optionally
against bamboo-mixer predictions.

Usage:
    pip install openai pandas numpy scikit-learn tqdm

    python icl_experiment.py \
        --api_key YOUR_DEEPSEEK_KEY \
        --n_shot 8 \
        --n_test 100 \
        --selector random
"""

import argparse
import json
import math
import os
import random
import re
import time


def _load_dotenv(path: str = ".env") -> None:
    if not os.path.exists(path):
        return
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, value = line.partition("=")
            os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


_load_dotenv(os.path.join(os.path.dirname(__file__), "..", ".env"))

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors

try:
    from openai import OpenAI
    OPENAI_AVAILABLE = True
except ImportError:
    OPENAI_AVAILABLE = False
    print("[warn] openai package not found. Run: pip install openai")

try:
    from tqdm import tqdm
    TQDM_AVAILABLE = True
except ImportError:
    TQDM_AVAILABLE = False

# ─── Constants ────────────────────────────────────────────────────────────────

DEEPSEEK_BASE_URL = "https://api.deepseek.com"
DEFAULT_MODEL     = os.getenv("DEEPSEEK_MODEL", "deepseek-chat")
# Reasoning models (e.g. deepseek-v4-flash) consume tokens on hidden reasoning
# before emitting the final answer; the budget below must cover both.
DEFAULT_MAX_TOKENS = 16384

SOLVENT_COLS = [
    "EC", "PC", "DMC", "EMC", "DEC", "DME", "DMSO", "AN", "MOEMC",
    "TFP", "EA", "MA", "FEC", "DOL", "2-MeTHF", "DMM", "Freon 11",
    "Methylene chloride", "THF", "Toluene", "Sulfolane", "2-Glyme",
    "3-Glyme", "4-Glyme", "3-Me-2-Oxazolidinone", "3-MeSulfolane",
    "Ethyldiglyme", "DMF", "Ethylbenzene", "Ethylmonoglyme", "Benzene",
    "g-Butyrolactone", "Cumene", "Propylsulfone", "Pseudocumeme", "TEOS",
    "m-Xylene", "o-Xylene",
]

# ─── Data Loading ──────────────────────────────────────────────────────────────

def load_data(csv_path: str) -> pd.DataFrame:
    """Load and clean CALiSol-23 dataset."""
    df = pd.read_csv(csv_path)
    df = df.dropna(subset=["k"])
    df = df[df["k"] > 0].copy()
    # Normalise the salt column (strip leading/trailing spaces)
    df["salt"] = df["salt"].str.strip()
    # Keep only rows with at least one solvent
    df["n_solvents"] = (df[SOLVENT_COLS] > 0).sum(axis=1)
    df = df[df["n_solvents"] >= 1].copy()
    df["log_k"] = np.log10(df["k"])
    return df.reset_index(drop=True)


# ─── Prompt Construction ───────────────────────────────────────────────────────

def row_to_text(row: pd.Series, include_target: bool = True) -> str:
    """
    Convert one data row to a human-readable description.

    Example output:
        Electrolyte: LiPF6 in EC (33 wt%) / DEC (67 wt%), 1.0 mol/kg, 298.1 K
        Ionic conductivity: 6.82 mS/cm
    """
    # Solvents
    active = [(col, row[col]) for col in SOLVENT_COLS if row[col] > 0]
    ratio_type = str(row.get("solvent ratio type", "w")).strip()
    unit_label = {"w": "wt%", "v": "vol%", "mol": "mol%"}.get(ratio_type, "fraction")

    solvent_str = " / ".join(
        f"{name} ({val*100:.0f} {unit_label})" for name, val in active
    )
    salt      = str(row["salt"]).strip()
    c         = row["c"]
    c_unit    = str(row.get("c units", "mol/kg")).strip()
    T         = row["T"]

    line1 = f"Electrolyte: {salt} in {solvent_str}, {c:.2f} {c_unit}, {T:.1f} K"

    if include_target:
        k = row["k"]
        return f"{line1}\nIonic conductivity: {k:.4f} mS/cm"
    else:
        return f"{line1}\nIonic conductivity: ?"


def build_prompt(examples: list[pd.Series], query: pd.Series) -> str:
    """
    Build a few-shot prompt.

    examples : list of DataFrame rows used as in-context demonstrations
    query    : the row to predict
    """
    header = (
        "You are a materials scientist specialising in lithium battery electrolytes. "
        "Below are experimental ionic conductivity measurements. "
        "Each entry describes an electrolyte formulation followed by its measured ionic conductivity.\n\n"
        "Predict the ionic conductivity (in mS/cm) for the final entry. "
        "Reply with ONLY a single number (no units, no explanation).\n\n"
        "---\n"
    )
    shots = "\n\n".join(row_to_text(ex, include_target=True) for ex in examples)
    query_text = row_to_text(query, include_target=False)

    return header + shots + "\n\n" + query_text


# ─── Few-Shot Example Selection ────────────────────────────────────────────────

class RandomSelector:
    """Randomly sample k examples from the training set."""
    def __init__(self, train_df: pd.DataFrame, seed: int = 42):
        self.train_df = train_df.reset_index(drop=True)
        self.rng = random.Random(seed)

    def select(self, query: pd.Series, k: int) -> list[pd.Series]:
        indices = self.rng.sample(range(len(self.train_df)), k)
        return [self.train_df.iloc[i] for i in indices]


class SimilaritySelector:
    """
    Select the k nearest neighbours in feature space.
    Features: solvent ratios + salt (one-hot) + c + T
    """
    def __init__(self, train_df: pd.DataFrame):
        self.train_df = train_df.reset_index(drop=True)
        # Encode features
        self.feature_matrix, self.scaler, self.salt_categories = \
            self._encode(train_df)
        self.nn = NearestNeighbors(n_neighbors=20, metric="euclidean")
        self.nn.fit(self.feature_matrix)

    def _encode(self, df: pd.DataFrame):
        salt_dummies = pd.get_dummies(df["salt"], prefix="salt")
        salt_cats    = list(salt_dummies.columns)
        num_feats    = df[SOLVENT_COLS + ["c", "T"]].fillna(0)
        X = pd.concat([num_feats, salt_dummies], axis=1).values.astype(float)
        scaler = StandardScaler()
        X = scaler.fit_transform(X)
        return X, scaler, salt_cats

    def _encode_query(self, query: pd.Series):
        salt_row = {c: 0.0 for c in self.salt_categories}
        salt_key = f"salt_{query['salt'].strip()}"
        if salt_key in salt_row:
            salt_row[salt_key] = 1.0
        num = [query.get(c, 0.0) for c in SOLVENT_COLS + ["c", "T"]]
        x = np.array(num + list(salt_row.values()), dtype=float).reshape(1, -1)
        return self.scaler.transform(x)

    def select(self, query: pd.Series, k: int) -> list[pd.Series]:
        xq = self._encode_query(query)
        distances, indices = self.nn.kneighbors(xq, n_neighbors=min(k, len(self.train_df)))
        return [self.train_df.iloc[i] for i in indices[0]]


# ─── LLM Inference ────────────────────────────────────────────────────────────

_FLOAT_RE = re.compile(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?")


def _parse_float(text: str) -> float | None:
    """Return the last float-looking token in ``text`` (reasoning models often
    emit chatter before the final number; the last match is the answer)."""
    if not text:
        return None
    matches = _FLOAT_RE.findall(text)
    for token in reversed(matches):
        try:
            return float(token)
        except ValueError:
            continue
    return None


def call_deepseek(
    client,
    prompt: str,
    model: str = DEFAULT_MODEL,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    retries: int = 3,
    return_meta: bool = False,
):
    """Call DeepSeek API and parse a float from the response.

    deepseek-v4-flash is a reasoning model: completion tokens cover both the
    hidden reasoning trace and the visible answer. If max_tokens is too small
    the visible content can be empty (finish_reason='length').
    """
    for attempt in range(retries):
        try:
            resp = client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=max_tokens,
                temperature=0.0,
            )
            msg = resp.choices[0].message
            text = (msg.content or "").strip()
            value = _parse_float(text)
            usage = getattr(resp, "usage", None)
            finish = resp.choices[0].finish_reason
            prompt_tokens = getattr(usage, "prompt_tokens", None) if usage else None
            completion_tokens = getattr(usage, "completion_tokens", None) if usage else None
            if value is None:
                reasoning = getattr(msg, "reasoning_content", None) or ""
                print(f"  [warn] no float (finish={finish}, prompt={prompt_tokens}, "
                      f"completion={completion_tokens}): content={text!r}  "
                      f"reasoning_len={len(reasoning)}")
            if return_meta:
                return value, {
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens,
                    "finish_reason": finish,
                    "content": text,
                    "reasoning_content": getattr(msg, "reasoning_content", None) or "",
                }
            return value
        except Exception as e:
            wait = 2 ** attempt
            print(f"  [retry {attempt+1}] {e} — waiting {wait}s")
            time.sleep(wait)
    return None


# ─── Baseline ─────────────────────────────────────────────────────────────────

def baseline_knn_predict(train_df: pd.DataFrame, test_df: pd.DataFrame, k: int = 5) -> np.ndarray:
    """Simple KNN regression baseline (same feature space as SimilaritySelector)."""
    from sklearn.neighbors import KNeighborsRegressor
    salt_train = pd.get_dummies(train_df["salt"], prefix="salt")
    salt_test  = pd.get_dummies(test_df["salt"],  prefix="salt")
    salt_train, salt_test = salt_train.align(salt_test, join="left", axis=1, fill_value=0)
    salt_test  = salt_test.reindex(columns=salt_train.columns, fill_value=0)

    def make_X(df, salt_df):
        num = df[SOLVENT_COLS + ["c", "T"]].fillna(0).values
        return np.hstack([num, salt_df.values])

    X_train = make_X(train_df, salt_train)
    X_test  = make_X(test_df,  salt_test)

    scaler  = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test  = scaler.transform(X_test)

    knn = KNeighborsRegressor(n_neighbors=k, weights="distance", metric="euclidean")
    knn.fit(X_train, train_df["log_k"].values)
    return 10 ** knn.predict(X_test)


# ─── Evaluation ───────────────────────────────────────────────────────────────

def evaluate(y_true: np.ndarray, y_pred: np.ndarray, name: str):
    """Print regression metrics."""
    mask = ~np.isnan(y_pred)
    y_t  = y_true[mask]
    y_p  = y_pred[mask]
    if mask.sum() == 0:
        print(f"\n{'─'*50}\n  {name}\n{'─'*50}\n  n evaluated : 0 / {len(y_pred)} (no parsable predictions)")
        return {"name": name, "n": 0, "MAE": None, "RMSE": None, "logMAE": None, "R2": None}
    mae  = mean_absolute_error(y_t, y_p)
    rmse = math.sqrt(np.mean((y_t - y_p) ** 2))
    r2   = r2_score(y_t, y_p)
    log_mae = mean_absolute_error(np.log10(np.clip(y_t, 1e-6, None)),
                                  np.log10(np.clip(y_p, 1e-6, None)))
    print(f"\n{'─'*50}")
    print(f"  {name}")
    print(f"{'─'*50}")
    print(f"  n evaluated : {mask.sum()} / {len(y_pred)}")
    print(f"  MAE         : {mae:.4f} mS/cm")
    print(f"  RMSE        : {rmse:.4f} mS/cm")
    print(f"  log-MAE     : {log_mae:.4f}")
    print(f"  R²          : {r2:.4f}")
    return {"name": name, "n": int(mask.sum()), "MAE": mae, "RMSE": rmse, "logMAE": log_mae, "R2": r2}


# ─── Main ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv",      default="data/calisol23.csv")
    parser.add_argument("--api_key",  default=os.getenv("DEEPSEEK_API_KEY", ""))
    parser.add_argument("--model",    default=DEFAULT_MODEL)
    parser.add_argument("--n_shot",   type=int, default=8)
    parser.add_argument("--n_test",   type=int, default=50,
                        help="Number of test samples (use -1 for full test set)")
    parser.add_argument("--selector", choices=["random", "similarity"], default="similarity")
    parser.add_argument("--test_size",type=float, default=0.1)
    parser.add_argument("--seed",     type=int, default=42)
    parser.add_argument("--output",   default="results/icl_results.json")
    parser.add_argument("--max_tokens", type=int, default=DEFAULT_MAX_TOKENS,
                        help="Max completion tokens (must cover hidden reasoning trace)")
    parser.add_argument("--dry_run",  action="store_true",
                        help="Print example prompt only, no API calls")
    args = parser.parse_args()

    # ── Load data
    print(f"Loading {args.csv} ...")
    df = load_data(args.csv)
    print(f"  {len(df)} valid rows loaded")

    train_df, test_df = train_test_split(df, test_size=args.test_size,
                                         random_state=args.seed)
    train_df = train_df.reset_index(drop=True)
    test_df  = test_df.reset_index(drop=True)

    if args.n_test > 0:
        test_df = test_df.sample(n=min(args.n_test, len(test_df)),
                                 random_state=args.seed).reset_index(drop=True)
    print(f"  Train: {len(train_df)}, Test: {len(test_df)}")

    # ── Example selector
    if args.selector == "similarity":
        print("Building similarity index ...")
        selector = SimilaritySelector(train_df)
    else:
        selector = RandomSelector(train_df, seed=args.seed)

    # ── Dry run: just show one prompt
    if args.dry_run:
        query   = test_df.iloc[0]
        examples = selector.select(query, args.n_shot)
        prompt   = build_prompt(examples, query)
        print("\n" + "="*60)
        print("EXAMPLE PROMPT")
        print("="*60)
        print(prompt)
        print("="*60)
        print(f"\nTrue k = {query['k']:.4f} mS/cm")
        return

    # ── KNN baseline
    print("\nRunning KNN baseline ...")
    knn_preds = baseline_knn_predict(train_df, test_df, k=5)
    y_true    = test_df["k"].values
    results   = [evaluate(y_true, knn_preds, "KNN Baseline (k=5)")]

    # ── DeepSeek ICL
    if not args.api_key:
        print("\n[skip] No API key provided — set --api_key or DEEPSEEK_API_KEY env var")
    elif not OPENAI_AVAILABLE:
        print("\n[skip] openai package not available")
    else:
        client = OpenAI(api_key=args.api_key, base_url=DEEPSEEK_BASE_URL)
        icl_preds = np.full(len(test_df), np.nan)
        per_sample = []
        traces_path = os.path.splitext(args.output)[0] + "_traces.jsonl"
        traces_f = open(traces_path, "w", encoding="utf-8")

        iterator = range(len(test_df))
        if TQDM_AVAILABLE:
            iterator = tqdm(iterator, desc=f"ICL ({args.n_shot}-shot)")

        for i in iterator:
            query    = test_df.iloc[i]
            examples = selector.select(query, args.n_shot)
            prompt   = build_prompt(examples, query)
            pred, meta = call_deepseek(client, prompt, model=args.model,
                                       max_tokens=args.max_tokens, return_meta=True)
            if pred is not None:
                icl_preds[i] = pred
            per_sample.append({
                "idx": int(i),
                "true_k": float(query["k"]),
                "pred_k": float(pred) if pred is not None else None,
                "T": float(query["T"]),
                "salt": str(query["salt"]),
                "prompt_tokens": meta["prompt_tokens"],
                "completion_tokens": meta["completion_tokens"],
                "finish_reason": meta["finish_reason"],
            })
            # Stream trace to disk so a crash mid-run still keeps prior traces
            traces_f.write(json.dumps({
                "idx": int(i),
                "true_k": float(query["k"]),
                "pred_k": float(pred) if pred is not None else None,
                "T": float(query["T"]),
                "salt": str(query["salt"]),
                "selector": args.selector,
                "n_shot": args.n_shot,
                "prompt_tokens": meta["prompt_tokens"],
                "completion_tokens": meta["completion_tokens"],
                "finish_reason": meta["finish_reason"],
                "content": meta["content"],
                "reasoning_content": meta["reasoning_content"],
            }, ensure_ascii=False) + "\n")
            traces_f.flush()

        traces_f.close()

        label = f"DeepSeek ICL ({args.n_shot}-shot, {args.selector} selector)"
        results.append(evaluate(y_true, icl_preds, label))

        # Per-sample CSV alongside the aggregate JSON
        per_sample_path = os.path.splitext(args.output)[0] + "_predictions.csv"
        pd.DataFrame(per_sample).to_csv(per_sample_path, index=False)
        print(f"Per-sample predictions saved to {per_sample_path}")
        print(f"Reasoning traces saved to {traces_path}")

    # ── Save
    with open(args.output, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {args.output}")


if __name__ == "__main__":
    main()
