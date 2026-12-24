"""Logit-lens runs of the heavy models on all 4 problem families (RunPod, one A100 80GB).

Usage (from the repo root):
    python run_heavy.py --test                                        # 5 problems per family and model, to check and time
    nohup python run_heavy.py --families arithmetic > run.log 2>&1 &  # one family only (pilot)
    nohup python run_heavy.py > run.log 2>&1 &                        # all families; finished pairs are skipped
Results: data/results/heavy/<family>__<model>.csv (one file per pair; finished pairs are skipped on rerun).
"""
import argparse
import gc
import time
from pathlib import Path

import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.few_shot import FEW_SHOT_ARITHMETIC, FEW_SHOT_CHAIN, FEW_SHOT_COMPARAISON, FEW_SHOT_EQUATION
from src.logit_lens import logit_lens_rows

HEAVY_MODELS = [
    # light models (rerun for consistency)
    "meta-llama/Llama-3.2-1B",
    "meta-llama/Llama-3.2-3B",
    "allenai/OLMo-2-0425-1B",
    "facebook/layerskip-llama3.2-1B",
    # heavy models
    # "meta-llama/Meta-Llama-3-8B",     # access pending
    "facebook/layerskip-llama3-8B",
    "allenai/OLMo-2-1124-13B",
    "allenai/OLMo-2-0325-32B",
]

# The SAME problem sets as the light-model runs, so ids and results stay comparable.
PROBLEMS = Path("data/problem_sets")
FAMILIES = {
    #  family:        (problems file,                    few-shot,              text column,    distractor column)
    "arithmetic":    (PROBLEMS / "arithmetic_problems.csv",  FEW_SHOT_ARITHMETIC,  "instructions", None),
    "chaining":      (PROBLEMS / "chain_problems.csv",       FEW_SHOT_CHAIN,       "question",     "distractor_value"),
    "comparaison":   (PROBLEMS / "comparaison_problems.csv", FEW_SHOT_COMPARAISON, "question",     "wrong"),
    "equation":      (PROBLEMS / "equation_problems.csv",    FEW_SHOT_EQUATION,    "question",     None),
}
OUT = Path("data/results/heavy")
OUT.mkdir(parents=True, exist_ok=True)


def main(test: bool, families: list[str]):
    for m in HEAVY_MODELS:
        todo = [f for f in families if test or not (OUT / f"{f}__{m.split('/')[-1]}.csv").exists()]
        if not todo:
            print(f"{m}: all families done, skipped", flush=True)
            continue

        tok = AutoTokenizer.from_pretrained(m)
        model = AutoModelForCausalLM.from_pretrained(m, dtype=torch.bfloat16, device_map="cuda", use_kernels=False).eval()
        print(f"\n{m}: loaded, {model.config.num_hidden_layers} layers", flush=True)

        for family in todo:
            path, few_shot, text_col, distr_col = FAMILIES[family]
            df = pd.read_csv(path)
            if test:
                df = df.groupby("level" if "level" in df else df.columns[1]).head(1).head(5)
            rows, t0 = [], time.time()
            for i, pb in enumerate(df.itertuples(index=False)):
                prompt = few_shot + f"Q: {getattr(pb, text_col)}\nA: "
                distr = getattr(pb, distr_col) if distr_col else None
                for row in logit_lens_rows(model, tok, prompt, pb.answer, distr):
                    rows.append({"model": m, "pb_id": pb.id, **row})
                if (i + 1) % 200 == 0:
                    print(f"  {family}: {i + 1}/{len(df)} ({time.time() - t0:.0f}s)", flush=True)
            dt = time.time() - t0
            res = pd.DataFrame(rows)
            last = res[res["layer"] == res["layer"].max()]
            print(f"  {family}: {len(df)} problems in {dt:.0f}s ({dt / len(df):.2f}s/problem), "
                  f"last-layer accuracy {last['correct'].mean():.1%}", flush=True)
            if not test:
                res.to_csv(OUT / f"{family}__{m.split('/')[-1]}.csv", index=False)

        del model
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--test", action="store_true", help="5 problems per family, nothing saved")
    parser.add_argument("--families", nargs="+", choices=list(FAMILIES), default=list(FAMILIES),
                        help="families to run (default: all four)")
    args = parser.parse_args()
    main(args.test, args.families)