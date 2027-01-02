# Early Layer Exit on Mathematical Problem Solving

Research project for the Natural Language Processing course at École Polytechnique.

We study how early in the forward pass a decoder-only language model commits to the correct answer of a short mathematical problem, and how this depth depends on problem difficulty. Intermediate hidden states are decoded with the logit lens, which gives, for every layer, the prediction the model would make if it exited at that layer. From these predictions we measure (i) the exit depth, defined as the first layer from which the top-1 token is correct and stays correct up to the last layer, and (ii) the accuracy and compute trade-off of a confidence-based exit rule, which stops at the first layer whose top-1 token is a number with probability at least a threshold tau.

## Tasks

Four synthetic families, 5 difficulty levels each, 200 problems per level (arithmetic was generated up to 10 steps; levels 1 to 5 are reported). All problems have a single-token integer answer and are prompted with three fixed few-shot examples.

| Family | Example | Difficulty level |
|---|---|---|
| Arithmetic | `Start with 9. Multiply by 5. Subtract 6.` | number of operations |
| Chaining | `p=22, k=7, r=k, f=p. What is r?` | number of variable hops; an interleaved second chain serves as distractor |
| Comparison | `Which is larger, 65 or 98 ?` | distance between the two numbers; the smaller number serves as distractor |
| Equations | `4x + 7 = 51. What is x?` | equation structure, from `x + a = b` to `ax + b = cx + d` |

Comparison levels are reversed in the CSV (1 = hardest) and flipped in the notebook.

## Models

Llama-3.2 (1B, 3B), LayerSkip-Llama (3.2-1B, 3-8B) and OLMo-2 (1B, 13B, 32B). LayerSkip models are trained with layer dropout and an early-exit loss, and serve as a reference for models designed to exit early. OLMo-2-1B was run but is not in the report.

## Repository

```
src/generators.py        problem generators for the four families
src/few_shot.py          few-shot prompts
src/logit_lens.py        per-layer decoding of the last position (top-1, probability and rank of the answer and distractor)
early_exit.ipynb         first exploratory version: problem set generation and initial runs on the small models
run_heavy.py             final results: logit-lens runs of all models on all families
plots_all_results.ipynb  analysis and figures
data/problem_sets/       reference datasets (generated problems)
data/results/heavy/      one CSV per (family, model), one row per problem and layer
plots/final/             figures used in the report
requirements.txt         Python packages
```

## Reproduction

Requires Python 3.10+, `torch`, `transformers`, `pandas`, `numpy` and `matplotlib`, and access to the gated Llama checkpoints on Hugging Face. The runs were done on a single A100 80GB GPU in bfloat16.

```
python run_heavy.py --test                      # 5 problems per family and model, nothing saved
python run_heavy.py                             # all families; finished (family, model) pairs are skipped
python run_heavy.py --families arithmetic       # a single family
```

The figures are then produced by running `plots_all_results.ipynb` from top to bottom; run the notebook from the repo root.
