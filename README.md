# The Order Effect

Few-shot prompts give different answers when the examples are reordered. A cheap fix is to ask twice with two orders and
average the probabilities. This project studies which two orders to use.

## Research question

**For the same two prompts per item, does pairing an order of the examples with its exact reverse give more stable
predictions than pairing two random orders? When does it, why, and what does it do to accuracy?**

## Studies

There are two studies. The first uses SST-2 with four examples and Qwen2.5-0.5B and 1.5B. The second adds three
datasets (CoLA, SUBJ, tweet irony), three models (Qwen2.5-3B, 7B and SmolLM2-1.7B), prompts with 8 and 16 examples and
two other wordings. Its plan is in [EXPERIMENTS.md](EXPERIMENTS.md).

## Results

With four examples, over 20 model-dataset settings, two draws of a reverse pair disagree less often than two draws
of a random pair: by 3.1 percentage points on average (95% interval 2.8 to 3.4), and in 19 of the 20. Accuracy rises by
0.3 points on average. Reversal helps when more than 12/23 (52.2%) of the variance caused by order flips sign under
reversal; this rule picks the more stable method in 142 of 146 cases (one case is one model with one demonstration set).

Reversal reduces the variance caused by order but not label bias: on SUBJ with 16 examples the 1.5B model
becomes more stable and loses 6.4 points of accuracy, unless its label bias is calibrated first.

All tables, figures and compact scores are in `results/`. To rebuild the second study's tables from them:

```bash
python -m order_effect synthesize --root results --output recreated/synthesis
```

## Setup

```bash
pip install -r requirements.txt        # plus a torch build for your machine
python -m pytest -m "not gpu"          # offline tests
```

## Running the experiments

Scoring needs a CUDA GPU. On Colab, open `notebooks/Order_Effect_Colab.ipynb`, choose a GPU runtime and follow the first
cell. From a terminal:

```bash
python -m order_effect run --profile core --root runs                             # 1.5B, SST-2, 3 demonstration sets
python -m order_effect run --profile full --root runs                             # adds 0.5B
python -m order_effect run --profile deep --root runs                             # both models, 10 demonstration sets
python -m order_effect run --profile wide --config configs/cola.json --root runs  # 3B, 7B and SmolLM2 on CoLA
python -m order_effect run --profile core --shots 8 --root runs                   # 8 examples
python -m order_effect synthesize --root runs                                     # tables and figures over all runs
```

A run can be stopped and restarted; finished scores are kept. `--profile pilot` is a quick check on 20 items, and
`--profile fixture` runs the whole pipeline on a CPU with made-up scores.

Tables and figures can be rebuilt without a GPU from a saved `replay.zip`, which holds scores and labels but no text:

```bash
python -m order_effect replay --bundle results/analysis/full-5a21858b08dc/replay.zip --output recreated
```

## Layout

- `order_effect/`: data preparation, scoring, analysis and plots
- `configs/`: settings; `study.json` is the base and the others change the dataset or wording
- `notebooks/`: Colab notebook, saved with the outputs of a complete run of the first study
- `tests/`: unit tests; `test_gpu.py` needs a GPU
- `results/`: `analysis/` has the saved scores of each run, `sst2/` the first study, `synthesis/` the second

## Notes

- Scores are computed in float32. With bfloat16 the same prompt moved by up to 0.03 in probability depending on its batch.
- The reported runs used an A100 on Colab with Python 3.13, torch 2.14.1 and transformers 4.57.3.
- Datasets: [SST-2](https://huggingface.co/datasets/stanfordnlp/sst2),
  [CoLA](https://huggingface.co/datasets/nyu-mll/glue), [SUBJ](https://huggingface.co/datasets/SetFit/subj),
  [TweetEval irony](https://huggingface.co/datasets/cardiffnlp/tweet_eval).

## AI Acknowledgements

Claude Code was used to write code and run the experiments.
