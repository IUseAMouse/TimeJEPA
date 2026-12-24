# TimeJEPA: Joint-Embedding Predictive Architectures for Time Series

TimeJEPA asks one question: can a Joint Embedding Predictive Architecture,
trained as an energy-based model on time series, learn representations of the
future that are coherent enough to tell plausible futures from implausible
ones? The answer, measured on frozen checkpoints, is yes.

The released model is **TimeJEPA-EBM**: 1.1M parameters, of which the encoder
is 0.6M. Its weights are on
[Hugging Face](https://huggingface.co/IUseAMouse/TimeJEPA-EBM). Frozen, it
judges futures it did not generate, and its encoder ranks 8th of 20 on
[CAFE](https://huggingface.co/spaces/Forgis/CAFE-leaderboard), 3rd on
forecasting events.

Everything was trained on three RTX 3090s by one person.

## TimeJEPA-EBM: the latent as judge

A pretrained JEPA is implicitly an energy over (context, future) pairs:

    E(x, y) = 1 - cos(pred(enc(x)), enc(y))

The encoder embeds the context, the predictor produces the embedding of the
future, and the pretraining objective lowers E on true pairs. Nothing below
trains anything further: the checkpoints are read frozen.

![Rank of the true future among 34 candidates](docs/assets/judge_rank_probe.png)

**The judge exists, and finetuning destroys it.** The probe presents each
checkpoint with 34 candidate futures for a context (32 block bootstraps of the
past, the seasonal naive, and the truth) and reads the normalized rank of the
truth under E. Chance is 0.50.

| Checkpoint | Rank of the true future |
|---|---|
| chance | 0.500 |
| TimeJEPA-EBM (1.1M, pretrained only) | 0.219 |
| the same weights after finetuning as a forecaster | 0.349 |

The energy follows the real distance to the truth (correlation with the MAE of
each candidate 0.35 on the released judge, 0.62 to 0.77 on earlier ones), on
every dataset probed, including those the forecaster gets wrong. The judge
peaks early in pretraining and erodes while the validation loss keeps
improving; finetuning the same weights into a forecaster degrades it from
0.219 to 0.349.

**What the judge knows.** On a controlled simulator with a known arrow of
time, the energy separates a future from its time reversal with an AUC of
0.808 and reacts to out-of-range actions at 0.935. It does not carry
continuity between context and future: a future teleported to another level
is accepted (AUC 0.556, chance). The energy is a classifier of futures, not a
regularizer: used as a penalty inside a planner it does not reduce
constraint violations.

**A zero-training reranker.** Given a proposer, the judge turns a pool of
candidate futures into weighted quantiles. With TTM-R3 as proposer, on the
six Nixtla long-horizon datasets, weighted quantile loss as a ratio to the
seasonal naive:

| | ettm1 | ettm2 | etth1 | etth2 | weather | exchange |
|---|---|---|---|---|---|---|
| TTM-R3 alone | 0.88 | 0.81 | 0.85 | 0.95 | **0.63** | 0.88 |
| TTM-R3 + frozen judge | **0.77** | **0.72** | **0.71** | **0.78** | 0.64 | **0.78** |

Six of six beaten or tied, replicated with judges from two pretraining
lineages. On the 97 GIFT-Eval configurations (150 instances each, paired
windows), the reranked fan takes 5.3 CRPS points off TTM's collapsed point
forecast (0.7258 to 0.6732) for a 3.8 % MASE cost. Given a deliberately
biased proposer, the judge moves its mass to the alternative center kept in the
pool: a verifier that can fire its proposer. Coverage (0.62 against 0.80
nominal) is the open gap.

**What did not work**: selecting the resampling
rate by energy is worse than selecting it by backtest; reweighting the
forecaster's own calibrated fan with its judge dilutes it; refining
candidates by gradient descent on E helps only on uncentered pools; and the
forecaster and the judge are two checkpoints, not one.

## CAFE: the encoder reads the state of physical systems

[CAFE](https://github.com/Forgis-Labs/CAFE), by Forgis, calls a frozen model on
recordings of wind turbines, robot arms, spacecraft and rivers, and fits the
same small head on the embeddings of every model. Three tasks: classification
(C, 19 datasets), anomaly identification (A, 12) and forecasting events (FE,
15). The score is the mean of the three. TimeJEPA-EBM was trained for none of
them: it only learned to predict the embedding of what follows.

| Rank | Model | Parameters | CAFE | C | A | FE |
|---|---|---|---|---|---|---|
| 1 | Kabosu-0.6M | 0.62M | 0.7482 | 0.8400 | 0.6715 | 0.7330 |
| 2 | ci-proto | 167M | 0.7456 | 0.8427 | 0.6598 | 0.7342 |
| 3 | Saturn-20M | 20.8M | 0.7433 | 0.8408 | 0.6592 | 0.7299 |
| 4 | Saturn-10M | 10.6M | 0.7408 | 0.8381 | 0.6593 | 0.7249 |
| 5 | Saturn-1M | 0.97M | 0.7337 | 0.8244 | 0.6549 | 0.7219 |
| 6 | Chronos-2 | 119.5M | 0.7328 | 0.8349 | 0.6428 | 0.7208 |
| 7 | Mantis | 8.1M | 0.7286 | 0.8376 | 0.6545 | 0.6936 |
| **8** | **TimeJEPA-EBM** | **1.1M** | **0.7271** | 0.8154 | 0.6351 | **0.7307** |
| 11 | TiRex-2 | 82.5M | 0.7067 | 0.8351 | 0.6327 | 0.6524 |
| 12 | Timestral-209M | 209.3M | 0.7014 | 0.8343 | 0.6304 | 0.6396 |
| 13 | t0 | 255.6M | 0.7003 | 0.8185 | 0.6271 | 0.6554 |
| 16 | Timestral-5M | 5.2M | 0.6947 | 0.8200 | 0.6114 | 0.6528 |
| 18 | TimesFM-3 | 330.7M | 0.6862 | 0.8145 | 0.6226 | 0.6214 |

[Leaderboard](https://huggingface.co/spaces/Forgis/CAFE-leaderboard) of 20
December 2026, 20 models, 13 shown; the entry is verified by the maintainers.
On forecasting events, TimeJEPA-EBM is ahead of models up to 300 times its
size. One forward pass, each channel read alone, 512 values per channel: the
hidden states after block 1, after block 2 and at the encoder's output, each
averaged over the patches, and the output state of the last patch. The
submission is in
[`submissions/TimeJEPA-EBM`](https://github.com/Forgis-Labs/CAFE/tree/main/submissions/TimeJEPA-EBM).

## Training a forecasting head, evaluated on GIFT-Eval

![A von Karman vortex street forecast one pixel per series](docs/assets/vortex.gif)

The same weights make a small zero-shot forecaster. A quantile head is trained
on top (cross-attention over the context and an MLP, nine quantiles that cannot
cross) and the whole model is finetuned with it for one epoch on the same corpus. The
animation is that 1.14M-parameter model forecasting a fluid simulation it has
never seen, every pixel as an independent series: the red frame marks the end
of the context, and the fan width in the third panel is the model's own
uncertainty (empirical 80 % coverage on this scene: 0.79).

GIFT-Eval, 97 configurations, zero-shot, no per-dataset adaptation, geometric
means of the ratio to the official seasonal naive, lower is better:

| Model | Parameters | Inference | MASE | CRPS |
|---|---|---|---|---|
| TimeJEPA-EBM, finetuned with a quantile head | 1.14M | sign flip + test-time backtest resampling | **0.815** | **0.559** |

The forecaster and the judge are two checkpoints: finetuning degrades the
judge (table above).

## Usage

```bash
pip install git+https://github.com/IUseAMouse/TimeJEPA.git
```

Judge candidate futures:

```python
import numpy as np
import torch
from timejepa.hub import from_pretrained
from timejepa.judge import energy

judge = from_pretrained("IUseAMouse/TimeJEPA-EBM")

context = np.asarray(history[-1024:], dtype=np.float32)                  # raw values
candidates = np.stack([future_a, future_b, future_c]).astype(np.float32) # [n, horizon]
with torch.no_grad():
    _, e = energy(judge, context, candidates)      # [n], lower is more plausible
ranking = np.argsort(e)
```

Embed a series with the frozen encoder (the readout scored on CAFE):

```python
x = torch.as_tensor(context)[None, :, None]        # [1, time, 1], one channel
judge.robust_scaler.fit(x)
x = judge.revin(judge.robust_scaler.transform(x), mode="norm")
with torch.no_grad():
    _, hidden = judge.online_encoder(judge.patching(x), return_hidden_states=True)
    embedding = torch.cat([hidden[0].mean(1), hidden[1].mean(1),
                           hidden[-1].mean(1), hidden[-1][:, -1]], -1)   # [1, 512]
```

Normalization lives inside the model: feed raw values. Interpolate NaNs in the
context before calling. The rank probe is `scripts/probe_energy.py`, the
propose-judge-reweight readout `scripts/evaluate_energy.py`.

The weights of the finetuned forecaster are not distributed; the commands of
[Training and evaluation](#training-and-evaluation) produce them.
`scripts/evaluate_gift.py` is its reference inference pipeline.

## Setup

[uv](https://github.com/astral-sh/uv) manages the environment:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
git clone https://github.com/IUseAMouse/TimeJEPA.git
cd TimeJEPA
make install
```

Evaluation data, the 97 GIFT-Eval configurations (a few GB):

```bash
make gift-download
```

Pretraining corpus: LOTSA plus a seeded synthetic generator, streamed and
converted once. Subsets overlapping any evaluation benchmark are excluded by
verified name patterns.

```bash
python scripts/prepare_lotsa.py --out data/processed/lotsa
```

The TTM hybrid experiments need one extra dependency:

```bash
uv pip install -e ".[ttm]"
```

## Architecture

![TimeJEPA architecture](docs/assets/architecture.png)

The model forecasts in embedding space. An encoder cuts the context into
patches of 16 steps and embeds them with a RoPE transformer. A predictor
reads those embeddings through learned queries, one query per future patch,
and produces the embeddings of the future. The quantile head, once finetuned,
decodes each of them into nine quantiles: the median is regressed directly and the other
levels are stacked on top of it as positive widths, so the fan cannot cross.

Two normalizations let one checkpoint work at any scale: a robust arcsinh
compression that tames spikes, then a per-window standardization. Both are
inverted at the output.

During pretraining, the target embeddings come from a slow moving-average
copy of the encoder, and a variance regularizer keeps the embedding space
from collapsing. The forecaster is then finetuned for one epoch with a
pinball loss on the quantile fan.

## Training and evaluation

```bash
# Pretrain (lotsa_tiny_v3 is the recipe of TimeJEPA-EBM)
python scripts/train.py --config-name lotsa_tiny_v3 wandb.run_name=my-run

# Finetune with the forecasting head (one cosine epoch, every checkpoint kept)
python scripts/train.py --config-name lotsa_tiny_v3_zeroshot \
    '+training.pretrained_encoder_path="checkpoints/.../<ckpt>"' +training.pretrained_encoder_trusted=true

# GIFT-Eval, 97 configs, under 15 minutes on one 3090 (sign flip and
# backtest resampling, the inference of the table above)
python scripts/evaluate_gift.py --config-name lotsa_tiny_v3_eval \
    '+checkpoint_path="checkpoints/.../<ckpt>"' +trusted_checkpoint=true +tta_flip=true +ratein=backtest

# Video demo: every pixel forecast as an independent series
python scripts/forecast_video.py
```

A checkpoint is read with `weights_only=True`, so no code in it runs; the `trusted` keys
above read a full Lightning checkpoint (its OmegaConf hyper-parameters), for a file of known
origin. A `.safetensors` file needs neither.

## Project structure

```text
src/timejepa/             # data, models, training, evaluation
scripts/                  # entry points: train, evaluate_gift, probes, demos
configs/model/            # one-variable config lineages
evaluation/               # per-config JSON results, cached
```

## Citation

Paper in preparation. Until the arXiv version lands:

```bibtex
@misc{vincent2026timejepa,
  author = {Vincent, Yvann},
  title  = {TimeJEPA: Small Joint-Embedding Foundation Forecasters},
  year   = {2026},
  url    = {https://github.com/IUseAMouse/TimeJEPA}
}
```

## License

Code: [MIT](LICENSE). Weights of TimeJEPA-EBM: Apache-2.0.
