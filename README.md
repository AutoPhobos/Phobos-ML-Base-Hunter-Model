# Phobos ML Base Hunter Model

A small neural network that looks at one Minecraft chunk, every block and entity the
client can see in it, and says whether it is a **base** or just a pile of storage blocks,
such as the 17 ender chests someone dropped near spawn.

It is for the Base Hunter bot in [Phobos Client 2.0](https://github.com/AutoPhobos/Phobos-Client-2.0).
Today the bot reports any chunk over a fixed count (5 shulker boxes, 5 double chests or
10 ender chests). With this model it will report only chunks the model rates as a base.

**Status: set up, not trained.** `models/untrained.pbhm` has random weights, so its
answers mean nothing yet. Training needs labelled chunks from real servers, and none have
been collected. The training code itself works: it is tested on made-up data (below).

## How it fits together

```
 Phobos client (Kotlin)           this repository                         Phobos client
┌──────────────────────┐   ┌────────────────────────────────────────┐   ┌───────────────────┐
│ Base Hunter sees a   │   │ phobos_ml (Python)   model/ (Mojo)     │   │ loads the .pbhm,  │
│ chunk -> writes a    │──►│ dumps -> features -> train -> .pbhm    │──►│ computes the same │
│ JSON line (a "dump") │   │          (.pbhd)                       │   │ features, reports │
└──────────────────────┘   └────────────────────────────────────────┘   │ only bases        │
                                                                         └───────────────────┘
```

- **Dumps** (`schema/dump-v1.md`): one JSON line per chunk. It holds block counts by name,
  storage block positions, entities, the height map and a label (`base` / `not_base`).
- **Features** (`phobos_ml/features.py`, listed in `schema/features-v1.json`): 71 numbers
  per chunk, made from counts, ratios and heights. Examples: how many shulkers, what share
  of the storage is ender chests, whether storage blocks touch each other, the largest
  connected group, whether they are underground, how built-up the chunk is.
- **Model** (`model/*.mojo`): a multilayer perceptron, 71 -> 64 -> 32 -> 1 with ReLU and a
  sigmoid output, 6,721 parameters. Written in Mojo: forward pass, backpropagation, Adam,
  class-weighted loss, early stopping and a decision threshold.
- **Model file** (`.pbhm`, `phobos_ml/formats.py`): a small binary file with the input
  normalisation, the weights and the threshold. The client reads it directly, so it needs
  no ML library and no Mojo, just 6,721 multiplications per chunk.

## Setup

Needs Linux or macOS (Mojo does not run natively on Windows; use WSL), Python 3.10+.

```bash
python3 -m venv .venv
```
```bash
. .venv/bin/activate
```
```bash
pip install -r requirements.txt
```
```bash
scripts/check.sh
```

`check.sh` builds `build/phobos-model` from the Mojo sources and runs every test. The
Python half needs nothing beyond the standard library.

## Commands

Python (`python3 -m phobos_ml ...`):

| command | does |
| --- | --- |
| `build chunks.jsonl labels.jsonl -o data/train.pbhd` | the client's files -> dataset for training; newest dump and newest label per chunk, unlabelled skipped |
| `predict model.pbhm dumps.jsonl` | score dumps with a model (plain Python, slow, the reference) |
| `vector dumps.jsonl` | print each dump's feature vector |
| `schema` | rewrite `schema/features-v1.json` |
| `synthetic -n 2000 -o data/syn.jsonl` | made-up dumps, for testing only |

Mojo (`build/phobos-model ...`, or `mojo run -I model model/main.mojo ...`):

| command | does |
| --- | --- |
| `init [-o models/untrained.pbhm] [--hidden 64,32] [--seed 7]` | a fresh, untrained model |
| `train data.pbhd -o model.pbhm [--epochs 200] [--lr 0.001] [--batch 32] [--l2 0.0001] [--patience 20] [--hidden 64,32] [--seed 7] [--pos-weight 0] [--threshold 0]` | train; prints validation and test precision, recall and F1. Labels may be probabilities; a label of 0.65 or more counts as a base when scoring. `--threshold 0` tunes the threshold on validation, anything else fixes it. Use `--pos-weight 1` with probability labels, or the chances come out too high |
| `predict model.pbhm data.pbhd [--out probs.txt]` | score a dataset |
| `info model.pbhm` | layer sizes, schema, threshold |
| `gradcheck` | backpropagation against finite differences |

## Collecting and labelling, in game

With the Base Hunter on and **Save Chunks** on (default), the client saves every chunk
with at least 3 storage blocks to `phobos/basehunter/chunks.jsonl` in the Minecraft
folder. Label them while you play:

| command | labels |
| --- | --- |
| `;auto base-hunt label base` / `junk` | the last chunk the bot reported |
| `;auto base-hunt label base here` / `junk here` | the chunk you are standing in, even one the bot never reported (a base it missed) |
| `;auto base-hunt label base <x> <z>` / `junk <x> <z>` | the chunk at those block coordinates (the Discord report gives the exact command) |
| `;auto base-hunt label undo` | takes the last label back |
| `;auto base-hunt label stats` | how many bases and junk chunks are labelled |

The files do not grow forever. Unlabelled chunks older than **Keep Days** (7) are
deleted, and the file is kept under **Max MB** (50), oldest unlabelled first. Labelled
chunks are kept. Both are settings of the Base Hunter.

## Training, once there is data

Copy `chunks.jsonl` and `labels.jsonl` from the client's `phobos/basehunter/` into
`data/raw/`, then:

```bash
python3 -m phobos_ml build data/raw/chunks.jsonl data/raw/labels.jsonl -o data/train.pbhd
```
```bash
build/phobos-model train data/train.pbhd -o models/base-hunter-v1.pbhm
```

The trainer splits the chunks 70 / 15 / 15:
- **Training split:** what it learns from.
- **Validation split:** stops training when it stops improving, and picks the threshold
  with the best F1 (ties go to fewer false reports).
- **Test split:** never used for anything, so its numbers are the honest estimate.

## The prototype dataset

Until there are real labelled chunks, `phobos_ml/prop.py` builds them: 19 scenes (stash
walls, chest rooms, ender chest spam, highways, ...), each a builder that places blocks into
natural terrain. **Since v2 the scene does not decide the label.** `phobos_ml/rule.py` does,
from three signals it reads off the finished chunk:

- **P, placement:** storage placed like a stash (4 touching, or 6 with at most a block of gap);
- **M, combination:** more than one kind of storage (at least 2 of the second kind);
- **U, uncommon blocks:** blocks that do not generate in that dimension (16+ obsidian, 4+ of a
  list, or 20+ cobblestone and stone bricks with the storage underground and no dungeon or
  stronghold signs).

Chance of a base: all three 90 %, placement and one other 72 %, a neat row alone 70 %,
combination and uncommon without placement 25 %, one 5 %, none 1 %. Reported at 65 %, so two signals are reported when
placement is one of them, and a neat row (6+ chests or shulkers in a line, gaps of at most
one) is reported on its own. Ender chests never count towards placement. These come from the
user's answers to the v1 and v2 reviews. `review/prop-v2.html` shows the rule,
every scene with drawn examples and its signals, and how the old rule and a trial model
agree with it. `review/prop-v1.html` is the first version, kept for the record.

```bash
python3 -m phobos_ml prop -n 6000 --seed 1 -o data/prop-v2.jsonl
```
```bash
python3 -m phobos_ml build data/prop-v2.jsonl -o data/prop-v2.pbhd
```
```bash
build/phobos-model train data/prop-v2.pbhd -o models/prop-v2.pbhm --threshold 0.65 --pos-weight 1 > data/prop-v2.train.log
```
```bash
python3 -m phobos_ml review -o review/prop-v2.html --model models/prop-v2.pbhm --train-log data/prop-v2.train.log
```

## In the client

The Base Hunter runs the bundled model (`models/prop-v2.pbhm`) and reports chunks at
65 % or more. To try a newly trained model without a new jar, copy it to
`phobos/basehunter/model.pbhm` in the game directory (feature schema 1 only). When the
client's bundled model changes, regenerate the client's check file:

```bash
python3 -m phobos_ml parity --model models/prop-v2.pbhm -o parity.jsonl
```

## Trying it on made-up data

```bash
python3 -m phobos_ml synthetic -n 3000 -o data/syn.jsonl
```
```bash
python3 -m phobos_ml build data/syn.jsonl -o data/syn.pbhd
```
```bash
build/phobos-model train data/syn.pbhd -o data/syn.pbhm
```

The synthetic chunks are easy on purpose (a wall of shulkers versus scattered ender
chests), so the model gets them all right. That proves the pipeline runs and tells you
nothing about real bases.

## Layout

```
phobos_ml/       Python: features, file formats, reference forward pass, synthetic data, CLI
model/           Mojo: binio (files), mlp (network), data (dataset), train, main (CLI)
models/          model files (.pbhm); untrained.pbhm is what `init` makes
schema/          dump format and feature list
data/fixtures/   three hand-made chunks and their exact feature vectors
tests/           the checks scripts/check.sh runs
```
