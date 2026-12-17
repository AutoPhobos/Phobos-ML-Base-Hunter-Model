# Phobos ML Base Hunter Model: project brief

Read this first. It is the goal, the design and the facts that cost time to find, so a
fresh session can continue without rediscovering them.

## The goal

The Base Hunter in [Phobos Client 2.0](https://github.com/AutoPhobos/Phobos-Client-2.0)
(`client/src/main/kotlin/dev/phobos/module/modules/misc/BaseHunter.kt`) flies an elytra spiral
on 5b5t and reports chunks to Discord. Its rule is fixed thresholds per chunk:
Min Shulkers 5, Min Double Chests 5, Min Ender Chests 10. **That reports junk.** The user's
example (2026-12-17) was a chunk with 17 ender chests, 0 chests and 0 shulkers: someone
dropping ender chests, not a base.

This repository is the model that decides instead: **given every block and entity the client
can see in a chunk, is it a base?** It is asked about a chunk only after a cheap pre-filter
says there is something there. The user asked for **Mojo** as the language "if it fits".

## Where it stands

| Stage | State |
| --- | --- |
| 1. Repository, formats, features, untrained model, trainer | **done** (2026-12-17); 23 checks pass |
| 2. The client writes dumps (`schema/dump-v1.md`) | **done** (2026-12-17), client `ChunkRecorder.kt`; seen in the client's testbed |
| 3. Labelling real chunks | **in game**, the user's choice: `;auto base-hunt label base\|junk [here \| x z]`. Tooling done; no real labels yet |
| 4. Training | trial models on the prototype dataset, v2 labelled by the user's rule (below); real data still needs stage 3 |
| 5. The client runs the model and reports only bases | **done** (2026-12-17), client `BaseModel.kt` with `models/prop-v2.pbhm` bundled; seen in the client's testbed (stash 80 %, spam and lone shulkers 0 %) |

`models/untrained.pbhm` is random weights (`init`, seed 7). **Do not call it a model of
anything.** The trainer has only ever seen `phobos_ml/synthetic.py` data, which is easy by
construction. A perfect score there shows the code learns; it says nothing about 5b5t.

## Design, and why

- **Python for data, Mojo for the network, Kotlin for inference.**
  - **Mojo** fits the numeric core: forward pass, backpropagation, Adam, early stopping.
  - **Python** does the JSON and feature work. JSON in Mojo is not worth it, and Python is
    the readable reference the Kotlin port copies.
  - **Kotlin, for running the model in the client.** The client is Java 8 / Forge 1.12.2
    and cannot load Mojo. So the client gets a plain binary model file (`.pbhm`) and does
    the forward pass itself. It is a 71 -> 64 -> 32 -> 1 MLP: about 6.7k multiply-adds,
    nothing to optimise.
- **Hand-made features, not raw voxels.** A chunk is 65,536 cells; there will be hundreds of
  labelled chunks, not millions. 71 features (counts, ratios, heights, storage layout) carry
  the signal that separates a stash from spam:
  - whether storage blocks touch (`storage.adjacent_ratio`);
  - the largest connected group of storage blocks;
  - the share of storage that is ender chests;
  - whether the storage is underground;
  - how much of the chunk is player-made.

  A 3D CNN over voxels is a later option, only if the data outgrows the features.
- **The features are a contract.** The client must compute the identical vector.
  - `SCHEMA_VERSION` in `phobos_ml/features.py` and `comptime SCHEMA_VERSION` in
    `model/main.mojo` must agree; a test checks that.
  - Any change to a feature bumps it.
  - `data/fixtures/chunks-v1.jsonl` and `expected-v1.jsonl` are the vectors the Kotlin
    port must reproduce exactly.
- **Two forward passes, checked against each other.**
  - `model/mlp.mojo` and `phobos_ml/model_ref.py` agree to under 1e-5 on an untrained and
    a trained model.
  - The Kotlin port gets the same check, against `model_ref.py`.
- **Threshold in the model file.** Chosen on the validation split: best F1, ties to higher
  precision, then nearest 0.5. Reported quality is on a test split the trainer never used.

## Mojo 1.3.0 facts (installed from PyPI, `pip install mojo==1.3.0`)

Mojo changes fast and most examples online are older. What is true for 1.3.0, found by
compiling:

- **`fn` is removed**: compile error "'fn' has been removed; use 'def' instead".
  `def` no longer raises by default: write `def f() raises:` where anything inside raises
  (`open`, `Int(String)`, `atof`).
- Constants are `comptime NAME = value`. `Float64.MAX` is deprecated, use `Float64.max`.
- Imports from the standard library are `from std.math import exp`, `from std.random import
  seed, randn_float64, random_ui64`, `from std.sys import argv`, `from std.memory import bitcast`.
- `List[Float32](length=n, fill=0.0)`, `List[Int](capacity=n)`, `.copy()` for an explicit
  copy, `^` to move (`return x^`).
- Bit casts: `bitcast[DType.uint32](f32)` and back. Files: `open(p, "r").read_bytes()` gives
  `List[UInt8]`, `open(p, "w").write_bytes(list)`.
- Sibling modules: build with `-I model` (`mojo build -I model model/main.mojo -o
  build/phobos-model`), then `from mlp import MLP` works.
- Harmless noise on every run: "Failed to initialize Crashpad", and a refused connection to
  `telemetry.modular.com` in a sandbox. `whl.modular.com` / `conda.modular.com` are not
  needed: the PyPI wheel holds the whole toolchain.
- Gradient check: use a finite-difference step of 1e-3 in float32. 1e-2 crosses ReLU kinks
  and reported 0.05 against a correct backward pass.

## Rules for working here

- **Do not predict quality.** A number for a model is a test-split number from real labelled
  data, stated with how many chunks it came from. Synthetic results are never quoted as model
  quality.
- **Verify with the tooling**: `scripts/check.sh` before every commit (with
  `MOJO=/path/to/mojo` if it is not on PATH).
- **A feature change is a schema change.** Bump the version, regenerate
  `schema/features-v<n>.json` (`python3 -m phobos_ml schema -o ...`) and the fixture
  expectations (`python3 -m phobos_ml vector data/fixtures/chunks-v1.jsonl >
  data/fixtures/expected-v1.jsonl`), and only then retrain.
- **`models/untrained.pbhm` must stay what `init` makes**; a test compares bytes.
- **Never commit a Discord webhook URL, a password or a token.** And keep collected dumps
  out of git unless the user asks (`data/raw/` is ignored): they are coordinates of other
  players' bases.
- Work on `main`, as in the client repo.

## The client's files

`phobos/basehunter/chunks.jsonl` and `labels.jsonl` (format in `schema/dump-v1.md`). The
user asked (2026-12-17) that they **must not grow forever on the laptop**. The client
deletes unlabelled dumps after Keep Days (7) and holds the file under Max MB (50). It
never deletes a labelled chunk. `build` joins the two files.

Pre-filter: Save Min Storage, 3 storage blocks (shulker, chest, trapped, ender; each half of
a double chest counts), outside the skip square unless Save Inside Skip.

## The prototype dataset (2026-12-17)

The user decided, after talking it over with a contact (quicoys), to have Claude make the
training data from written definitions rather than label chunks by hand first ("make a
prop data set for me and ill have a look at it"). **Do not change the Phobos client for
now** (user, 2026-12-17): the work stays in this repository until there is something to
use.

- `phobos_ml/prop.py`: 15 archetypes, 8 bases (stash wall, chest room, shulker pile,
  living base, farm base, messy stash, bedrock stash, nether stash) and 7 not (ender chest
  spam, spawn litter, shulker litter, desert temple, dungeons, stronghold, nether highway).
  Each is a written rule (`Archetype.rule`) and a builder that places blocks into a
  natural-terrain chunk. Each chunk is rebuilt until it passes the client's pre-filter
  (3 storage blocks), and every dump carries `archetype` and `note`.
- `python3 -m phobos_ml prop -n 6000 --seed 1 -o data/prop-v1.jsonl` makes it (not
  committed: it regenerates exactly from the seed).
- `python3 -m phobos_ml review -o review/prop-v1.html --model models/prop-v1.pbhm
  --train-log <trainer output>` draws three examples per archetype (top and side views),
  shows each rule, and scores the old fixed-threshold rule and the trial model per
  archetype on 3000 fresh chunks (seed 2).
- `models/prop-v1.pbhm` is the trial model on that data. **It scored 100 % on every
  archetype, which says the archetypes do not overlap, not that the model is good.**
  The value is in the review: whether the rules match 5b5t. The old rule was right on
  only 3 % of living bases, 0 % of farms, 33 % of ender chest spam and 52 % of shulker
  litter.
- The user's answers to v1 (2026-12-17), which v2 is built on: empty or looted stashes
  still count; "spam placing a certain shulker or ender chest or chest isnt a base. The
  combination and the placement make it a potential base"; lone shulkers are not a base,
  there are many near the highway axes, and the Base Hunter will later skip anything
  within 5000 blocks of the axes; "every base should be logged but we need to make sure
  that its really a base"; uncommon placed blocks (obsidian in an ordinary Overworld
  chunk) are a strong sign, and "if a uncommon block occurs in a chunk with a stash like
  placement of chest and some shulkers then thats a 90% case. If just one of these things
  are given then the likelihood of a base is much lower".

### v2: labels from a rule (2026-12-17)

- `phobos_ml/rule.py` turns those answers into three signals read off the dump itself -
  placement (P), combination (M), uncommon blocks for the dimension (U) - and a chance of a
  base: all three 90 %, placement and one other 72 %, a neat row alone 70 %, M+U without
  placement 25 %, one 5 %, none 1 % (the user's "stricter overall" numbers; first version
  was 92/75/75/35/12/3). `REPORT_AT` = 0.65 (was 0.7; lowered by the user so the model has room around the 0.70-0.72 labels). **Two signals are reported** (user, 2026-12-17,
  answering the v2 page). Placement is required for that, and ender chests never count
  towards placement - proposed by Claude, confirmed by the user ("keep both limits"), measured: any two signals would report 54 % of
  spawn litter (M+U) and 23 % of obsidian builds, and P+U would report 16 % of ender chest
  spam. With both, every junk scene is at 0 % and the base scenes at 59-100 %.
- **A neat row of one kind is a stash** (user, 2026-12-17): `NEAT_ROW` = 6 chests or
  shulkers in one straight line on one level, gaps of at most one block, counts as
  placement and on its own is reported ("a neat row, nothing else", exactly at the threshold). `signals`
  gets " row" appended. Measured: chest rooms 70 -> 94 % reported, stash walls 93 -> 97 %,
  every junk scene still 0 % (ender chests are not in rows either). The constants are at the top of the file and the review page reads
  them, so a change shows up there.
- `prop.py` scenes are now only scenes (`Archetype.typical` is what was meant; `unsure` for
  the two written to sit between). `to_dump` writes `signals` ("PMU", "P-U", ...),
  `label_p` and `label`. Four scenes added: plain cluster (P+M), ender row (P), obsidian
  build (U), bare shulker wall (P+U). 15 % of Overworld chunks get 1-12 natural obsidian.
  Every chunk is at least 5000 blocks from both axes **and both diagonals** (user:
  "diagonals too"; `prop.near_highway`, straight-line distance to the line, so
  `||x| - |z|| / sqrt 2` for a diagonal). The Base Hunter should skip the same area when
  the client is unfrozen.
- Soft labels: `features.label_of` returns `label_p` when present; `build` drops
  `label_p` when an in-game label is joined onto a dump. The Mojo loss is BCE on a
  probability; `POSITIVE_AT` = 0.65 (equal to `REPORT_AT`) decides what counts as a base for metrics and counts;
  `--threshold` fixes the threshold. **Train soft labels with `--pos-weight 1`**: the
  automatic weight (about 5 here) multiplies every non-zero label's positive term and
  pushes all chances up.
- `models/prop-v2.pbhm`: test precision 0.98, recall 0.89, F1 0.93 at 0.65 (recall was 0.60 at 0.7 with the stricter numbers; the diagonal skip changed the random draws, so expect a few points either way between runs). The misses are
  mostly two-signal chunks, labelled 0.75, that the model puts just under 0.7: the label
  sits close to the cut. With the stricter numbers two signals are 0.72 and a neat row
  exactly 0.70, so a well-calibrated model lands on either side of 0.7 for those chunks:
  the rule reports the same chunks as before, the model finds far fewer. Lowering the
  report threshold to 0.65 (done, the user's choice) fixes that without changing which
  chunks the rule calls a base. Not 100 % like
  v1, because the labels now sit on sharp edges (16 obsidian, groups of 4 and 6) that the
  71 features only approximate - in particular there is no feature for the one-gap
  "loose group". Adding the signals as features would be a schema change, which needs
  the client, which is frozen.
- **A model trained on rule-made labels learns the rule.** It cannot be better than the
  rule. Real labelled chunks are what can move it past it.
- **Underground cobblestone and stone bricks count as uncommon** (user, 2026-12-17):
  `U_ROOM` = 20 of them, Overworld, when most chests and shulkers are more than 1 below
  the heightmap and the chunk has none of `NATURAL_ROOM_SIGNS` (mossy cobblestone,
  spawner, cobweb, end portal frame, monster egg, iron bars). The dump has counts, not
  positions, for ordinary blocks, so "underground" is read from the storage. Measured:
  stash walls 97 -> 99 %, chest rooms 94 -> 98 %, junk still 0 %.
- **The client runs `prop-v2.pbhm`** (stage 5). Its port is held to this code by the
  client's `baseModelCheck`, on a file this repository writes:
  `python3 -m phobos_ml parity --model models/prop-v2.pbhm -o <client>/client/src/bench/resources/basehunter/parity.jsonl`.
  **Changing `features.py` or the bundled model means regenerating that file and
  updating the client's copy of the model**, or the client's build fails. A model file
  at `phobos/basehunter/model.pbhm` in the game directory overrides the bundled one
  without a new jar - as long as it is feature schema 1.
- Every question on the v2 page is answered. Next: real chunks labelled in game, to check
  the rule against 5b5t; the client stays frozen until the user says otherwise.

## Open questions for the user

- **Bases spanning chunk borders.** The model looks at one chunk, as the scanner does. A
  3x3 neighbourhood would catch split stashes; it is a schema change, so decide before
  collecting.
