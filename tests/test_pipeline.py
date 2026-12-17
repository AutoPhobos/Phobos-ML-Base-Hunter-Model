"""Checks for the whole pipeline. ``python3 -m unittest discover -s tests`` (scripts/check.sh runs it).

The Mojo tests need the built binary (``build/phobos-model``, or ``$PHOBOS_MODEL_BIN``)
and are skipped without it.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import tempfile
import unittest

from phobos_ml import features, formats, model_ref, rule, synthetic

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIXTURES = os.path.join(ROOT, "data", "fixtures")
BIN = os.environ.get("PHOBOS_MODEL_BIN", os.path.join(ROOT, "build", "phobos-model"))


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def run_bin(*args):
    result = subprocess.run([BIN, *args], capture_output=True, text=True, cwd=ROOT)
    if result.returncode != 0:
        raise AssertionError(f"{' '.join(args)} failed:\n{result.stdout}\n{result.stderr}")
    return result.stdout


class Features(unittest.TestCase):
    def test_names_are_unique_and_counted(self):
        self.assertEqual(len(set(features.FEATURE_NAMES)), features.N_FEATURES)

    def test_schema_file_is_current(self):
        with open(os.path.join(ROOT, "schema", "features-v1.json"), encoding="utf-8") as f:
            doc = json.load(f)
        self.assertEqual(doc["schema"], features.SCHEMA_VERSION)
        self.assertEqual([e["name"] for e in doc["features"]], features.FEATURE_NAMES,
                         "schema/features-v1.json is stale: python -m phobos_ml schema")

    def test_fixtures_give_the_recorded_vectors(self):
        # These vectors are what the client's Kotlin port must reproduce. A change here is a schema change.
        dumps = load_jsonl(os.path.join(FIXTURES, "chunks-v1.jsonl"))
        expected = load_jsonl(os.path.join(FIXTURES, "expected-v1.jsonl"))
        self.assertEqual(len(dumps), len(expected))
        for dump, want in zip(dumps, expected):
            got = features.extract(dump)
            self.assertEqual(len(got), features.N_FEATURES)
            for name, a, b in zip(features.FEATURE_NAMES, got, want["features"]):
                self.assertAlmostEqual(a, b, places=9, msg=f"chunk {dump['chunk']} {name}")

    def test_spam_and_stash_differ_where_it_matters(self):
        spam, stash, _ = (features.extract(d) for d in load_jsonl(os.path.join(FIXTURES, "chunks-v1.jsonl")))
        i = features.FEATURE_NAMES.index
        self.assertEqual(spam[i("storage.ender_ratio")], 1.0)
        self.assertEqual(spam[i("storage.adjacent_ratio")], 0.0)
        self.assertEqual(stash[i("storage.adjacent_ratio")], 1.0)
        self.assertEqual(stash[i("storage.largest_cluster_ratio")], 1.0)
        self.assertEqual(stash[i("storage.underground_ratio")], 1.0)
        self.assertEqual(stash[i("entities.item_frames")], features._log1p(2))  # the player is not counted

    def test_empty_chunk_is_all_zero_storage(self):
        empty = features.extract(load_jsonl(os.path.join(FIXTURES, "chunks-v1.jsonl"))[2])
        for name, v in zip(features.FEATURE_NAMES, empty):
            if name.startswith("storage."):
                self.assertEqual(v, 0.0, name)

    def test_unknown_format_is_refused(self):
        with self.assertRaises(ValueError):
            features.extract({"format": 2, "chunk": [0, 0]})


class ClientFiles(unittest.TestCase):
    """The client writes chunks.jsonl and labels.jsonl separately; build joins them."""

    def test_labels_join_newest_dump_and_newest_label(self):
        from phobos_ml.__main__ import collect
        spam = load_jsonl(os.path.join(FIXTURES, "chunks-v1.jsonl"))[0]
        old = dict(spam, label=None, seenAt=1, server="5b5t.org")
        new = dict(spam, label=None, seenAt=2, server="5b5t.org", note="newer")
        other = dict(spam, label=None, seenAt=5, server="5b5t.org", chunk=[9, 9])
        of = {"server": "5b5t.org", "dimension": 0, "chunk": spam["chunk"]}
        records = [
            {"format": 1, "labelOf": of, "label": "base", "at": 1},
            {"format": 1, "labelOf": of, "label": "not_base", "at": 2},  # changed mind: the newest wins
            {"format": 1, "labelOf": {**of, "chunk": [9, 9]}, "label": "base", "at": 3},
            {"format": 1, "labelOf": {**of, "chunk": [9, 9]}, "label": None, "at": 4},  # taken back
        ]
        with tempfile.TemporaryDirectory() as tmp:
            chunks, labels = os.path.join(tmp, "chunks.jsonl"), os.path.join(tmp, "labels.jsonl")
            with open(chunks, "w") as f:
                for d in (new, other, old):
                    f.write(json.dumps(d) + "\n")
            with open(labels, "w") as f:
                for r in records:
                    f.write(json.dumps(r) + "\n")
            dumps, n = collect([chunks, labels])
        self.assertEqual(n, 4)
        by_chunk = {tuple(d["chunk"]): d for d in dumps}
        self.assertEqual(len(dumps), 2)
        self.assertEqual(by_chunk[tuple(spam["chunk"])]["note"], "newer")
        self.assertEqual(by_chunk[tuple(spam["chunk"])]["label"], "not_base")
        self.assertIsNone(by_chunk[(9, 9)]["label"])


class Prototype(unittest.TestCase):
    def test_every_archetype_builds_valid_prefiltered_chunks(self):
        from phobos_ml import prop
        import random
        rng = random.Random(4)
        for arch in prop.ARCHETYPES:
            for _ in range(15):
                dump = prop.build_one(arch, rng)
                self.assertGreaterEqual(len(dump["storage"]), prop.PRE_FILTER, arch.name)
                sig = rule.signals(dump)
                self.assertEqual(dump["signals"], sig.short())
                self.assertEqual(dump["label_p"], sig.probability)
                self.assertEqual(dump["label"], "base" if sig.probability >= rule.REPORT_AT else "not_base")
                self.assertEqual(features.label_of(dump), sig.probability)
                self.assertEqual(len(features.extract(dump)), features.N_FEATURES)
                self.assertTrue(all(v > 0 for v in dump["blocks"].values()), arch.name)
                cx, cz = dump["chunk"]
                self.assertTrue(max(abs(cx * 16), abs(cz * 16)) >= 30000, "outside the spawn square")
                self.assertFalse(prop.near_highway(cx * 16 + 8, cz * 16 + 8), "away from the axes and diagonals")

    def test_the_highway_skip_covers_axes_and_diagonals(self):
        from phobos_ml import prop
        self.assertTrue(prop.near_highway(100000, 4999))        # an axis
        self.assertTrue(prop.near_highway(-60000, -63000))      # a diagonal, 2121 blocks off it
        self.assertTrue(prop.near_highway(60000, -66000))       # the other diagonal, 4243 off
        self.assertFalse(prop.near_highway(60000, -68000))      # 5657 off
        self.assertFalse(prop.near_highway(40000, 90000))

    def test_the_old_rule_reads_the_users_example_as_a_report(self):
        from phobos_ml import prop
        spam = load_jsonl(os.path.join(FIXTURES, "chunks-v1.jsonl"))[0]  # 17 ender chests
        self.assertTrue(prop.old_rule(spam))


def _dump(storage, blocks=None, dimension=0):
    return {"format": 1, "dimension": dimension, "chunk": [5000, 5000], "storage": storage,
            "blocks": blocks or {"minecraft:stone": 9000}, "entities": [], "heightmap": [64] * 256}


class Rule(unittest.TestCase):
    """The user's answers of 2026-12-17, one test each."""

    def test_all_three_is_the_ninety_percent_case(self):
        stash = [["minecraft:chest", x, 20, 4] for x in range(4)] + [["minecraft:red_shulker_box", x, 20, 5] for x in range(3)]
        sig = rule.signals(_dump(stash, {"minecraft:stone": 9000, "minecraft:obsidian": 40}))
        self.assertEqual(sig.short(), "PMU")
        self.assertGreaterEqual(sig.probability, 0.9)
        self.assertGreaterEqual(sig.probability, rule.REPORT_AT)

    def test_spam_of_one_kind_is_not_a_combination(self):
        spam = [["minecraft:ender_chest", x, 64, x] for x in range(16)] + [["minecraft:chest", 0, 64, 15]]
        sig = rule.signals(_dump(spam))
        self.assertFalse(sig.combination)
        self.assertLess(sig.probability, rule.REPORT_AT)

    def test_lone_shulkers_are_nothing(self):
        lone = [["minecraft:blue_shulker_box", x, 64, z] for x, z in ((0, 0), (8, 3), (15, 15), (3, 12))]
        self.assertEqual(rule.signals(_dump(lone)).count, 0)

    def test_a_little_natural_obsidian_is_not_uncommon(self):
        self.assertFalse(rule.signals(_dump([], {"minecraft:obsidian": 12})).uncommon)
        self.assertTrue(rule.signals(_dump([], {"minecraft:obsidian": 16})).uncommon)

    def test_uncommon_depends_on_the_dimension(self):
        self.assertFalse(rule.signals(_dump([], {"minecraft:stone": 9000, "minecraft:cobblestone": 30}, 0)).uncommon)  # dungeons
        self.assertTrue(rule.signals(_dump([], {"minecraft:netherrack": 9000, "minecraft:cobblestone": 30}, -1)).uncommon)
        self.assertFalse(rule.signals(_dump([], {"minecraft:netherrack": 9000}, -1)).uncommon)
        self.assertTrue(rule.signals(_dump([], {"minecraft:netherrack": 4}, 0)).uncommon)

    def test_one_signal_alone_is_unlikely(self):
        scattered = [["minecraft:chest", 0, 64, 0], ["minecraft:chest", 15, 64, 15],
                     ["minecraft:pink_shulker_box", 0, 64, 15], ["minecraft:pink_shulker_box", 15, 64, 0]]
        sig = rule.signals(_dump(scattered))
        self.assertEqual(sig.short(), "-M-")
        self.assertLessEqual(sig.probability, 0.15)

    def test_two_signals_are_reported_when_one_is_placement(self):
        wall = [["minecraft:chest", x, 20, z] for x in (0, 1) for z in (4, 5)]  # a 2x2 block, not a row
        obsidian = {"minecraft:stone": 9000, "minecraft:obsidian": 40}
        self.assertEqual(rule.signals(_dump(wall, obsidian)).short(), "P-U")
        self.assertGreaterEqual(rule.signals(_dump(wall, obsidian)).probability, rule.REPORT_AT)
        litter = [["minecraft:chest", 0, 64, 0], ["minecraft:chest", 15, 64, 15],
                  ["minecraft:pink_shulker_box", 0, 64, 15], ["minecraft:pink_shulker_box", 15, 64, 0]]
        self.assertEqual(rule.signals(_dump(litter, obsidian)).short(), "-MU")
        self.assertLess(rule.signals(_dump(litter, obsidian)).probability, rule.REPORT_AT)

    def test_a_neat_row_of_one_kind_is_reported(self):
        # Double chests along x with a one-block gap between pairs, nothing else in the chunk.
        row = [["minecraft:chest", x, 30, 4] for x in (0, 1, 3, 4, 6, 7)]
        sig = rule.signals(_dump(row))
        self.assertTrue(sig.neat)
        self.assertEqual(sig.short(), "P-- row")
        self.assertGreaterEqual(sig.probability, rule.REPORT_AT)
        short = rule.signals(_dump(row[:4]))  # two double chests: placement, but not a neat row
        self.assertFalse(short.neat)
        self.assertLess(short.probability, rule.REPORT_AT)

    def test_cobblestone_counts_underground_but_not_in_a_dungeon(self):
        stash = [["minecraft:chest", x, 20, 4] for x in (0, 1)]  # dug in: the heightmap is 64
        room = {"minecraft:stone": 9000, "minecraft:cobblestone": 60}
        self.assertTrue(rule.signals(_dump(stash, room)).uncommon)
        self.assertFalse(rule.signals(_dump(stash, dict(room, **{"minecraft:mossy_cobblestone": 20}))).uncommon)
        surface = [["minecraft:chest", x, 64, 4] for x in (0, 1)]
        self.assertFalse(rule.signals(_dump(surface, room)).uncommon)  # a village's cobblestone

    def test_ender_chests_are_never_placement(self):
        wall = [["minecraft:ender_chest", x, 64, 3] for x in range(12)]
        sig = rule.signals(_dump(wall, {"minecraft:stone": 9000, "minecraft:obsidian": 40}))
        self.assertFalse(sig.placement)
        self.assertLess(sig.probability, rule.REPORT_AT)

    def test_the_target_is_the_probability_when_there_is_one(self):
        self.assertEqual(features.label_of({"label": "not_base", "label_p": 0.6}), 0.6)
        self.assertEqual(features.label_of({"label": "base"}), 1.0)
        self.assertIsNone(features.label_of({"label": None}))


class Formats(unittest.TestCase):
    def test_dataset_round_trip(self):
        rows = [features.extract(d) for d in synthetic.generate(20, seed=5)]
        labels = [float(i % 2) for i in range(20)]
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "d.pbhd")
            formats.write_dataset(path, features.SCHEMA_VERSION, rows, labels)
            schema, rows2, labels2 = formats.read_dataset(path)
        self.assertEqual(schema, features.SCHEMA_VERSION)
        self.assertEqual(labels2, labels)
        for a, b in zip(rows, rows2):
            for x, y in zip(a, b):
                self.assertAlmostEqual(x, y, places=5)

    def test_shipped_untrained_model_reads(self):
        model = formats.read_model(os.path.join(ROOT, "models", "untrained.pbhm"))
        self.assertEqual(model.schema, features.SCHEMA_VERSION)
        self.assertEqual(model.sizes[0], features.N_FEATURES)
        self.assertEqual(model.sizes[-1], 1)
        self.assertEqual(model.threshold, 0.5)
        self.assertEqual(model.mean, [0.0] * features.N_FEATURES)
        self.assertEqual(model.std, [1.0] * features.N_FEATURES)

    def test_mojo_constants_match_python(self):
        with open(os.path.join(ROOT, "model", "main.mojo"), encoding="utf-8") as f:
            src = f.read()
        self.assertEqual(int(re.search(r"comptime SCHEMA_VERSION = (\d+)", src).group(1)), features.SCHEMA_VERSION)
        self.assertEqual(int(re.search(r"comptime N_FEATURES = (\d+)", src).group(1)), features.N_FEATURES)


@unittest.skipUnless(os.path.exists(BIN), f"no Mojo binary at {BIN}: scripts/check.sh builds it")
class Mojo(unittest.TestCase):
    def test_gradcheck(self):
        self.assertIn("gradcheck passed", run_bin("gradcheck"))

    def test_init_is_reproducible_and_matches_the_shipped_model(self):
        with tempfile.TemporaryDirectory() as tmp:
            a, b = os.path.join(tmp, "a.pbhm"), os.path.join(tmp, "b.pbhm")
            run_bin("init", "-o", a)
            run_bin("init", "-o", b, "--seed", "8")
            with open(a, "rb") as f:
                fresh = f.read()
            with open(os.path.join(ROOT, "models", "untrained.pbhm"), "rb") as f:
                shipped = f.read()
            with open(b, "rb") as f:
                other = f.read()
        self.assertEqual(fresh, shipped, "models/untrained.pbhm is not what `init` makes: rebuild it")
        self.assertNotEqual(fresh, other)

    def test_mojo_and_python_agree(self):
        dumps = synthetic.generate(200, seed=9)
        rows = [features.extract(d) for d in dumps]
        labels = [features.label_of(d) for d in dumps]
        with tempfile.TemporaryDirectory() as tmp:
            data, probs, trained = (os.path.join(tmp, n) for n in ("d.pbhd", "p.txt", "t.pbhm"))
            formats.write_dataset(data, features.SCHEMA_VERSION, rows, labels)
            # Once on the untrained model, once on a trained one (non-trivial mean/std and threshold).
            for model_path in (os.path.join(ROOT, "models", "untrained.pbhm"), trained):
                if model_path == trained:
                    run_bin("train", data, "-o", trained, "--epochs", "5")
                run_bin("predict", model_path, data, "--out", probs)
                with open(probs) as f:
                    mojo = [float(line) for line in f]
                model = formats.read_model(model_path)
                worst = max(abs(model_ref.probability(model, x) - p) for x, p in zip(rows, mojo))
                self.assertLess(worst, 1e-5, model_path)

    def test_training_learns_the_synthetic_task(self):
        # Synthetic data is easy by construction; this shows the trainer works, not that a model is good.
        dumps = synthetic.generate(1500, seed=2)
        with tempfile.TemporaryDirectory() as tmp:
            data, trained = os.path.join(tmp, "d.pbhd"), os.path.join(tmp, "t.pbhm")
            formats.write_dataset(data, features.SCHEMA_VERSION, [features.extract(d) for d in dumps],
                                  [features.label_of(d) for d in dumps])
            out = run_bin("train", data, "-o", trained, "--epochs", "30")
            model = formats.read_model(trained)
        f1 = float(re.search(r"test \(never trained or tuned on\):.*F1 ([0-9.e-]+)", out).group(1))
        self.assertGreater(f1, 0.95, out)
        spam, stash, _ = (features.extract(d) for d in load_jsonl(os.path.join(FIXTURES, "chunks-v1.jsonl")))
        self.assertLess(model_ref.probability(model, spam), model.threshold)
        self.assertGreaterEqual(model_ref.probability(model, stash), model.threshold)


if __name__ == "__main__":
    unittest.main()
