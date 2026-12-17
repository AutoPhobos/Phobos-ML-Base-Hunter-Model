"""Made-up chunk dumps, for testing the pipeline only.

Nothing trained on these means anything about real bases. They exist so the
trainer can be shown to learn *something* before any real data exists: a stash
of clustered shulkers and chests in a built-up chunk against a few scattered
ender chests in otherwise natural terrain - the case that started this project
("17 ender chests, 0 chests, 0 shulkers"). Every dump is marked
``"synthetic": true`` and the feature builder refuses to mix them with real ones.
"""

from __future__ import annotations

import random

from .features import COLORS


def _terrain(rng: random.Random, dimension: int) -> dict[str, int]:
    if dimension == -1:
        return {"minecraft:netherrack": rng.randint(20000, 40000), "minecraft:lava": rng.randint(0, 3000),
                "minecraft:soul_sand": rng.randint(0, 800), "minecraft:bedrock": 512}
    return {"minecraft:stone": rng.randint(12000, 16000), "minecraft:dirt": rng.randint(300, 900),
            "minecraft:grass": rng.randint(200, 256), "minecraft:water": rng.randint(0, 2000),
            "minecraft:bedrock": 512, "minecraft:coal_ore": rng.randint(20, 120)}


def _base(rng: random.Random, cx: int, cz: int) -> dict:
    dimension = rng.choice([0, 0, 0, -1])
    blocks = _terrain(rng, dimension)
    storage = []
    # A wall of storage: rows on a few y levels, mostly shulkers and double chests.
    y0 = rng.randint(6, 60) if rng.random() < 0.6 else rng.randint(64, 120)
    rows = rng.randint(1, 4)
    length = rng.randint(4, 14)
    x0, z0 = rng.randint(0, 15 - min(length, 15)), rng.randint(0, 12)
    for r in range(rows):
        for i in range(length):
            kind = rng.random()
            if kind < 0.45:
                name = f"minecraft:{rng.choice(COLORS)}_shulker_box"
            elif kind < 0.9:
                name = "minecraft:chest"
            else:
                name = "minecraft:ender_chest"
            storage.append([name, min(15, x0 + i), y0 + r, z0])
    for name, _, _, _ in storage:
        key = "minecraft:white_shulker_box" if name.endswith("shulker_box") else name
        blocks[key] = blocks.get(key, 0) + 1
    for name, lo, hi in (("obsidian", 20, 600), ("glowstone", 0, 40), ("torch", 0, 30),
                         ("crafting_table", 0, 3), ("enchanting_table", 0, 2), ("bookshelf", 0, 15),
                         ("anvil", 0, 2), ("bed", 0, 4), ("glass", 0, 80)):
        n = rng.randint(lo, hi)
        if n:
            blocks["minecraft:" + name] = blocks.get("minecraft:" + name, 0) + n
    entities = [["minecraft:item_frame", rng.random() * 16, y0 + 1.0, z0 + 0.5] for _ in range(rng.randint(0, 6))]
    entities += [["minecraft:item", rng.random() * 16, y0, z0] for _ in range(rng.randint(0, 10))]
    return _dump(rng, cx, cz, dimension, blocks, storage, entities, "base")


def _spam(rng: random.Random, cx: int, cz: int) -> dict:
    dimension = rng.choice([0, 0, -1])
    blocks = _terrain(rng, dimension)
    storage = []
    n = rng.randint(5, 25)
    for _ in range(n):
        # Scattered on the surface, the way people drop ender chests near spawn.
        storage.append(["minecraft:ender_chest", rng.randint(0, 15), rng.randint(62, 75), rng.randint(0, 15)])
    if rng.random() < 0.3:
        for _ in range(rng.randint(1, 3)):
            storage.append(["minecraft:chest", rng.randint(0, 15), rng.randint(62, 75), rng.randint(0, 15)])
    seen = {}
    for name, x, y, z in storage:
        seen[(x, y, z)] = name
    storage = [[name, x, y, z] for (x, y, z), name in seen.items()]
    for name, *_ in storage:
        blocks[name] = blocks.get(name, 0) + 1
    if rng.random() < 0.5:
        blocks["minecraft:obsidian"] = rng.randint(0, 40)
    return _dump(rng, cx, cz, dimension, blocks, storage, [], "not_base")


def _dump(rng, cx, cz, dimension, blocks, storage, entities, label) -> dict:
    return {
        "format": 1,
        "synthetic": True,
        "server": "synthetic",
        "dimension": dimension,
        "chunk": [cx, cz],
        "seenAt": 0,
        "blocks": blocks,
        "storage": storage,
        "entities": entities,
        "heightmap": [rng.randint(63, 70) for _ in range(256)],
        "label": label,
    }


def generate(n: int, seed: int = 1, base_fraction: float = 0.3) -> list[dict]:
    rng = random.Random(seed)
    dumps = []
    for _ in range(n):
        cx, cz = rng.randint(-60000, 60000), rng.randint(-60000, 60000)
        dumps.append(_base(rng, cx, cz) if rng.random() < base_fraction else _spam(rng, cx, cz))
    return dumps
