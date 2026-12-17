"""The prototype dataset: chunks built from written definitions of what a base is and what is not.

There is no real labelled data yet, so this builds chunks block by block from a
catalogue of **archetypes**, each one a written rule (``ARCHETYPES``; drawn for review by
``python -m phobos_ml review``, committed as ``review/prop-v2.html``). Every dump carries its archetype, so a reviewer can
check the definitions and the drawings before anything is trained on them, and a
trained model can be scored per archetype.

**v2:** an archetype is only a scene. The label comes from ``rule.signals`` - placement,
combination, uncommon blocks - computed from the finished dump, so every label is something the
model can see, and two chunks that look the same always get the same label. ``label_p`` is the
probability of a base; ``label`` is "base" at ``rule.REPORT_AT`` or above.

These are guesses about 5b5t, written down so they can be corrected. They are not
observations. Treat a model trained on them as a first draft that real labelled
chunks will replace.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Callable

from . import rule
from .features import COLORS

AIR = "minecraft:air"


def plural(n: int, word: str) -> str:
    return f"{n} {word}" if n == 1 else f"{n} {word}s"


def mc(name: str) -> str:
    return "minecraft:" + name


SHULKERS = [mc(c + "_shulker_box") for c in COLORS]


# ---------------------------------------------------------------- the chunk being built

@dataclass
class Build:
    """A chunk: natural terrain described by counts, plus explicitly placed blocks."""

    rng: random.Random
    dimension: int
    surface: list[int] = field(default_factory=list)  # natural surface height per column, z * 16 + x
    terrain: dict[str, int] = field(default_factory=dict)  # natural block counts
    placed: dict[tuple[int, int, int], str] = field(default_factory=dict)
    entities: list[list] = field(default_factory=list)

    def put(self, x: int, y: int, z: int, name: str) -> None:
        if 0 <= x < 16 and 0 <= z < 16 and 0 <= y < 256:
            self.placed[(x, y, z)] = name

    def put_new(self, spot: Callable[[], tuple[int, int, int]], name: str, tries: int = 60) -> bool:
        """Puts name on the first spot() that is inside the chunk and holds nothing yet."""
        for _ in range(tries):
            x, y, z = spot()
            if 0 <= x < 16 and 0 <= z < 16 and 0 <= y < 256 and self.placed.get((x, y, z), AIR) == AIR:
                self.placed[(x, y, z)] = name
                return True
        return False

    def fill(self, x0, y0, z0, x1, y1, z1, name, hollow=False) -> None:
        for x in range(min(x0, x1), max(x0, x1) + 1):
            for y in range(min(y0, y1), max(y0, y1) + 1):
                for z in range(min(z0, z1), max(z0, z1) + 1):
                    edge = x in (x0, x1) or y in (y0, y1) or z in (z0, z1)
                    if not hollow or edge:
                        self.put(x, y, z, name)

    def ground(self, x: int, z: int) -> int:
        return self.surface[z * 16 + x]

    def entity(self, name: str, x: float, y: float, z: float) -> None:
        self.entities.append([mc(name), round(x, 2), round(y, 2), round(z, 2)])

    def to_dump(self, cx: int, cz: int, archetype: str, typical: str, note: str) -> dict:
        blocks = dict(self.terrain)
        filler = mc("netherrack") if self.dimension == -1 else mc("stone")
        for (x, y, z), name in self.placed.items():
            # A placed block replaces a natural one where the column is solid.
            if y < self.ground(x, z) and blocks.get(filler, 0) > 0:
                blocks[filler] -= 1
            if name != AIR:
                blocks[name] = blocks.get(name, 0) + 1
        heightmap = list(self.surface)
        for (x, y, z), name in self.placed.items():
            if name != AIR and y + 1 > heightmap[z * 16 + x]:
                heightmap[z * 16 + x] = y + 1
        storage = [[name, x, y, z] for (x, y, z), name in sorted(self.placed.items()) if name in STORAGE]
        dump = {
            "format": 1,
            "synthetic": True,
            "server": "prop",
            "dimension": self.dimension,
            "chunk": [cx, cz],
            "seenAt": 0,
            "blocks": {k: v for k, v in blocks.items() if v > 0},
            "storage": storage,
            "entities": self.entities,
            "heightmap": heightmap,
            "archetype": archetype,
            "typical": typical,
            "note": note,
        }
        sig = rule.signals(dump)
        dump["signals"] = sig.short()
        dump["label_p"] = sig.probability
        dump["label"] = "base" if sig.probability >= rule.REPORT_AT else "not_base"
        return dump


STORAGE = set(SHULKERS) | {mc("chest"), mc("trapped_chest"), mc("ender_chest")}


def terrain(rng: random.Random, dimension: int) -> Build:
    b = Build(rng, dimension)
    if dimension == -1:
        b.surface = [128] * 256  # the Nether's bedrock roof
        solid = rng.randint(14000, 24000)
        b.terrain = {mc("netherrack"): solid, mc("bedrock"): rng.randint(700, 900),
                     mc("lava"): rng.randint(0, 3500), mc("soul_sand"): rng.randint(0, 900),
                     mc("gravel"): rng.randint(0, 400), mc("quartz_ore"): rng.randint(20, 160),
                     mc("glowstone"): rng.randint(0, 60), mc("magma"): rng.randint(0, 80)}
        return b
    base = rng.randint(62, 74)
    slope_x, slope_z = rng.uniform(-0.4, 0.4), rng.uniform(-0.4, 0.4)
    b.surface = [max(55, min(95, int(base + slope_x * (x - 8) + slope_z * (z - 8) + rng.choice((0, 0, 0, 1, -1)))))
                 for z in range(16) for x in range(16)]
    columns = sum(b.surface)
    b.terrain = {mc("stone"): columns - 256 * 4 - rng.randint(200, 1500), mc("dirt"): 256 * 3, mc("grass"): 256,
                 mc("bedrock"): rng.randint(500, 700), mc("gravel"): rng.randint(50, 400),
                 mc("coal_ore"): rng.randint(40, 140), mc("iron_ore"): rng.randint(20, 90)}
    if rng.random() < 0.3:
        b.terrain[mc("water")] = rng.randint(100, 2500)
    if rng.random() < 0.3:
        b.terrain[mc("tallgrass")] = rng.randint(10, 120)
    if rng.random() < 0.2:
        b.terrain[mc("log")] = rng.randint(4, 30)
        b.terrain[mc("leaves")] = rng.randint(30, 200)
    if rng.random() < 0.15:
        # Where cave water ran over a lava pool. A guess at how much; never enough to be a sign alone.
        b.terrain[mc("obsidian")] = rng.randint(1, 12)
    return b


# ---------------------------------------------------------------- pieces used by several archetypes

def double_chest_row(b: Build, x0: int, y: int, z: int, pairs: int, kind_mix: float = 0.0) -> None:
    """Double chests side by side along x. Vanilla will not put a chest next to a double chest of the same
    kind, so players alternate chest and trapped chest, or leave a gap; both are done here."""
    x = x0
    alternate = b.rng.random() < 0.5
    for i in range(pairs):
        if x + 1 > 15:
            return
        kind = mc("trapped_chest") if (alternate and i % 2) or b.rng.random() < kind_mix else mc("chest")
        b.put(x, y, z, kind)
        b.put(x + 1, y, z, kind)
        x += 2 if alternate else 3


def shulker(b: Build) -> str:
    # Players favour a few colours; a stash is often one or two.
    return b.rng.choice(SHULKERS)


def room(b: Build, x0, y0, z0, x1, y1, z1, wall: str) -> None:
    b.fill(x0, y0, z0, x1, y1, z1, wall, hollow=True)
    b.fill(x0 + 1, y0 + 1, z0 + 1, x1 - 1, y1 - 1, z1 - 1, AIR)


def light(b: Build, n: int, y_lo: int, y_hi: int) -> None:
    for _ in range(n):
        b.put(b.rng.randint(0, 15), b.rng.randint(y_lo, y_hi), b.rng.randint(0, 15), b.rng.choice((mc("torch"), mc("glowstone"))))


def depth(b: Build, x: int, z: int, lo: int, hi: int) -> int:
    """A y below the surface of that column, between lo and hi blocks down."""
    return max(6, b.ground(x, z) - b.rng.randint(lo, hi))


# ---------------------------------------------------------------- bases

def stash_wall(b: Build) -> str:
    rows = b.rng.randint(1, 4)
    walls = b.rng.randint(1, 3)
    length = b.rng.randint(5, 14)
    shulker_share = b.rng.uniform(0.3, 1.0)
    x0 = b.rng.randint(0, 15 - length)
    z0 = b.rng.randint(1, 15 - 2 * walls)
    hidden = b.rng.random() < 0.65
    y0 = depth(b, x0, z0, 8, 50) if hidden else b.ground(x0, z0) + 1
    if not hidden or b.rng.random() < 0.6:
        room(b, max(0, x0 - 1), y0 - 1, max(0, z0 - 2), min(15, x0 + length), y0 + rows + 1, min(15, z0 + 2 * walls),
             b.rng.choice((mc("obsidian"), mc("stone"), mc("cobblestone"), mc("stonebrick"))))
    for w in range(walls):
        z = z0 + 2 * w
        for r in range(rows):
            y = y0 + r
            x = x0
            while x < x0 + length:
                if b.rng.random() < shulker_share:
                    b.put(x, y, z, shulker(b))
                    x += 1
                elif x + 1 < x0 + length:
                    double_chest_row(b, x, y, z, 1)
                    x += 3
                else:
                    x += 1
    light(b, b.rng.randint(0, 6), y0, y0 + rows)
    return f"{walls} wall(s), {rows} high, {length} long, {'hidden' if hidden else 'on the surface'}"


def chest_room(b: Build) -> str:
    pairs_per_row = b.rng.randint(2, 5)
    rows = b.rng.randint(2, 6)
    height = b.rng.randint(1, 3)
    hidden = b.rng.random() < 0.6
    y0 = depth(b, 8, 8, 6, 40) if hidden else b.ground(8, 8) + 1
    room(b, 0, y0 - 1, 0, 15, y0 + height + 2, 15, b.rng.choice((mc("obsidian"), mc("stonebrick"), mc("planks"))))
    for r in range(rows):
        z = 2 + r * 2
        if z > 14:
            break
        for h in range(height):
            double_chest_row(b, 2, y0 + h, z, pairs_per_row)
    frames = b.rng.randint(0, 2 * rows)
    for _ in range(frames):
        b.entity("item_frame", b.rng.randint(2, 13) + 0.5, y0 + height + 0.5, b.rng.randint(2, 14) + 0.97)
    for _ in range(b.rng.randint(0, 6)):
        b.put(b.rng.randint(1, 14), y0 + height, b.rng.randint(1, 14), mc("wall_sign"))
    if b.rng.random() < 0.3:
        for x in range(2, 2 + b.rng.randint(2, 6)):
            b.put(x, y0 - 1, 1, mc("hopper"))
    light(b, b.rng.randint(2, 10), y0, y0 + height + 1)
    return f"{rows} rows of {pairs_per_row} double chests, {height} high, {frames} item frames"


def shulker_pile(b: Build) -> str:
    n = b.rng.randint(6, 40)
    cx, cz = b.rng.randint(3, 12), b.rng.randint(3, 12)
    hidden = b.rng.random() < 0.6
    y0 = depth(b, cx, cz, 5, 50) if hidden else b.ground(cx, cz)
    if hidden:
        room(b, cx - 4, y0 - 1, cz - 4, cx + 4, y0 + 4, cz + 4, b.rng.choice((mc("obsidian"), mc("stone"))))
    spot = lambda: (cx + b.rng.randint(-3, 3), y0 + b.rng.choice((0, 0, 0, 1, 1, 2)), cz + b.rng.randint(-3, 3))
    placed = sum(b.put_new(spot, shulker(b)) for _ in range(n))
    ender = sum(b.put_new(lambda: (cx + b.rng.randint(-3, 3), y0, cz + b.rng.choice((-3, 3))), mc("ender_chest"))
                for _ in range(b.rng.randint(0, 3)))
    return f"{plural(placed, 'shulker')} in a heap, {plural(ender, 'ender chest')}, {'hidden' if hidden else 'on the surface'}"


def living_base(b: Build) -> str:
    w, d = b.rng.randint(6, 12), b.rng.randint(6, 12)
    x0, z0 = b.rng.randint(0, 15 - w), b.rng.randint(0, 15 - d)
    hidden = b.rng.random() < 0.35
    y0 = depth(b, x0, z0, 6, 30) if hidden else b.ground(x0, z0)
    wall = b.rng.choice((mc("obsidian"), mc("planks"), mc("stonebrick"), mc("cobblestone"), mc("quartz_block")))
    room(b, x0, y0, z0, x0 + w, y0 + 4, z0 + d, wall)
    if not hidden and b.rng.random() < 0.6:
        for x in range(x0 + 1, x0 + w, 2):
            b.put(x, y0 + 2, z0, b.rng.choice((mc("glass"), mc("glass_pane"), mc("stained_glass"))))
        b.put(x0 + w // 2, y0 + 1, z0 + d, mc("wooden_door"))
        b.put(x0 + w // 2, y0 + 2, z0 + d, mc("wooden_door"))
    inner = [(x, z) for x in range(x0 + 1, x0 + w) for z in range(z0 + 1, z0 + d)]
    b.rng.shuffle(inner)
    stuff = []
    beds = b.rng.randint(1, 3)
    for _ in range(beds):
        x, z = inner.pop()
        b.put(x, y0 + 1, z, mc("bed"))
        b.put(min(x + 1, x0 + w - 1), y0 + 1, z, mc("bed"))
    stuff.append(f"{beds} bed(s)")
    for name, lo, hi in (("crafting_table", 1, 2), ("furnace", 0, 4), ("anvil", 0, 2), ("brewing_stand", 0, 1),
                         ("ender_chest", 1, 3)):
        for _ in range(b.rng.randint(lo, hi)):
            if inner:
                x, z = inner.pop()
                b.put(x, y0 + 1, z, mc(name))
    if b.rng.random() < 0.6 and inner:
        x, z = inner.pop()
        b.put(x, y0 + 1, z, mc("enchanting_table"))
        shelves = b.rng.randint(0, 15)
        for _ in range(shelves):
            b.put(b.rng.choice((x0 + 1, x0 + w - 1)), y0 + b.rng.randint(1, 2), b.rng.randint(z0 + 1, z0 + d - 1), mc("bookshelf"))
        stuff.append("an enchanting setup")
    pairs = b.rng.randint(1, 4)
    double_chest_row(b, x0 + 1, y0 + 1, z0 + 1, pairs)
    singles = b.rng.randint(0, 3)
    for _ in range(singles):
        if inner:
            x, z = inner.pop()
            b.put(x, y0 + 1, z, mc("chest"))
    shulkers = b.rng.randint(0, 4)
    for _ in range(shulkers):
        if inner:
            x, z = inner.pop()
            b.put(x, y0 + 1, z, shulker(b))
    light(b, b.rng.randint(3, 12), y0 + 1, y0 + 3)
    return f"a {w}x{d} house, {', '.join(stuff)}, {pairs} double + {singles} single chests, {shulkers} shulkers"


def farm_base(b: Build) -> str:
    fw, fd = b.rng.randint(5, 14), b.rng.randint(4, 12)
    x0, z0 = b.rng.randint(0, 15 - fw), b.rng.randint(0, 15 - fd)
    y = b.ground(x0, z0) - 1
    crop = b.rng.choice(("wheat", "carrots", "potatoes", "beetroots", "nether_wart", "reeds"))
    for x in range(x0, x0 + fw):
        for z in range(z0, z0 + fd):
            if (x - x0) % 5 == 2 and (z - z0) % 5 == 2:
                b.put(x, y, z, mc("water"))
            else:
                b.put(x, y, z, mc("soul_sand") if crop == "nether_wart" else mc("farmland"))
                b.put(x, y + 1, z, mc(crop))
    hoppers = b.rng.randint(2, 10)
    for i in range(hoppers):
        b.put(min(15, x0 + i), y - 1, z0, mc("hopper"))
    chests = b.rng.randint(1, 4)
    double_chest_row(b, x0, y - 2, z0, chests)
    if b.rng.random() < 0.6:
        for _ in range(b.rng.randint(1, 8)):
            b.entity("villager", b.rng.uniform(0, 16), y + 1, b.rng.uniform(0, 16))
    for _ in range(b.rng.randint(0, 12)):
        b.entity("item", b.rng.uniform(0, 16), y + 1, b.rng.uniform(0, 16))
    b.put(b.rng.randint(0, 15), y + 1, b.rng.randint(0, 15), mc("ender_chest"))
    light(b, b.rng.randint(2, 10), y + 1, y + 2)
    return f"a {fw}x{fd} {crop} farm, {hoppers} hoppers into {chests} double chests"


def messy_stash(b: Build) -> str:
    """The case the model is for: storage in no clear order, but enough of it together, hidden, to be someone's."""
    cx, cz = b.rng.randint(3, 12), b.rng.randint(3, 12)
    hidden = b.rng.random() < 0.75
    y0 = depth(b, cx, cz, 5, 45) if hidden else b.ground(cx, cz) + 1
    if b.rng.random() < 0.5:
        room(b, cx - 4, y0 - 1, cz - 4, cx + 4, y0 + 4, cz + 4, b.rng.choice((mc("obsidian"), mc("cobblestone"), mc("netherrack"))))
    near = lambda: (cx + b.rng.randint(-3, 3), y0 + b.rng.randint(0, 2), cz + b.rng.randint(-3, 3))
    if b.rng.random() < 0.5:
        b.put_new(lambda: (cx, y0, cz), mc("crafting_table"))
    chests = 0
    for _ in range(b.rng.randint(2, 8)):
        x, y, z = near()
        if b.rng.random() < 0.5 and all(b.placed.get(p, AIR) == AIR for p in ((x, y, z), (x + 1, y, z))) and x + 1 < 16:
            b.put(x, y, z, mc("chest"))
            b.put(x + 1, y, z, mc("chest"))
            chests += 1
        elif b.put_new(near, mc("chest")):
            chests += 1
    ender = sum(b.put_new(lambda: (cx + b.rng.randint(-3, 3), y0, cz + b.rng.randint(-3, 3)), mc("ender_chest"))
                for _ in range(b.rng.randint(1, 4)))
    shulkers = sum(b.put_new(near, shulker(b)) for _ in range(b.rng.randint(2, 12)))
    light(b, b.rng.randint(0, 5), y0, y0 + 2)
    return (f"{plural(chests, 'chest')} (single or double) in no order, {plural(ender, 'ender chest')}, "
            f"{plural(shulkers, 'shulker')}, {'hidden' if hidden else 'on the surface'}")


def bedrock_stash(b: Build) -> str:
    n = b.rng.randint(5, 22)
    x0, z0 = b.rng.randint(1, 10), b.rng.randint(1, 10)
    room(b, x0 - 1, 0, z0 - 1, x0 + 5, 6, z0 + 5, mc("obsidian"))
    placed = 0
    for y in range(1, 5):
        for x in range(x0, x0 + 4):
            for z in range(z0, z0 + 4):
                if placed < n and b.rng.random() < 0.6:
                    b.put(x, y, z, shulker(b) if b.rng.random() < 0.8 else mc("ender_chest"))
                    placed += 1
    return f"{placed} boxes packed in a cell at bedrock level"


def nether_stash(b: Build) -> str:
    rows = b.rng.randint(1, 3)
    length = b.rng.randint(5, 14)
    x0, z0 = b.rng.randint(0, 15 - length), b.rng.randint(2, 12)
    y0 = b.rng.randint(8, 110)
    room(b, max(0, x0 - 1), y0 - 1, z0 - 2, min(15, x0 + length), y0 + rows + 1, z0 + 2, mc("obsidian"))
    for r in range(rows):
        for x in range(x0, x0 + length):
            b.put(x, y0 + r, z0, shulker(b) if b.rng.random() < 0.7 else mc("ender_chest"))
    light(b, b.rng.randint(0, 4), y0, y0 + rows)
    return f"{rows} rows of {length} boxes in an obsidian box at y {y0}"


# ---------------------------------------------------------------- not bases

def ender_chest_spam(b: Build) -> str:
    """The case that started this: ender chests dropped about, nothing kept in them that can be raided."""
    def on_ground():
        x, z = b.rng.randint(0, 15), b.rng.randint(0, 15)
        return x, b.ground(x, z), z
    n = sum(b.put_new(on_ground, mc("ender_chest")) for _ in range(b.rng.randint(3, 25)))
    for _ in range(b.rng.randint(0, 20)):
        x, z = b.rng.randint(0, 15), b.rng.randint(0, 15)
        b.put_new(lambda: (x, b.ground(x, z), z), b.rng.choice((mc("obsidian"), mc("cobblestone"), mc("crafting_table"), mc("netherrack"))), 1)
    return f"{plural(n, 'ender chest')} scattered on the surface"


def spawn_litter(b: Build) -> str:
    """Grief and litter: mixed storage dropped across the whole chunk on the surface, among junk blocks."""
    def anywhere():
        x, z = b.rng.randint(0, 15), b.rng.randint(0, 15)
        return x, b.ground(x, z) + b.rng.choice((0, 0, 1, 3)), z
    storage = sum(b.put_new(anywhere, b.rng.choice((mc("ender_chest"), mc("ender_chest"), mc("chest"), shulker(b))))
                  for _ in range(b.rng.randint(3, 9)))
    for _ in range(b.rng.randint(20, 200)):
        x, z = b.rng.randint(0, 15), b.rng.randint(0, 15)
        b.put_new(lambda: (x, b.ground(x, z) + b.rng.randint(0, 6), z),
              b.rng.choice((mc("obsidian"), mc("cobblestone"), mc("netherrack"), mc("lava"), mc("water"), mc("tnt"),
                            mc("standing_sign"))), 3)
    return f"{plural(storage, 'storage block')} dropped among junk, spread over the chunk"


def shulker_litter(b: Build) -> str:
    """A few shulkers left about on their own: dropped kits, a kill's leftovers. Not kept anywhere."""
    def on_ground():
        x, z = b.rng.randint(0, 15), b.rng.randint(0, 15)
        return x, b.ground(x, z), z
    n = sum(b.put_new(on_ground, shulker(b)) for _ in range(b.rng.randint(3, 6)))
    return f"{plural(n, 'shulker')} on their own, far apart, on the surface"


def desert_temple(b: Build) -> str:
    """Natural: four chests in a cross under the floor, TNT under them, a sandstone pyramid."""
    cx, cz = b.rng.randint(4, 11), b.rng.randint(4, 11)
    floor = b.ground(8, 8) - 14
    b.fill(0, floor, 0, 15, b.ground(8, 8) + 4, 15, mc("sandstone"), hollow=True)
    y = floor + 3
    for x, z in ((cx - 2, cz), (cx + 2, cz), (cx, cz - 2), (cx, cz + 2)):
        b.put(x, y, z, mc("chest"))
    b.fill(cx - 1, y - 2, cz - 1, cx + 1, y - 2, cz + 1, mc("tnt"))
    for _ in range(b.rng.randint(10, 40)):
        b.put(b.rng.randint(0, 15), b.ground(8, 8) + b.rng.randint(0, 4), b.rng.randint(0, 15), mc("stained_hardened_clay"))
    b.terrain[mc("sand")] = b.terrain.get(mc("sand"), 0) + 1500
    return "a desert temple: four chests in a cross over TNT"


def dungeons(b: Build) -> str:
    """Natural: two or three dungeons in one chunk, each a spawner, mossy cobblestone and one or two chests."""
    n = b.rng.randint(2, 3)
    chests = 0
    for _ in range(n):
        x, z = b.rng.randint(3, 12), b.rng.randint(3, 12)
        y = b.rng.randint(12, 50)
        room(b, x - 3, y - 1, z - 3, x + 3, y + 3, z + 3, mc("mossy_cobblestone"))
        b.put(x, y, z, mc("mob_spawner"))
        for _ in range(b.rng.randint(1, 2)):
            b.put(x + b.rng.choice((-2, 2)), y, z + b.rng.randint(-2, 2), mc("chest"))
            chests += 1
    return f"{n} natural dungeons, {chests} chests"


def stronghold(b: Build) -> str:
    """Natural: library and corridors - stone bricks, bookshelves, a few chests."""
    y = b.rng.randint(15, 40)
    room(b, 0, y, 0, 15, y + 7, 15, mc("stonebrick"))
    for _ in range(b.rng.randint(40, 120)):
        b.put(b.rng.choice((1, 14)), y + b.rng.randint(1, 6), b.rng.randint(1, 14), mc("bookshelf"))
    chests = b.rng.randint(3, 4)
    for _ in range(chests):
        b.put(b.rng.randint(1, 14), y + 1, b.rng.randint(1, 14), mc("chest"))
    for _ in range(b.rng.randint(4, 20)):
        b.put(b.rng.randint(1, 14), y + b.rng.randint(1, 6), b.rng.randint(1, 14), mc("web"))
    b.put(8, y + 1, 8, mc("torch"))
    return f"a stronghold library, {chests} chests"


def nether_highway(b: Build) -> str:
    """Nether highway: an obsidian road with ender chests travellers left along it."""
    y = b.rng.choice((120, b.rng.randint(30, 110)))
    along_x = b.rng.random() < 0.5
    for i in range(16):
        for w in (-1, 0, 1):
            x, z = (i, 8 + w) if along_x else (8 + w, i)
            b.put(x, y, z, mc("obsidian") if b.rng.random() < 0.8 else mc("netherrack"))
            b.put(x, y + 1, z, AIR)
            b.put(x, y + 2, z, AIR)
    n = b.rng.randint(3, 10)
    for _ in range(n):
        i = b.rng.randint(0, 15)
        x, z = (i, 8 + b.rng.choice((-1, 1))) if along_x else (8 + b.rng.choice((-1, 1)), i)
        b.put(x, y + 1, z, mc("ender_chest") if b.rng.random() < 0.85 else shulker(b))
    return f"a nether highway at y {y} with {n} boxes left along it"


# ---------------------------------------------------------------- v2: scenes that sit between the two

def plain_cluster(b: Build) -> str:
    """Chests and shulkers together in a heap, but nothing else a player built: placement and combination,
    no uncommon blocks. Two signals."""
    cx, cz = b.rng.randint(3, 12), b.rng.randint(3, 12)
    hidden = b.rng.random() < 0.5
    y0 = depth(b, cx, cz, 4, 30) if hidden else b.ground(cx, cz)
    near = lambda: (cx + b.rng.randint(-2, 2), y0 + b.rng.randint(0, 1), cz + b.rng.randint(-2, 2))
    chests = sum(b.put_new(near, mc("chest")) for _ in range(b.rng.randint(2, 6)))
    shulkers = sum(b.put_new(near, shulker(b)) for _ in range(b.rng.randint(2, 8)))
    return f"{plural(chests, 'chest')} and {plural(shulkers, 'shulker')} in a heap, {'dug in' if hidden else 'on the surface'}, nothing built"


def ender_row(b: Build) -> str:
    """A tidy row of ender chests on the ground: placement only. One kind, nothing else."""
    n = b.rng.randint(4, 12)
    x0, z = b.rng.randint(0, 15 - min(n, 15)), b.rng.randint(0, 15)
    y = b.ground(x0, z)
    for x in range(x0, min(16, x0 + n)):
        b.put(x, y, z, mc("ender_chest"))
    return f"a row of {min(n, 16 - x0)} ender chests on the ground"


def obsidian_build(b: Build) -> str:
    """Obsidian someone built - a portal frame, a platform, a pillar - with a few storage blocks dropped near it:
    uncommon blocks only."""
    kind = b.rng.choice(("portal", "platform", "pillar"))
    x0, z0 = b.rng.randint(2, 10), b.rng.randint(2, 10)
    y = b.ground(x0, z0)
    if kind == "portal":
        b.fill(x0, y, z0, x0 + 3, y + 4, z0, mc("obsidian"), hollow=True)
        b.fill(x0 + 1, y + 1, z0, x0 + 2, y + 3, z0, mc("portal"))
    elif kind == "platform":
        w = b.rng.randint(4, 6)
        b.fill(x0, y, z0, min(15, x0 + w), y, min(15, z0 + w), mc("obsidian"))
    else:
        b.fill(x0, y, z0, x0, y + b.rng.randint(16, 40), z0, mc("obsidian"))
    def anywhere():
        x, z = b.rng.randint(0, 15), b.rng.randint(0, 15)
        return x, b.ground(x, z), z
    n = sum(b.put_new(anywhere, b.rng.choice((mc("ender_chest"), mc("chest"), shulker(b)))) for _ in range(b.rng.randint(3, 5)))
    return f"an obsidian {kind}, {plural(n, 'storage block')} dropped around"


def shulker_wall_bare(b: Build) -> str:
    """One kind only, neatly placed, in an obsidian room: placement and uncommon, no combination. Two signals."""
    length, rows = b.rng.randint(4, 14), b.rng.randint(1, 3)
    x0, z0 = b.rng.randint(1, 15 - length), b.rng.randint(2, 12)
    y0 = depth(b, x0, z0, 6, 40)
    room(b, x0 - 1, y0 - 1, z0 - 2, min(15, x0 + length), y0 + rows + 1, z0 + 2, mc("obsidian"))
    for r in range(rows):
        for x in range(x0, x0 + length):
            b.put(x, y0 + r, z0, shulker(b))
    return f"{rows} row(s) of {length} shulkers, nothing else, in an obsidian room"


# ---------------------------------------------------------------- the catalogue

@dataclass(frozen=True)
class Archetype:
    name: str
    typical: str  # what the scene was meant to look like; the label itself comes from rule.signals
    build: Callable[[Build], str]
    dimension: int  # 0 Overworld, -1 Nether
    weight: float
    rule: str  # the written definition a reviewer checks


ARCHETYPES = [
    Archetype("stash_wall", "base", stash_wall, 0, 1.0,
              "Rows of shulker boxes and double chests placed side by side, one to four high, often in a room; "
              "usually underground. The classic stash."),
    Archetype("chest_room", "base", chest_room, 0, 1.0,
              "A storage room: rows of double chests, aisles between them, item frames and signs marking contents."),
    Archetype("shulker_pile", "base", shulker_pile, 0, 0.8,
              "Six or more shulker boxes heaped together in a few blocks, sometimes with ender chests: a dump of kits."),
    Archetype("living_base", "base", living_base, 0, 1.0,
              "A lived-in house: bed, crafting table, furnaces, often an enchanting setup and anvil, and only a few chests. "
              "Below the old thresholds - the bot never reported these."),
    Archetype("farm_base", "base", farm_base, 0, 0.6,
              "A crop farm feeding hoppers into chests, sometimes villagers. Little storage, a lot of player-made blocks."),
    Archetype("messy_stash", "base", messy_stash, 0, 1.2,
              "Chests in no order, plus ender chests and scattered shulkers, all within a few blocks of each other and "
              "usually hidden. The case the model is for."),
    Archetype("bedrock_stash", "base", bedrock_stash, 0, 0.5,
              "A small cell dug down to bedrock level packed with shulkers."),
    Archetype("nether_stash", "base", nether_stash, -1, 0.6,
              "A row of boxes in an obsidian box inside the Nether."),
    Archetype("ender_chest_spam", "not_base", ender_chest_spam, 0, 1.4,
              "Ender chests scattered on the surface across the chunk, among a little junk. Ender chests are "
              "per-player, so there is nothing to take. The 17-ender-chest report."),
    Archetype("spawn_litter", "not_base", spawn_litter, 0, 1.0,
              "A few chests, ender chests and shulkers dropped all over the chunk among grief blocks - obsidian, "
              "cobblestone, lava, TNT, signs - far apart and on the surface."),
    Archetype("shulker_litter", "not_base", shulker_litter, 0, 0.8,
              "Three to six shulker boxes on their own, far apart on the surface: dropped kits, a kill's leftovers."),
    Archetype("desert_temple", "not_base", desert_temple, 0, 0.5,
              "Natural: four chests in a cross over TNT, in sandstone."),
    Archetype("dungeons", "not_base", dungeons, 0, 0.5,
              "Natural: two or three dungeons in one chunk, spawners and mossy cobblestone, one or two chests each."),
    Archetype("stronghold", "not_base", stronghold, 0, 0.4,
              "Natural: a stronghold library - stone bricks, bookshelves, cobwebs, a few chests."),
    Archetype("nether_highway", "not_base", nether_highway, -1, 0.8,
              "An obsidian highway in the Nether with ender chests travellers left beside it, in a line."),
    Archetype("plain_cluster", "unsure", plain_cluster, 0, 0.8,
              "Chests and shulkers together in a heap, and nothing else a player built (placement + combination)."),
    Archetype("ender_row", "not_base", ender_row, 0, 0.6,
              "A tidy row of ender chests on the ground and nothing else (placement only)."),
    Archetype("obsidian_build", "not_base", obsidian_build, 0, 0.6,
              "An obsidian portal frame, platform or pillar with a few storage blocks dropped about (uncommon only)."),
    Archetype("shulker_wall_bare", "unsure", shulker_wall_bare, 0, 0.6,
              "A neat wall of shulkers - one kind only - in an obsidian room (placement + uncommon)."),
]
BY_NAME = {a.name: a for a in ARCHETYPES}


#: The client saves a chunk only with this many storage blocks (Base Hunter, Save Min Storage).
PRE_FILTER = 3
#: The Base Hunter will skip chunks within this many blocks of either axis (user, 2026-12-17).
AXIS_GAP = 5000


def near_highway(x: float, z: float) -> bool:
    """Within AXIS_GAP blocks of a highway: the two axes, or the two diagonals (user, 2026-12-17: "diagonals
    too"). Distance is the straight-line distance to the line, so for a diagonal it is ||x| - |z|| / sqrt 2."""
    return min(abs(x), abs(z)) < AXIS_GAP or abs(abs(x) - abs(z)) / 2 ** 0.5 < AXIS_GAP


def build_one(arch: Archetype, rng: random.Random) -> dict:
    return build_with_blocks(arch, rng)[0]


def build_with_blocks(arch: Archetype, rng: random.Random) -> tuple[dict, Build]:
    """The dump, and the build with every placed block (for drawing it)."""
    # Rebuild until the chunk would pass the client's pre-filter: anything less never reaches the model.
    while True:
        b = terrain(rng, arch.dimension)
        note = arch.build(b)
        if sum(1 for name in b.placed.values() if name in STORAGE) >= PRE_FILTER:
            break
    # Outside the spawn square, where the bot reports, and at least AXIS_GAP from the axes and diagonals, which the
    # bot will skip (the highways' litter).
    while True:
        cx = rng.choice((-1, 1)) * rng.randint(AXIS_GAP // 16 + 1, 200000 // 16)
        cz = rng.choice((-1, 1)) * rng.randint(AXIS_GAP // 16 + 1, 200000 // 16)
        if max(abs(cx), abs(cz)) * 16 >= 30000 and not near_highway(cx * 16 + 8, cz * 16 + 8):
            break
    return b.to_dump(cx, cz, arch.name, arch.typical, note), b


def generate(n: int, seed: int = 1) -> list[dict]:
    rng = random.Random(seed)
    total = sum(a.weight for a in ARCHETYPES)
    dumps = []
    for a in ARCHETYPES:
        for _ in range(max(1, round(n * a.weight / total))):
            dumps.append(build_one(a, rng))
    rng.shuffle(dumps)
    return dumps


def old_rule(dump: dict) -> bool:
    """What the Base Hunter reports today: 5 shulkers, 5 double chests or 10 ender chests in the chunk."""
    cells = {(x, y, z): name for name, x, y, z in dump["storage"]}
    shulkers = sum(1 for n in cells.values() if n.endswith("shulker_box"))
    ender = sum(1 for n in cells.values() if n == mc("ender_chest"))
    doubles = 0
    for (x, y, z), n in cells.items():
        if n in (mc("chest"), mc("trapped_chest")) and (cells.get((x + 1, y, z)) == n or cells.get((x, y, z + 1)) == n):
            doubles += 1
    return shulkers >= 5 or doubles >= 5 or ender >= 10
