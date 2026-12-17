"""Labelling rule v2: how likely a chunk is to be a base, from three signals.

Written from the user's answers to the v1 review (2026-12-17):

- Spam-placing one kind of shulker, ender chest or chest is not a base. *The combination and the
  placement* make it a potential base.
- Lone shulkers are not a base (there are many near the highways).
- Uncommon placed blocks are a strong sign: you would not find obsidian in an ordinary Overworld chunk.
- An uncommon block together with a stash-like placement of chests and some shulkers is about a 90%
  case. With only one of those things the likelihood is much lower: a random player placing some
  chests, or a random block.
- Every base should be logged, but it has to really be one. Empty or looted stashes still count (the
  dump never holds what is inside, so nothing changes for that).

The three signals are computed from the dump alone, so a label is always something the model can
see. The archetype a prototype chunk was built from does not decide its label; this does.
"""

from __future__ import annotations

from dataclasses import dataclass

SHULKER_SUFFIX = "_shulker_box"
CHESTS = {"minecraft:chest", "minecraft:trapped_chest"}
ENDER = "minecraft:ender_chest"

#: Probability of a base, by which signals are present. The user chose (2026-12-17) to report two
#: signals, not only three. Placement must be one of the two: without it, mixed storage dropped about
#: among grief obsidian (spawn litter) would be reported - "the combination and the placement make it
#: a potential base".
#: Numbers: the user's "stricter overall" choice (2026-12-17). Two signals and a neat row sit just at
#: or above the report threshold.
PROBABILITY = {
    "all three": 0.90,
    "placement and one other": 0.72,
    "a neat row, nothing else": 0.70,
    "combination and uncommon, no placement": 0.25,
    "one": 0.05,
    "none": 0.01,
}
#: The report threshold: report a chunk at or above this. 0.65, not 0.7 (user, 2026-12-17): two signals
#: (0.72) and a neat row (0.70) sit at the old line, so a model's estimates for them fell on both sides
#: of it. Which chunks the rule calls a base is the same either way. model/data.mojo POSITIVE_AT matches.
REPORT_AT = 0.65

# --- placement (ender chests do not count: they cannot be raided, and spam of them is not a base)
#: Storage blocks that touch on a face, as many as this in one group: a wall, a row, a packed cell.
P_FACE_GROUP = 4
#: Or this many storage blocks linked with at most one block of gap between neighbours: a messy heap.
P_LOOSE_GROUP = 6

#: A neat row: this many chests or shulkers in one straight line on one level, at most one block of
#: gap between neighbours (a double chest row with gaps is still a row). The user (2026-12-17): a neat
#: row of one kind is a stash, so a neat row alone is reported like two signals.
NEAT_ROW = 6

# --- combination
#: A second kind counts with at least this many blocks of it.
M_SECOND_KIND = 2

# --- uncommon blocks
#: Overworld lava pools leave a little obsidian where water met them, so a few blocks are not a sign.
U_OBSIDIAN = 16
#: Blocks of the dimension's uncommon list (obsidian excluded) that together are a sign.
U_OTHER = 4
#: Overworld only: this many cobblestone and stone bricks count as uncommon when the chunk's chests and
#: shulkers are mostly underground and nothing in it says dungeon or stronghold (user, 2026-12-17:
#: "count them underground"). The dump has counts, not positions, for ordinary blocks, so "underground"
#: is read from where the storage is - a cobblestone house on the surface next to a dug-in stash
#: counts too.
U_ROOM = 20
ROOM_BLOCKS = ("minecraft:cobblestone", "minecraft:stonebrick")
#: Blocks that only dungeons and strongholds bring with cobblestone and stone bricks.
NATURAL_ROOM_SIGNS = ("minecraft:mossy_cobblestone", "minecraft:mob_spawner", "minecraft:web",
                      "minecraft:end_portal_frame", "minecraft:monster_egg", "minecraft:iron_bars")

_OVERWORLD_UNCOMMON = {
    # Placed by players only, in 1.12 Overworld terrain and structures. Left out on purpose, because
    # world generation places them: bookshelf, stone bricks, planks, cobblestone, mossy cobblestone,
    # torch, terracotta (mesas, temples), TNT (temples), farmland and crops (villages), glass panes
    # (villages), rails (mineshafts), cobwebs, carpet (igloos).
    "bed", "furnace", "lit_furnace", "enchanting_table", "anvil", "brewing_stand", "beacon", "hopper",
    "glowstone", "netherrack", "quartz_block", "quartz_stairs", "concrete", "concrete_powder", "wool",
    "glass", "stained_glass", "stained_glass_pane", "sea_lantern", "end_stone", "end_bricks",
    "purpur_block", "nether_brick", "red_nether_brick", "magma", "soul_sand", "nether_wart",
    "dispenser", "dropper", "piston", "sticky_piston", "observer", "redstone_lamp", "lit_redstone_lamp",
    "emerald_block", "diamond_block", "gold_block", "iron_block", "crafting_table", "jukebox",
    "noteblock", "daylight_detector", "end_rod",
}

_NETHER_UNCOMMON = {
    # The Nether generates netherrack, quartz ore, glowstone, soul sand, gravel, magma, lava and
    # fortresses (nether bricks, fences, stairs, nether wart). Overworld blocks there were brought.
    "cobblestone", "stone", "stonebrick", "planks", "glass", "stained_glass", "glass_pane", "wool",
    "concrete", "dirt", "grass", "log", "bed", "furnace", "lit_furnace", "crafting_table",
    "enchanting_table", "anvil", "brewing_stand", "beacon", "hopper", "torch", "sea_lantern",
    "quartz_block", "iron_block", "diamond_block", "gold_block", "emerald_block", "end_stone",
    "purpur_block", "wooden_door", "iron_door", "ladder", "bookshelf", "dispenser", "dropper",
    "piston", "sticky_piston", "observer",
}


@dataclass(frozen=True)
class Signals:
    placement: bool
    combination: bool
    uncommon: bool
    # The numbers behind them, for the review page.
    neat: bool
    face_group: int
    loose_group: int
    row: int
    kinds: dict
    obsidian: int
    uncommon_other: int
    room: int  # cobblestone and stone bricks counted (0 unless the underground rule applies)

    @property
    def count(self) -> int:
        return int(self.placement) + int(self.combination) + int(self.uncommon)

    @property
    def case(self) -> str:
        if self.count == 3:
            return "all three"
        if self.count == 2:
            return "placement and one other" if self.placement else "combination and uncommon, no placement"
        if self.count == 1 and self.neat:
            return "a neat row, nothing else"
        return "one" if self.count == 1 else "none"

    @property
    def probability(self) -> float:
        return PROBABILITY[self.case]

    def short(self) -> str:
        text = "".join(c if on else "-" for c, on in (("P", self.placement), ("M", self.combination), ("U", self.uncommon)))
        return text + " row" if self.neat else text


def _kind(name: str) -> str | None:
    if name.endswith(SHULKER_SUFFIX):
        return "shulker"
    if name in CHESTS:
        return "chest"
    if name == ENDER:
        return "ender"
    return None


def _largest_group(cells: list[tuple[int, int, int]], reach: int, chebyshev: bool) -> int:
    left = set(cells)
    best = 0
    while left:
        start = left.pop()
        stack, size = [start], 1
        while stack:
            x, y, z = stack.pop()
            near = []
            for other in left:
                dx, dy, dz = abs(other[0] - x), abs(other[1] - y), abs(other[2] - z)
                if chebyshev:
                    linked = max(dx, dy, dz) <= reach
                else:
                    linked = dx + dy + dz == 1
                if linked:
                    near.append(other)
            for other in near:
                left.discard(other)
                stack.append(other)
                size += 1
        best = max(best, size)
    return best


def _longest_row(cells: list[tuple[int, int, int]]) -> int:
    """Most blocks in one straight line along x or z, on one level, with gaps of at most one block."""
    lines: dict[tuple, list[int]] = {}
    for x, y, z in cells:
        lines.setdefault(("x", y, z), []).append(x)
        lines.setdefault(("z", y, x), []).append(z)
    best = 0
    for coords in lines.values():
        coords.sort()
        run = 1
        best = max(best, 1)
        for a, b in zip(coords, coords[1:]):
            run = run + 1 if b - a <= 2 else 1
            best = max(best, run)
    return best


def _mostly_underground(cells: list[tuple[int, int, int]], heightmap: list) -> bool:
    if not cells or len(heightmap) != 256:
        return False
    below = sum(1 for x, y, z in cells if y < heightmap[z * 16 + x] - 1)
    return below * 2 > len(cells)


def signals(dump: dict) -> Signals:
    cells = []
    kinds = {"chest": 0, "shulker": 0, "ender": 0}
    for name, x, y, z in dump.get("storage", []):
        k = _kind(name)
        if k is None:
            continue
        kinds[k] += 1
        if k != "ender":
            cells.append((x, y, z))

    face = _largest_group(cells, 1, chebyshev=False)
    loose = _largest_group(cells, 2, chebyshev=True)
    row = _longest_row(cells)
    neat = row >= NEAT_ROW
    placement = face >= P_FACE_GROUP or loose >= P_LOOSE_GROUP or neat

    present = sorted(kinds.values(), reverse=True)
    combination = present[1] >= M_SECOND_KIND

    blocks = dump.get("blocks", {})
    uncommon_names = _NETHER_UNCOMMON if dump.get("dimension") == -1 else _OVERWORLD_UNCOMMON
    obsidian = blocks.get("minecraft:obsidian", 0)
    other = sum(n for name, n in blocks.items() if name.startswith("minecraft:") and name[10:] in uncommon_names)
    room = 0
    if (dump.get("dimension") == 0 and _mostly_underground(cells, dump.get("heightmap", []))
            and not any(blocks.get(name, 0) for name in NATURAL_ROOM_SIGNS)):
        room = sum(blocks.get(name, 0) for name in ROOM_BLOCKS)
    uncommon = obsidian >= U_OBSIDIAN or other >= U_OTHER or room >= U_ROOM

    return Signals(placement, combination, uncommon, neat, face, loose, row, kinds, obsidian, other, room)


def probability(dump: dict) -> float:
    return signals(dump).probability
