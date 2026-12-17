"""Feature extraction: one chunk dump in, one fixed-length vector of floats out.

This file is the reference. The Phobos client has to compute exactly the same
vector from a live chunk before it can ask the model anything, so every feature
here is deliberately simple (a count, a ratio, a height) and is pinned by the
fixtures in ``data/fixtures``. Change a feature and the schema version must
change with it, or a model trained on one definition will be fed another.

The dump format the client writes is described in ``schema/dump-v1.md``.
"""

from __future__ import annotations

import math
from collections import deque
from typing import Iterable

#: Bump on any change to the list below or to how a feature is computed.
SCHEMA_VERSION = 1

COLORS = (
    "white", "orange", "magenta", "light_blue", "yellow", "lime", "pink", "gray",
    "silver", "cyan", "purple", "blue", "brown", "green", "red", "black",
)


def _ids(*names: str) -> frozenset[str]:
    return frozenset("minecraft:" + n for n in names)


# --- block groups (1.12.2 registry names, metadata ignored) -------------------

SHULKER = _ids(*(c + "_shulker_box" for c in COLORS))
CHEST = _ids("chest")
TRAPPED_CHEST = _ids("trapped_chest")
ENDER_CHEST = _ids("ender_chest")
HOPPER = _ids("hopper")
DISPENSER_DROPPER = _ids("dispenser", "dropper")
FURNACE = _ids("furnace", "lit_furnace")

CRAFTING_TABLE = _ids("crafting_table")
ENCHANTING_TABLE = _ids("enchanting_table")
ANVIL = _ids("anvil")
BREWING_STAND = _ids("brewing_stand")
BEACON = _ids("beacon")
BED = _ids("bed")
BOOKSHELF = _ids("bookshelf")

OBSIDIAN = _ids("obsidian")
GLASS = _ids("glass", "glass_pane")
STAINED_GLASS = _ids("stained_glass", "stained_glass_pane")
WOOL = _ids("wool")
CARPET = _ids("carpet")
CONCRETE = _ids("concrete", "concrete_powder")
TERRACOTTA = _ids("hardened_clay", "stained_hardened_clay", *(c + "_glazed_terracotta" for c in COLORS))
PLANKS = _ids(
    "planks", "wooden_slab", "double_wooden_slab", "oak_stairs", "spruce_stairs", "birch_stairs",
    "jungle_stairs", "acacia_stairs", "dark_oak_stairs",
)
STONE_BRICKS = _ids("stonebrick", "stone_brick_stairs")
QUARTZ = _ids("quartz_block", "quartz_stairs")
LIGHT = _ids(
    "torch", "glowstone", "sea_lantern", "redstone_lamp", "lit_redstone_lamp", "lit_pumpkin",
    "end_rod",
)
SIGN = _ids("standing_sign", "wall_sign")
DOOR = _ids(
    "wooden_door", "spruce_door", "birch_door", "jungle_door", "acacia_door", "dark_oak_door",
    "iron_door", "trapdoor", "iron_trapdoor",
)
LADDER = _ids("ladder")
RAIL = _ids("rail", "golden_rail", "detector_rail", "activator_rail")
REDSTONE = _ids(
    "redstone_wire", "unpowered_repeater", "powered_repeater", "unpowered_comparator",
    "powered_comparator", "lever", "stone_button", "wooden_button", "stone_pressure_plate",
    "wooden_pressure_plate", "light_weighted_pressure_plate", "heavy_weighted_pressure_plate",
    "redstone_torch", "unlit_redstone_torch", "observer",
)
PISTON = _ids("piston", "sticky_piston", "piston_head", "piston_extension")
VALUABLE = _ids("iron_block", "gold_block", "diamond_block", "emerald_block", "lapis_block")
FARM = _ids("farmland", "wheat", "carrots", "potatoes", "beetroots", "reeds", "nether_wart", "melon_stem", "pumpkin_stem")
PORTAL = _ids("portal", "end_portal", "end_portal_frame")

STONE = _ids("stone", "cobblestone")
DIRT = _ids("dirt", "grass", "mycelium", "sand", "gravel", "sandstone", "snow", "snow_layer", "ice")
NETHERRACK = _ids("netherrack", "soul_sand", "quartz_ore", "magma")
WATER = _ids("water", "flowing_water")
LAVA = _ids("lava", "flowing_lava")

#: Groups whose blocks do not generate naturally in the places players build.
PLAYER_MADE = (
    SHULKER | CHEST | TRAPPED_CHEST | ENDER_CHEST | HOPPER | DISPENSER_DROPPER | FURNACE
    | CRAFTING_TABLE | ENCHANTING_TABLE | ANVIL | BREWING_STAND | BEACON | BED
    | OBSIDIAN | GLASS | STAINED_GLASS | CARPET | CONCRETE | STONE_BRICKS | QUARTZ
    | SIGN | DOOR | LADDER | RAIL | REDSTONE | PISTON | VALUABLE | FARM
    | _ids("torch", "glowstone", "sea_lantern", "redstone_lamp", "lit_redstone_lamp", "lit_pumpkin")
)

#: Storage blocks: what the scanner counts and what the spatial features look at.
STORAGE_KINDS = {
    "shulker": SHULKER,
    "chest": CHEST | TRAPPED_CHEST,
    "ender": ENDER_CHEST,
}
STORAGE = SHULKER | CHEST | TRAPPED_CHEST | ENDER_CHEST

# --- entity groups -----------------------------------------------------------

E_ITEM_FRAME = _ids("item_frame")
E_ARMOR_STAND = _ids("armor_stand")
E_STORAGE_CART = _ids("chest_minecart", "hopper_minecart")
E_PACK_ANIMAL = _ids("donkey", "mule", "llama")
E_HORSE = _ids("horse", "skeleton_horse", "zombie_horse")
E_VILLAGER = _ids("villager")
E_ITEM = _ids("item")
E_PAINTING = _ids("painting")
E_END_CRYSTAL = _ids("ender_crystal")
E_PET = _ids("wolf", "ocelot", "parrot")
E_BOAT = _ids("boat")

# --- the feature list ----------------------------------------------------------

#: (name, description). The order is the order of the vector, and it is part of the schema.
FEATURES: list[tuple[str, str]] = []


def _f(name: str, description: str) -> None:
    FEATURES.append((name, description))


_BLOCK_COUNT_FEATURES = [
    ("shulker_boxes", SHULKER), ("chests", CHEST), ("trapped_chests", TRAPPED_CHEST),
    ("ender_chests", ENDER_CHEST), ("hoppers", HOPPER), ("dispensers_droppers", DISPENSER_DROPPER),
    ("furnaces", FURNACE), ("crafting_tables", CRAFTING_TABLE), ("enchanting_tables", ENCHANTING_TABLE),
    ("anvils", ANVIL), ("brewing_stands", BREWING_STAND), ("beacons", BEACON), ("beds", BED),
    ("bookshelves", BOOKSHELF), ("obsidian", OBSIDIAN), ("glass", GLASS), ("stained_glass", STAINED_GLASS),
    ("wool", WOOL), ("carpet", CARPET), ("concrete", CONCRETE), ("terracotta", TERRACOTTA),
    ("planks", PLANKS), ("stone_bricks", STONE_BRICKS), ("quartz", QUARTZ), ("light", LIGHT),
    ("signs", SIGN), ("doors", DOOR), ("ladders", LADDER), ("rails", RAIL), ("redstone", REDSTONE),
    ("pistons", PISTON), ("valuable_blocks", VALUABLE), ("farm", FARM), ("portals", PORTAL),
    ("stone", STONE), ("dirt_sand", DIRT), ("netherrack", NETHERRACK), ("water", WATER), ("lava", LAVA),
]
for _name, _ in _BLOCK_COUNT_FEATURES:
    _f("blocks." + _name, "log(1 + number of these blocks in the chunk)")
_f("blocks.total", "log(1 + non-air blocks in the chunk)")
_f("blocks.player_made_ratio", "player-made blocks / non-air blocks")

_ENTITY_COUNT_FEATURES = [
    ("item_frames", E_ITEM_FRAME), ("armor_stands", E_ARMOR_STAND), ("storage_minecarts", E_STORAGE_CART),
    ("pack_animals", E_PACK_ANIMAL), ("horses", E_HORSE), ("villagers", E_VILLAGER), ("items", E_ITEM),
    ("paintings", E_PAINTING), ("end_crystals", E_END_CRYSTAL), ("pets", E_PET), ("boats", E_BOAT),
]
for _name, _ in _ENTITY_COUNT_FEATURES:
    _f("entities." + _name, "log(1 + number of these entities in the chunk)")
_f("entities.total", "log(1 + entities in the chunk, players excluded)")

_f("storage.total", "log(1 + shulker boxes, chests, trapped chests and ender chests)")
_f("storage.shulker_ratio", "shulker boxes / storage blocks (0 with none)")
_f("storage.chest_ratio", "chests and trapped chests / storage blocks")
_f("storage.ender_ratio", "ender chests / storage blocks")
_f("storage.kinds", "number of storage kinds present (shulker, chest, ender) / 3")
_f("storage.adjacent_ratio", "storage blocks touching another storage block on a face / storage blocks")
_f("storage.largest_cluster", "log(1 + size of the largest face-connected group of storage blocks)")
_f("storage.largest_cluster_ratio", "largest group / storage blocks")
_f("storage.largest_layer_ratio", "most storage blocks on one y level / storage blocks")
_f("storage.y_mean", "mean y of storage blocks / 256")
_f("storage.y_spread", "(max y - min y) of storage blocks / 256")
_f("storage.xz_spread", "(x extent + z extent) of storage blocks / 30")
_f("storage.underground_ratio", "storage blocks more than 1 below the surface height of their column / storage blocks")
_f("storage.bedrock_level_ratio", "storage blocks at y <= 5 / storage blocks")

_f("place.overworld", "1 in the Overworld")
_f("place.nether", "1 in the Nether")
_f("place.end", "1 in the End")
_f("place.distance", "log(1 + max(|x|, |z|) of the chunk centre in blocks) / 15")

N_FEATURES = len(FEATURES)
FEATURE_NAMES = [name for name, _ in FEATURES]


# --- computing it ----------------------------------------------------------------

def _log1p(n: float) -> float:
    return math.log1p(max(0.0, n))


def _count(counts: dict[str, int], group: Iterable[str]) -> int:
    return sum(counts.get(name, 0) for name in group)


def _largest_component(cells: set[tuple[int, int, int]]) -> int:
    seen: set[tuple[int, int, int]] = set()
    best = 0
    for start in cells:
        if start in seen:
            continue
        seen.add(start)
        queue = deque([start])
        size = 0
        while queue:
            x, y, z = queue.popleft()
            size += 1
            for n in ((x + 1, y, z), (x - 1, y, z), (x, y + 1, z), (x, y - 1, z), (x, y, z + 1), (x, y, z - 1)):
                if n in cells and n not in seen:
                    seen.add(n)
                    queue.append(n)
        best = max(best, size)
    return best


def extract(dump: dict) -> list[float]:
    """The feature vector of one chunk dump (format 1). Same order as ``FEATURE_NAMES``."""
    if dump.get("format") != 1:
        raise ValueError(f"unsupported dump format {dump.get('format')!r}")

    blocks: dict[str, int] = dump.get("blocks", {})
    entities: list = dump.get("entities", [])
    storage_raw: list = dump.get("storage", [])
    heightmap: list[int] | None = dump.get("heightmap")

    out: list[float] = []

    for _, group in _BLOCK_COUNT_FEATURES:
        out.append(_log1p(_count(blocks, group)))
    total = sum(n for name, n in blocks.items() if name != "minecraft:air")
    out.append(_log1p(total))
    player_made = _count(blocks, PLAYER_MADE)
    out.append(player_made / total if total else 0.0)

    entity_counts: dict[str, int] = {}
    for e in entities:
        name = e[0]
        if name == "minecraft:player":
            continue
        entity_counts[name] = entity_counts.get(name, 0) + 1
    for _, group in _ENTITY_COUNT_FEATURES:
        out.append(_log1p(_count(entity_counts, group)))
    out.append(_log1p(sum(entity_counts.values())))

    # Storage: positions are chunk-local, x and z 0..15, y 0..255. Only storage kinds are used here.
    cells: dict[tuple[int, int, int], str] = {}
    for entry in storage_raw:
        name, x, y, z = entry[0], int(entry[1]), int(entry[2]), int(entry[3])
        if name in STORAGE:
            cells[(x, y, z)] = name
    n = len(cells)
    out.append(_log1p(n))
    if n:
        kinds = {k: sum(1 for name in cells.values() if name in group) for k, group in STORAGE_KINDS.items()}
        out.append(kinds["shulker"] / n)
        out.append(kinds["chest"] / n)
        out.append(kinds["ender"] / n)
        out.append(sum(1 for v in kinds.values() if v) / 3.0)

        positions = set(cells)
        adjacent = 0
        for (x, y, z) in positions:
            if any(p in positions for p in ((x + 1, y, z), (x - 1, y, z), (x, y + 1, z), (x, y - 1, z), (x, y, z + 1), (x, y, z - 1))):
                adjacent += 1
        out.append(adjacent / n)
        largest = _largest_component(positions)
        out.append(_log1p(largest))
        out.append(largest / n)

        layers: dict[int, int] = {}
        for (_, y, _) in positions:
            layers[y] = layers.get(y, 0) + 1
        out.append(max(layers.values()) / n)

        ys = [p[1] for p in positions]
        xs = [p[0] for p in positions]
        zs = [p[2] for p in positions]
        out.append(sum(ys) / n / 256.0)
        out.append((max(ys) - min(ys)) / 256.0)
        out.append(((max(xs) - min(xs)) + (max(zs) - min(zs))) / 30.0)

        if heightmap and len(heightmap) == 256:
            # heightmap[z * 16 + x], as Chunk.getHeightValue(x, z) indexes it
            under = sum(1 for (x, y, z) in positions if y < heightmap[z * 16 + x] - 1)
            out.append(under / n)
        else:
            out.append(0.0)
        out.append(sum(1 for y in ys if y <= 5) / n)
    else:
        out.extend([0.0] * 13)

    dim = int(dump.get("dimension", 0))
    out.append(1.0 if dim == 0 else 0.0)
    out.append(1.0 if dim == -1 else 0.0)
    out.append(1.0 if dim == 1 else 0.0)
    cx, cz = dump["chunk"]
    centre = max(abs(cx * 16 + 8), abs(cz * 16 + 8))
    out.append(_log1p(centre) / 15.0)

    assert len(out) == N_FEATURES, (len(out), N_FEATURES)
    return out


#: Labels a dump can carry. Anything else, or none, is unlabelled.
LABELS = {"base": 1.0, "not_base": 0.0}


def label_of(dump: dict) -> float | None:
    """The training target: a probability of being a base. ``label_p`` (a soft label, as the prototype
    dataset writes) wins over ``label``; an in-game label from the client is 1 or 0."""
    p = dump.get("label_p")
    if isinstance(p, (int, float)) and 0.0 <= p <= 1.0:
        return float(p)
    return LABELS.get(dump.get("label"))
