# Chunk dump, format 1

What the Phobos client writes for every chunk worth asking the model about, and what
`python -m phobos_ml build` reads. One JSON object per line (JSON Lines), UTF-8.

```json
{
  "format": 1,
  "server": "5b5t.org",
  "dimension": 0,
  "chunk": [-2400, 1900],
  "seenAt": 1765990000000,
  "blocks": {"minecraft:stone": 13500, "minecraft:obsidian": 220, "minecraft:white_shulker_box": 10},
  "storage": [["minecraft:white_shulker_box", 3, 13, 5], ["minecraft:chest", 3, 12, 5]],
  "entities": [["minecraft:item_frame", 4.5, 14.0, 5.97]],
  "heightmap": [64, 64, "... 256 values"],
  "label": "base",
  "note": "optional free text"
}
```

| field | meaning |
| --- | --- |
| `format` | always `1`. Anything else is refused. |
| `server` | the server's address as the client joined it. Not a feature: for keeping datasets apart. |
| `dimension` | `-1` Nether, `0` Overworld, `1` End (`world.provider.dimension`). |
| `chunk` | chunk coordinates `[cx, cz]` (block x / 16, block z / 16). |
| `seenAt` | milliseconds since the epoch. Not a feature. |
| `blocks` | for every block **registry name** in the chunk, how many of the 16 x 256 x 16 cells hold it. Metadata (colour, facing) is ignored, so all wool is `minecraft:wool`. `minecraft:air` may be left out. Shulker boxes are one name per colour, as in 1.12.2. |
| `storage` | one `[name, x, y, z]` per storage tile entity, **chunk-local**: x and z 0..15, y 0..255. Shulker boxes, chests, trapped chests and ender chests are used; other tile entities may be included and are ignored. A double chest is two entries. |
| `entities` | one `[id, x, y, z]` per entity whose position is in the chunk, chunk-local, doubles. `id` is `EntityList.getKey(entity)`, e.g. `minecraft:item_frame`. Players are written or not, either way: they are ignored. |
| `heightmap` | 256 ints, `heightmap[z * 16 + x] = chunk.getHeightValue(x, z)`. Optional; without it `storage.underground_ratio` is 0. |
| `label` | `"base"`, `"not_base"`, or `null` / absent for unlabelled. Only labelled dumps go into a dataset. |
| `note` | optional, ignored. |
| `synthetic` | `true` only on the made-up dumps from `phobos_ml/synthetic.py`. A dataset cannot mix them with real ones. |

The client only sees what the server sends it: blocks of loaded chunks, entities within
entity tracking range, and no container contents. Features are built from that alone.

**Dumps hold the coordinates of other people's bases.** `data/raw/` and `data/*.jsonl` are
ignored by git; commit a dump only on purpose.
