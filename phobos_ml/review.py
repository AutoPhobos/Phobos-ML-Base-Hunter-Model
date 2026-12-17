"""A review page for the prototype dataset: every archetype's rule, drawn examples, and how a trial model did.

One self-contained HTML file, inline SVG, no scripts from anywhere.
"""

from __future__ import annotations

import html
import random

from . import features, prop
from .formats import Model
from .model_ref import probability

COLOURS = [
    ("shulker box", "#a259d9", lambda n: n.endswith("shulker_box")),
    ("chest", "#b8732e", lambda n: n == "minecraft:chest"),
    ("trapped chest", "#e0482e", lambda n: n == "minecraft:trapped_chest"),
    ("ender chest", "#18a383", lambda n: n == "minecraft:ender_chest"),
    ("bed", "#ff6b81", lambda n: n == "minecraft:bed"),
    ("crafting, furnace, anvil, enchanting, brewing", "#f2c94c",
     lambda n: n.split(":")[1] in ("crafting_table", "furnace", "anvil", "enchanting_table", "brewing_stand")),
    ("hopper", "#7d8590", lambda n: n == "minecraft:hopper"),
    ("farm", "#6bbf59", lambda n: n.split(":")[1] in ("farmland", "wheat", "carrots", "potatoes", "beetroots", "reeds",
                                                     "nether_wart", "soul_sand")),
    ("spawner", "#ff3df2", lambda n: n == "minecraft:mob_spawner"),
    ("TNT", "#ff2020", lambda n: n == "minecraft:tnt"),
    ("bookshelf", "#8a5a2b", lambda n: n == "minecraft:bookshelf"),
    ("obsidian", "#2b1d3f", lambda n: n == "minecraft:obsidian"),
    ("lava", "#ff8c1a", lambda n: n == "minecraft:lava"),
    ("water", "#3d7bd9", lambda n: n == "minecraft:water"),
    ("light", "#fff3b0", lambda n: n.split(":")[1] in ("torch", "glowstone")),
    ("other placed block", "#9aa4b2", lambda n: True),
]


def _colour(name: str) -> tuple[int, str]:
    for i, (_, colour, test) in enumerate(COLOURS):
        if test(name):
            return i, colour
    return len(COLOURS), "#9aa4b2"


def _views(b: prop.Build) -> str:
    """Top view (x right, z down) and side view (x right, y up), most important block in front."""
    placed = {p: n for p, n in b.placed.items() if n != prop.AIR}
    bg = "#3b1d1d" if b.dimension == -1 else "#24331f"
    cell = 11
    top = [f'<svg width="{16 * cell}" height="{16 * cell}" role="img" aria-label="top view">'
           f'<rect width="100%" height="100%" fill="{bg}"/>']
    best: dict[tuple[int, int], tuple[int, str]] = {}
    for (x, y, z), n in placed.items():
        rank, colour = _colour(n)
        if (x, z) not in best or rank < best[(x, z)][0]:
            best[(x, z)] = (rank, colour)
    for (x, z), (rank, colour) in best.items():
        top.append(f'<rect x="{x * cell}" y="{z * cell}" width="{cell - 1}" height="{cell - 1}" fill="{colour}"/>')
    top.append("</svg>")

    ys = [y for (_, y, _) in placed] or [64]
    surface = sorted(b.surface)[128] if b.dimension == 0 else None
    lo = max(0, min(ys) - 2)
    hi = min(255, max(ys) + 2)
    if surface is not None:
        lo, hi = min(lo, surface - 1), max(hi, surface + 1)
    if hi - lo > 40:
        # A deep stash: show the stash itself, not the 40 blocks of stone above it.
        lo, hi = max(0, min(ys) - 2), max(ys) + 2
        surface = None
    rows = hi - lo + 1
    sc = max(3, min(7, 176 // rows))
    side = [f'<svg width="{16 * sc + 34}" height="{rows * sc}" role="img" aria-label="side view">'
            f'<rect x="34" width="{16 * sc}" height="100%" fill="{bg}"/>']
    front: dict[tuple[int, int], tuple[int, str]] = {}
    for (x, y, z), n in placed.items():
        if lo <= y <= hi:
            rank, colour = _colour(n)
            if (x, y) not in front or rank < front[(x, y)][0]:
                front[(x, y)] = (rank, colour)
    for (x, y), (rank, colour) in front.items():
        side.append(f'<rect x="{34 + x * sc}" y="{(hi - y) * sc}" width="{sc - 1}" height="{sc - 1}" fill="{colour}"/>')
    if surface is not None and lo <= surface <= hi:
        yy = (hi - surface + 1) * sc
        side.append(f'<line x1="34" x2="{34 + 16 * sc}" y1="{yy}" y2="{yy}" stroke="#d9f99d" stroke-dasharray="3 2"/>')
        side.append(f'<text x="0" y="{yy + 3}" font-size="9" fill="currentColor">ground</text>')
    side.append(f'<text x="0" y="9" font-size="9" fill="currentColor">y {hi}</text>')
    side.append(f'<text x="0" y="{rows * sc - 1}" font-size="9" fill="currentColor">y {lo}</text>')
    side.append("</svg>")
    return '<div class="views">' + "".join(top) + "".join(side) + "</div>"


def _storage_summary(dump: dict) -> str:
    names = [s[0] for s in dump["storage"]]
    shulkers = sum(1 for n in names if n.endswith("shulker_box"))
    chests = sum(1 for n in names if n in ("minecraft:chest", "minecraft:trapped_chest"))
    ender = sum(1 for n in names if n == "minecraft:ender_chest")
    return f"{shulkers} shulkers, {chests} chest blocks, {ender} ender chests"


def page(samples_per: int, model: Model | None, eval_dumps: list[dict], train_text: str, seed: int = 99) -> str:
    rng = random.Random(seed)
    per = {a.name: [] for a in prop.ARCHETYPES}
    for d in eval_dumps:
        per[d["archetype"]].append(d)

    def rate(dumps, test):
        return sum(1 for d in dumps if test(d)) / len(dumps) if dumps else 0.0

    rows = []
    for a in prop.ARCHETYPES:
        ds = per[a.name]
        want_base = a.label == "base"
        old = rate(ds, lambda d: prop.old_rule(d) == want_base)
        new = rate(ds, lambda d: (probability(model, features.extract(d)) >= model.threshold) == want_base) if model else None
        rows.append((a, len(ds), old, new))

    out = [f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Base hunter: prototype dataset for review</title>
<style>
:root {{ color-scheme: light dark; --bg:#fbfbfa; --fg:#1d1f21; --muted:#5f6670; --line:#d9dce1; --card:#fff;
        --good:#1e8e5a; --bad:#c2410c; }}
@media (prefers-color-scheme: dark) {{ :root {{ --bg:#15171a; --fg:#e8eaed; --muted:#9aa1ab; --line:#2c3036; --card:#1c1f23;
        --good:#4ade80; --bad:#fb923c; }} }}
body {{ margin:0; background:var(--bg); color:var(--fg); font:15px/1.55 system-ui, -apple-system, Segoe UI, sans-serif; }}
main {{ max-width:1080px; margin:0 auto; padding:28px 20px 60px; }}
h1 {{ font-size:26px; margin:0 0 4px; }} h2 {{ font-size:19px; margin:36px 0 10px; }} h3 {{ font-size:16px; margin:0 0 4px; }}
p, li {{ max-width:72ch; }} .muted {{ color:var(--muted); }}
table {{ border-collapse:collapse; width:100%; font-size:14px; }}
th, td {{ text-align:left; padding:7px 8px; border-bottom:1px solid var(--line); vertical-align:top; }}
th {{ font-weight:600; }} td.num {{ text-align:right; font-variant-numeric:tabular-nums; white-space:nowrap; }}
.tag {{ display:inline-block; padding:1px 8px; border-radius:10px; font-size:12px; font-weight:600; }}
.base {{ background:#1e8e5a22; color:var(--good); }} .not_base {{ background:#c2410c22; color:var(--bad); }}
.arch {{ border:1px solid var(--line); background:var(--card); border-radius:10px; padding:16px; margin:14px 0; }}
.samples {{ display:flex; flex-wrap:wrap; gap:18px; margin-top:10px; }}
.sample {{ font-size:12.5px; width:330px; }} .views {{ display:flex; gap:8px; align-items:flex-start; margin-bottom:6px; }}
.legend span {{ display:inline-flex; align-items:center; gap:5px; margin:0 12px 4px 0; font-size:13px; }}
.legend i {{ width:11px; height:11px; display:inline-block; border-radius:2px; }}
.q {{ border-left:3px solid var(--line); padding-left:12px; margin:12px 0; }}
pre {{ background:var(--card); border:1px solid var(--line); border-radius:8px; padding:10px; overflow:auto; font-size:12.5px; }}
</style></head><body><main>
<h1>Base hunter: prototype dataset for review</h1>
<p class="muted">Made-up chunks, built block by block from written definitions of what a base is and what is not.
Nothing here comes from 5b5t. Check whether each definition and its drawings match what you see on the server,
and whether each label is right. Wrong definitions make a wrong model, however well it trains.</p>

<h2>How to read the drawings</h2>
<p>Each example is one chunk (16 by 16 blocks). Left: seen from above, the most important block in each column.
Right: seen from the side, all 16 rows of the chunk squashed into one, height going up; the dashed line is the
ground. Natural terrain is the dark background; only blocks a player or a structure placed are drawn.</p>
<p class="legend">{"".join(f'<span><i style="background:{c}"></i>{html.escape(n)}</span>' for n, c, _ in COLOURS)}</p>

<h2>The definitions</h2>
<p>"Old rule" is what the Base Hunter reports today (5 shulkers, 5 double chests or 10 ender chests). "Trial model"
is a model trained on this dataset and tested on {len(eval_dumps)} fresh chunks it never saw. Both columns are the
share of that archetype's chunks the method gets right.</p>
<table><thead><tr><th>Archetype</th><th>Label</th><th>Definition</th><th class="num">Old rule</th>
<th class="num">Trial model</th></tr></thead><tbody>"""]
    for a, n, old, new in rows:
        out.append(f'<tr><td><a href="#{a.name}">{a.name.replace("_", " ")}</a></td>'
                   f'<td><span class="tag {a.label}">{"base" if a.label == "base" else "not a base"}</span></td>'
                   f'<td>{html.escape(a.rule)}</td><td class="num">{old:.0%}</td>'
                   f'<td class="num">{"" if new is None else f"{new:.0%}"}</td></tr>')
    out.append("</tbody></table>")
    if train_text:
        out.append(f"<p class='muted'>Trial training (Mojo trainer, its own test split):</p><pre>{html.escape(train_text)}</pre>")

    out.append("""<h2>Questions for you</h2>
<p>These decide labels. Answer them and the definitions change to match.</p>
<div class="q"><b>1. Looted or empty stashes.</b> The client cannot see inside a chest. A wall of 40 empty
shulkers looks exactly like a full one. Here every stash is a base. Is that what you want reported?</div>
<div class="q"><b>2. Ender chests.</b> Their contents belong to each player, so ender chests can't be raided.
Here they count only next to other storage. Should a chunk of only ender chests ever be a base, for example
an ender chest wall in someone's house?</div>
<div class="q"><b>3. A few shulkers on their own</b> (3 to 6, far apart, on the surface) are "not a base" here,
although the old rule reports 5 of them. Agree?</div>
<div class="q"><b>4. Small lived-in bases and farms</b> with only 3 to 9 chests are "base" here. The old rule
never reports them. Do you want those, or only big stashes?</div>
<div class="q"><b>5. What is missing?</b> Types of base, or of junk that gets reported, that you see on 5b5t
and that are not in the table: map-art storage, villager trading halls, portal camps, dupe stashes, highway
camps, ...</div>
""")

    out.append("<h2>Examples</h2>")
    for a in prop.ARCHETYPES:
        out.append(f'<div class="arch" id="{a.name}"><h3>{a.name.replace("_", " ")} '
                   f'<span class="tag {a.label}">{"base" if a.label == "base" else "not a base"}</span></h3>'
                   f'<p class="muted">{html.escape(a.rule)}</p><div class="samples">')
        for _ in range(samples_per):
            dump, b = prop.build_with_blocks(a, rng)
            verdict = ""
            if model:
                p = probability(model, features.extract(dump))
                verdict = f"Trial model: {p:.0%} base. "
            verdict += f"Old rule: {'reported' if prop.old_rule(dump) else 'not reported'}."
            where = "Nether" if a.dimension == -1 else "Overworld"
            out.append(f'<div class="sample">{_views(b)}<div>{html.escape(dump["note"])}. '
                       f'{_storage_summary(dump)}. {where}.<br><span class="muted">{verdict}</span></div></div>')
        out.append("</div></div>")
    out.append("</main></body></html>")
    return "".join(out)
