"""A review page for the prototype dataset: the labelling rule, every scene with drawn examples, and how a trial
model did.

One self-contained HTML file, inline SVG, no scripts from anywhere.
"""

from __future__ import annotations

import html
import random

from . import features, prop, rule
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
        base = rate(ds, lambda d: d["label"] == "base")
        old = rate(ds, lambda d: prop.old_rule(d) == (d["label"] == "base"))
        new = rate(ds, lambda d: (probability(model, features.extract(d)) >= model.threshold) == (d["label"] == "base")) if model else None
        mix: dict[str, int] = {}
        for d in ds:
            mix[d["signals"]] = mix.get(d["signals"], 0) + 1
        mix_text = ", ".join(f"{k} {v / len(ds):.0%}" for k, v in sorted(mix.items(), key=lambda kv: -kv[1])[:4]) if ds else ""
        rows.append((a, len(ds), base, old, new, mix_text))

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
.unsure {{ background:#8884; color:var(--muted); }} code {{ font-size:13px; }}
.arch {{ border:1px solid var(--line); background:var(--card); border-radius:10px; padding:16px; margin:14px 0; }}
.samples {{ display:flex; flex-wrap:wrap; gap:18px; margin-top:10px; }}
.sample {{ font-size:12.5px; width:330px; }} .views {{ display:flex; gap:8px; align-items:flex-start; margin-bottom:6px; }}
.legend span {{ display:inline-flex; align-items:center; gap:5px; margin:0 12px 4px 0; font-size:13px; }}
.legend i {{ width:11px; height:11px; display:inline-block; border-radius:2px; }}
.q {{ border-left:3px solid var(--line); padding-left:12px; margin:12px 0; }}
pre {{ background:var(--card); border:1px solid var(--line); border-radius:8px; padding:10px; overflow:auto; font-size:12.5px; }}
</style></head><body><main>
<h1>Base hunter: prototype dataset v2 for review</h1>
<p class="muted">Made-up chunks, built block by block from written definitions of what a base is and what is not.
Nothing here comes from 5b5t. <b>New in v2:</b> the label no longer comes from what kind of scene I meant to build.
It comes from your answers, as a rule that looks only at the finished chunk - so two chunks that look the same
always get the same label, and the model can see everything the label depends on.</p>

<h2>The rule</h2>
<p>Three signals, each yes or no:</p>
<table><tbody>
<tr><td><b>P</b> placement</td><td>Storage placed like a stash: at least {rule.P_FACE_GROUP} storage blocks touching
face to face in one group (a wall, a row, a packed cell), or at least {rule.P_LOOSE_GROUP} linked with at most one
block of gap between neighbours (a messy heap).</td></tr>
<tr><td><b>M</b> combination</td><td>More than one kind of storage: chests, shulkers, ender chests, with at least
{rule.M_SECOND_KIND} of the second most common kind. Lots of one kind is not a combination.</td></tr>
<tr><td><b>U</b> uncommon blocks</td><td>Blocks that do not generate in that dimension: at least {rule.U_OBSIDIAN}
obsidian, or at least {rule.U_OTHER} of the list below. Overworld: bed, furnace, crafting table, enchanting table,
anvil, brewing stand, beacon, hopper, glowstone, netherrack, quartz, concrete, wool, glass, stained glass, sea
lantern, end stone, purpur, redstone parts, ore blocks and more. Not counted, because world generation places
them: bookshelves, stone bricks, planks, cobblestone, torches, terracotta, TNT, crops, glass panes, rails. A
few obsidian (up to 12, where cave water met lava) is natural. Nether: Overworld blocks - stone, cobblestone,
glass, planks, wool, bed, crafting table, furnace and so on.</td></tr>
</tbody></table>
<p>Chance of a base, by how many signals a chunk has:</p>
<table><thead><tr><th>Signals</th><th class="num">0</th><th class="num">1</th><th class="num">2</th><th class="num">3</th></tr></thead>
<tbody><tr><td>Chance of a base</td>{"".join(f'<td class="num">{p:.0%}</td>' for p in rule.PROBABILITY)}</tr></tbody></table>
<p>Reported at {rule.REPORT_AT:.0%} or more, so <b>only chunks with all three are reported</b>. The model learns the
chance itself, not just yes or no. In every example below, <code>PMU</code> means all three,
<code>P-U</code> placement and uncommon but no combination, and so on.</p>
<p>Also from your answers: empty or looted stashes count the same (the client cannot see inside anyway);
lone shulkers are not a base; every made-up chunk is at least 5000 blocks from both axes, which the bot will
skip later.</p>

<h2>How to read the drawings</h2>
<p>Each example is one chunk (16 by 16 blocks). Left: seen from above, the most important block in each column.
Right: seen from the side, all 16 rows of the chunk squashed into one, height going up; the dashed line is the
ground. Natural terrain is the dark background; only blocks a player or a structure placed are drawn.</p>
<p class="legend">{"".join(f'<span><i style="background:{c}"></i>{html.escape(n)}</span>' for n, c, _ in COLOURS)}</p>

<h2>The scenes</h2>
<p>The scenes are what I build; the rule labels them. "Meant as" is what I had in mind when I wrote the scene,
"Reported" the share of its chunks the rule labels a base, "Signals" the most common signal sets.
"Old rule" is what the Base Hunter reports today (5 shulkers, 5 double chests or 10 ender chests) and "Trial
model" a model trained on this dataset; both are the share of {len(eval_dumps)} fresh chunks where they agree with
the rule.</p>
<table><thead><tr><th>Scene</th><th>Meant as</th><th>Definition</th><th class="num">Reported</th><th>Signals</th>
<th class="num">Old rule</th><th class="num">Trial model</th></tr></thead><tbody>"""]
    for a, n, base, old, new, mix_text in rows:
        meant = {"base": "base", "not_base": "not a base"}.get(a.typical, "unsure")
        out.append(f'<tr><td><a href="#{a.name}">{a.name.replace("_", " ")}</a></td>'
                   f'<td><span class="tag {a.typical}">{meant}</span></td>'
                   f'<td>{html.escape(a.rule)}</td><td class="num">{base:.0%}</td><td><code>{html.escape(mix_text)}</code></td>'
                   f'<td class="num">{old:.0%}</td>'
                   f'<td class="num">{"" if new is None else f"{new:.0%}"}</td></tr>')
    out.append("</tbody></table>")
    if train_text:
        out.append(f"<p class='muted'>Trial training (Mojo trainer, its own test split):</p><pre>{html.escape(train_text)}</pre>")

    out.append("""<h2>Questions for you</h2>
<p>Your answers decided everything above. These are the places where they leave a gap.</p>
<div class="q"><b>1. Two strong signals.</b> With the numbers above, a chunk needs all three signals to be
reported. That leaves out some things that look like bases to me:
<ul><li><a href="#stash_wall">stash walls</a> in a stone or cobblestone room, with no obsidian
(<code>PM-</code>) - about three in four of them;</li>
<li><a href="#chest_room">chest rooms</a>: rows of double chests and nothing else in storage (<code>P-U</code>, or
<code>P--</code> in a stone-brick room) - all of them, even 90 chest blocks;</li>
<li><a href="#farm_base">farms</a> feeding chests, with only one ender chest beside them (<code>P-U</code>) - all of them;</li>
<li><a href="#shulker_wall_bare">a neat wall of only shulkers</a> in an obsidian room (<code>P-U</code>);</li>
<li><a href="#plain_cluster">chests and shulkers heaped together</a> with nothing else built (<code>PM-</code>).</li></ul>
Should any of these be reported? If yes, the easiest change is to raise two signals from 60% to over 70%
- but then an <a href="#ender_chest_spam">ender chest spam</a> chunk next to some obsidian (<code>P-U</code>) would be reported too.
The other way is to make placement count more when it is very neat or very big (say a wall of 10 or more).</div>
<div class="q"><b>2. One kind, neatly placed.</b> You said spam placing one kind is not a base. Is a
<i>neat</i> row or wall of one kind (only double chests, only shulkers) spam, or does neat placement make it a stash?</div>
<div class="q"><b>3. The numbers.</b> All three = 92%, two = 60%, one = 12%, none = 3%. Do they feel right?</div>
<div class="q"><b>4. Highways.</b> Should the 5000-block skip cover the diagonal highways too, or only the
four axes?</div>
<div class="q"><b>5. Cobblestone and stone bricks.</b> They are left out of the uncommon list because dungeons,
villages and strongholds generate them. Underground, a cobblestone room is usually a player's. Count it
when it is not next to mossy cobblestone or a spawner?</div>
""")

    out.append("<h2>Examples</h2>")
    for a in prop.ARCHETYPES:
        meant = {"base": "meant as a base", "not_base": "meant as not a base"}.get(a.typical, "unsure")
        out.append(f'<div class="arch" id="{a.name}"><h3>{a.name.replace("_", " ")} '
                   f'<span class="tag {a.typical}">{meant}</span></h3>'
                   f'<p class="muted">{html.escape(a.rule)}</p><div class="samples">')
        for _ in range(samples_per):
            dump, b = prop.build_with_blocks(a, rng)
            verdict = (f'<span class="tag {dump["label"]}">{"reported" if dump["label"] == "base" else "not reported"}</span> '
                       f'signals <code>{dump["signals"]}</code>, chance {dump["label_p"]:.0%}. ')
            if model:
                p = probability(model, features.extract(dump))
                verdict += f"Trial model: {p:.0%}. "
            verdict += f"Old rule: {'reported' if prop.old_rule(dump) else 'not reported'}."
            where = "Nether" if a.dimension == -1 else "Overworld"
            out.append(f'<div class="sample">{_views(b)}<div>{html.escape(dump["note"])}. '
                       f'{_storage_summary(dump)}. {where}.<br>{verdict}</div></div>')
        out.append("</div></div>")
    out.append("</main></body></html>")
    return "".join(out)
