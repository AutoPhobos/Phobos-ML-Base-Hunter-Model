"""Command line for the Python half. ``python -m phobos_ml --help``."""

from __future__ import annotations

import argparse
import json
import os
import sys

from . import features, formats, model_ref, prop, rule, synthetic


def _read_dumps(paths: list[str]):
    for path in paths:
        with open(path, encoding="utf-8") as f:
            for number, line in enumerate(f, 1):
                line = line.strip()
                if not line:
                    continue
                try:
                    yield path, number, json.loads(line)
                except json.JSONDecodeError as e:
                    raise SystemExit(f"{path}:{number}: not JSON: {e}")


def _key(obj: dict) -> tuple:
    cx, cz = obj["chunk"]
    return (obj.get("server", ""), int(obj.get("dimension", 0)), int(cx), int(cz))


def collect(paths: list[str]) -> tuple[list[dict], int]:
    """Dumps and label records (the client's chunks.jsonl and labels.jsonl, in any order and mix) joined:
    the newest dump of each chunk, carrying the newest label given for it. Returns (dumps, label records read)."""
    newest: dict[tuple, dict] = {}
    labels: dict[tuple, str | None] = {}
    label_records = 0
    for path, number, obj in _read_dumps(paths):
        if "labelOf" in obj:
            labels[_key(obj["labelOf"])] = obj.get("label")
            label_records += 1
            continue
        key = _key(obj)
        old = newest.get(key)
        if old is None or obj.get("seenAt", 0) >= old.get("seenAt", 0):
            newest[key] = obj
    dumps = []
    for key, dump in newest.items():
        if key in labels:
            dump = dict(dump, label=labels[key])
            dump.pop("label_p", None)  # a label given in game replaces any computed one
        dumps.append(dump)
    return dumps, label_records


def cmd_build(args) -> None:
    rows, labels = [], []
    skipped = 0
    kinds = set()
    dumps, label_records = collect(args.dumps)
    for dump in dumps:
        label = features.label_of(dump)
        if label is None:
            skipped += 1
            continue
        kinds.add(bool(dump.get("synthetic")))
        rows.append(features.extract(dump))
        labels.append(label)
    if len(kinds) > 1:
        raise SystemExit("refusing to mix synthetic and real dumps in one dataset")
    if not rows:
        raise SystemExit("no labelled dumps")
    formats.write_dataset(args.output, features.SCHEMA_VERSION, rows, labels)
    bases = sum(1 for v in labels if v >= rule.REPORT_AT)
    print(f"{args.output}: {len(rows)} chunks ({bases} bases, {len(rows) - bases} not), "
          f"{features.N_FEATURES} features, {skipped} unlabelled skipped, {label_records} label records read")


def cmd_predict(args) -> None:
    model = formats.read_model(args.model)
    if model.schema != features.SCHEMA_VERSION:
        raise SystemExit(f"model is for feature schema {model.schema}, this code computes {features.SCHEMA_VERSION}")
    for path, number, dump in _read_dumps(args.dumps):
        p = model_ref.probability(model, features.extract(dump))
        verdict = "BASE" if p >= model.threshold else "no"
        cx, cz = dump["chunk"]
        print(f"{path}:{number} chunk {cx} {cz}: p={p:.4f} {verdict} (label {dump.get('label')})")


def cmd_vector(args) -> None:
    for path, number, dump in _read_dumps(args.dumps):
        print(json.dumps({"chunk": dump["chunk"], "features": features.extract(dump)}))


def cmd_schema(args) -> None:
    doc = {
        "schema": features.SCHEMA_VERSION,
        "count": features.N_FEATURES,
        "features": [{"index": i, "name": n, "description": d} for i, (n, d) in enumerate(features.FEATURES)],
    }
    text = json.dumps(doc, indent=2) + "\n"
    if args.output == "-":
        sys.stdout.write(text)
    else:
        with open(args.output, "w", encoding="utf-8") as f:
            f.write(text)
        print(f"{args.output}: {features.N_FEATURES} features, schema {features.SCHEMA_VERSION}")


def cmd_synthetic(args) -> None:
    with open(args.output, "w", encoding="utf-8") as f:
        for dump in synthetic.generate(args.count, args.seed, args.bases):
            f.write(json.dumps(dump, separators=(",", ":")) + "\n")
    print(f"{args.output}: {args.count} synthetic dumps (seed {args.seed}) - for testing only")


def cmd_prop(args) -> None:
    dumps = prop.generate(args.count, args.seed)
    with open(args.output, "w", encoding="utf-8") as f:
        for dump in dumps:
            f.write(json.dumps(dump, separators=(",", ":")) + "\n")
    bases = sum(1 for d in dumps if d["label"] == "base")
    print(f"{args.output}: {len(dumps)} prototype chunks ({bases} bases, {len(dumps) - bases} not), "
          f"{len(prop.ARCHETYPES)} archetypes, seed {args.seed}")


def cmd_parity(args) -> None:
    """The client's baseModelCheck file: fixtures and prototype chunks with this code's features, the model's
    chance and the rule's signals (which the client's Discord report explains)."""
    model = formats.read_model(args.model)
    dumps = [json.loads(line) for line in open(os.path.join(os.path.dirname(__file__), "..", "data", "fixtures", "chunks-v1.jsonl"))]
    dumps += prop.generate(args.count, args.seed)[:args.count]
    keep = ("format", "server", "dimension", "chunk", "seenAt", "blocks", "storage", "entities", "heightmap")
    with open(args.output, "w", encoding="utf-8") as f:
        for dump in dumps:
            dump = {k: v for k, v in dump.items() if k in keep}
            vec = features.extract(dump)
            sig = rule.signals(dump)
            explained = {"signals": sig.short(), "p": sig.probability, "face": sig.face_group, "loose": sig.loose_group,
                         "row": sig.row, "obsidian": sig.obsidian, "other": sig.uncommon_other, "room": sig.room}
            f.write(json.dumps({"dump": dump, "features": vec, "p": model_ref.probability(model, vec), "rule": explained},
                               separators=(",", ":")) + "\n")
    print(f"{args.output}: {len(dumps)} chunks with reference features and chances for {args.model}")


def cmd_review(args) -> None:
    from . import review
    model = formats.read_model(args.model) if args.model else None
    eval_dumps = prop.generate(args.eval, args.seed)
    train_text = ""
    if args.train_log:
        with open(args.train_log, encoding="utf-8") as f:
            train_text = "\n".join(line.rstrip() for line in f if line.startswith(("dataset", "train ", "threshold", "validation", "test")))
    with open(args.output, "w", encoding="utf-8") as f:
        f.write(review.page(args.samples, model, eval_dumps, train_text))
    print(f"{args.output}: review page, {args.samples} drawn examples per archetype, {len(eval_dumps)} chunks scored")


def main() -> None:
    p = argparse.ArgumentParser(prog="python -m phobos_ml")
    sub = p.add_subparsers(dest="cmd", required=True)

    pa = sub.add_parser("parity", help="the client's baseModelCheck file for a model")
    pa.add_argument("--model", required=True)
    pa.add_argument("-n", "--count", type=int, default=40)
    pa.add_argument("--seed", type=int, default=11)
    pa.add_argument("-o", "--output", required=True)
    pa.set_defaults(fn=cmd_parity)

    b = sub.add_parser("build", help="chunk dumps and label files (.jsonl) -> dataset (.pbhd) for the Mojo trainer")
    b.add_argument("dumps", nargs="+")
    b.add_argument("-o", "--output", required=True)
    b.set_defaults(fn=cmd_build)

    r = sub.add_parser("predict", help="score chunk dumps with a model, in plain Python")
    r.add_argument("model")
    r.add_argument("dumps", nargs="+")
    r.set_defaults(fn=cmd_predict)

    v = sub.add_parser("vector", help="print the feature vector of each dump as JSON")
    v.add_argument("dumps", nargs="+")
    v.set_defaults(fn=cmd_vector)

    s = sub.add_parser("schema", help="write the feature list as JSON")
    s.add_argument("-o", "--output", default="schema/features-v1.json")
    s.set_defaults(fn=cmd_schema)

    g = sub.add_parser("synthetic", help="made-up dumps for testing the pipeline")
    g.add_argument("-n", "--count", type=int, default=2000)
    g.add_argument("--seed", type=int, default=1)
    g.add_argument("--bases", type=float, default=0.3, help="fraction that are bases")
    g.add_argument("-o", "--output", required=True)
    g.set_defaults(fn=cmd_synthetic)

    pp = sub.add_parser("prop", help="the prototype dataset, built from the archetype definitions")
    pp.add_argument("-n", "--count", type=int, default=6000)
    pp.add_argument("--seed", type=int, default=1)
    pp.add_argument("-o", "--output", required=True)
    pp.set_defaults(fn=cmd_prop)

    rv = sub.add_parser("review", help="an HTML page with every definition, drawn examples and per-archetype scores")
    rv.add_argument("-o", "--output", required=True)
    rv.add_argument("--model", help="a model trained on the prototype dataset, to score")
    rv.add_argument("--train-log", help="the trainer's output, quoted on the page")
    rv.add_argument("--samples", type=int, default=3)
    rv.add_argument("--eval", type=int, default=3000, help="fresh chunks to score per method")
    rv.add_argument("--seed", type=int, default=2, help="seed of the fresh chunks; differ from the training seed")
    rv.set_defaults(fn=cmd_review)

    args = p.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
