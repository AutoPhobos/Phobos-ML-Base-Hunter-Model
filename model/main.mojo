# Command line for the Mojo half.
#
#   mojo run -I model model/main.mojo init  [-o models/untrained.pbhm] [--hidden 64,32] [--seed 7]
#   mojo run -I model model/main.mojo info  <model.pbhm>
#   mojo run -I model model/main.mojo train <data.pbhd> -o <model.pbhm> [--hidden 64,32] [--epochs 200]
#                                     [--batch 32] [--lr 0.001] [--l2 0.0001] [--patience 20] [--seed 7]
#                                     [--pos-weight 0 (auto)] [--threshold 0 (tune on validation)]
#   mojo run -I model model/main.mojo predict <model.pbhm> <data.pbhd> [--out probs.txt]
#   mojo run -I model model/main.mojo gradcheck

from std.math import sqrt
from std.random import random_float64, seed
from std.sys import argv

from data import Dataset, load_dataset
from mlp import MLP, load_model, sigmoid
from train import TrainConfig, evaluate, loss_and_grad, train

# Must match phobos_ml/features.py (checked by tests/test_pipeline.py).
comptime SCHEMA_VERSION = 1
comptime N_FEATURES = 71


def usage() raises:
    raise Error("usage: main.mojo init | info <model> | train <data> -o <model> | predict <model> <data> | gradcheck")


def option(args: List[String], name: String, default: String) -> String:
    for i in range(len(args) - 1):
        if args[i] == name:
            return args[i + 1]
    return default


def positional(args: List[String], index: Int) raises -> String:
    """The index-th argument that is neither an option nor an option's value."""
    var seen = 0
    var i = 0
    while i < len(args):
        if args[i].startswith("-"):
            i += 2
            continue
        if seen == index:
            return args[i]
        seen += 1
        i += 1
    usage()
    return ""


def layer_sizes(inputs: Int, hidden: String) raises -> List[Int]:
    var sizes = List[Int]()
    sizes.append(inputs)
    for part in hidden.split(","):
        var n = Int(String(part))
        if n < 1:
            raise Error("hidden layer sizes must be positive")
        sizes.append(n)
    sizes.append(1)
    return sizes^


def sizes_text(sizes: List[Int]) -> String:
    var s = String("")
    for i in range(len(sizes)):
        if i > 0:
            s += " -> "
        s += String(sizes[i])
    return s


def cmd_init(args: List[String]) raises:
    var out = option(args, "-o", "models/untrained.pbhm")
    seed(Int(option(args, "--seed", "7")))
    var model = MLP(layer_sizes(N_FEATURES, option(args, "--hidden", "64,32")), SCHEMA_VERSION)
    model.init_he()
    model.save(out)
    print(out + ": untrained,", sizes_text(model.sizes), ",", model.n_params(), "parameters, schema", SCHEMA_VERSION)


def cmd_info(args: List[String]) raises:
    var path = positional(args, 0)
    var model = load_model(path)
    print(path + ":", sizes_text(model.sizes), ",", model.n_params(), "parameters, schema", model.schema, ", threshold", model.threshold)


def cmd_train(args: List[String]) raises:
    var data = load_dataset(positional(args, 0))
    if data.schema != SCHEMA_VERSION:
        raise Error("dataset is feature schema " + String(data.schema) + ", this build is " + String(SCHEMA_VERSION))
    var out = option(args, "-o", "")
    if out == "":
        usage()
    seed(Int(option(args, "--seed", "7")))
    var cfg = TrainConfig()
    cfg.epochs = Int(option(args, "--epochs", "200"))
    cfg.batch = Int(option(args, "--batch", "32"))
    cfg.lr = Float32(atof(option(args, "--lr", "0.001")))
    cfg.l2 = Float32(atof(option(args, "--l2", "0.0001")))
    cfg.patience = Int(option(args, "--patience", "20"))
    cfg.pos_weight = Float32(atof(option(args, "--pos-weight", "0")))
    cfg.threshold = Float32(atof(option(args, "--threshold", "0")))
    var model = MLP(layer_sizes(data.cols, option(args, "--hidden", "64,32")), data.schema)
    model.init_he()
    print("dataset:", data.rows, "chunks,", data.positives(), "bases,", data.cols, "features | model", sizes_text(model.sizes))
    train(model, data, cfg)
    model.save(out)
    print("saved", out)


def cmd_predict(args: List[String]) raises:
    var model = load_model(positional(args, 0))
    var data = load_dataset(positional(args, 1))
    if data.schema != model.schema or data.cols != model.sizes[0]:
        raise Error("model and dataset disagree on the features")
    var out = option(args, "--out", "")
    var ws = model.workspace()
    var text = String("")
    for r in range(data.rows):
        var p = sigmoid(model.forward(ws, data.x, r * data.cols))
        text += String(p) + "\n"
    if out != "":
        with open(out, "w") as f:
            f.write(text)
    var rows = List[Int]()
    for r in range(data.rows):
        rows.append(r)
    print(data.rows, "chunks at threshold", model.threshold, ":", evaluate(model, data, rows, model.threshold, 1.0).text())


def cmd_gradcheck() raises:
    """Backpropagation against finite differences, on a small random net and random data."""
    seed(3)
    var sizes = List[Int]()
    sizes.append(6)
    sizes.append(5)
    sizes.append(4)
    sizes.append(1)
    var model = MLP(sizes, 0)
    model.init_he()
    for k in range(len(model.params)):
        model.params[k] += Float32(random_float64(-0.1, 0.1))
    var rows = 8
    var data = Dataset(0, rows, 6)
    for k in range(rows * 6):
        data.x[k] = Float32(random_float64(-2.0, 2.0))
    for r in range(rows):
        data.y[r] = 1.0 if r % 3 == 0 else 0.0

    var ws = model.workspace()
    var grad = List[Float32](length=model.n_params(), fill=0.0)
    for r in range(rows):
        var z = model.forward(ws, data.x, r * 6)
        model.backward(ws, loss_and_grad(z, data.y[r], 2.0)[1], grad)

    var worst = 0.0
    var bad = 0
    var eps: Float32 = 1e-3
    for k in range(model.n_params()):
        var keep = model.params[k]
        model.params[k] = keep + eps
        var up = 0.0
        for r in range(rows):
            up += Float64(loss_and_grad(model.forward(ws, data.x, r * 6), data.y[r], 2.0)[0])
        model.params[k] = keep - eps
        var down = 0.0
        for r in range(rows):
            down += Float64(loss_and_grad(model.forward(ws, data.x, r * 6), data.y[r], 2.0)[0])
        model.params[k] = keep
        var numeric = (up - down) / (2.0 * Float64(eps))
        var analytic = Float64(grad[k])
        var err = abs(numeric - analytic) / max(1e-3, abs(numeric) + abs(analytic))
        if err > 0.01:
            bad += 1
            print("  parameter", k, "numeric", numeric, "analytic", analytic)
        if err > worst:
            worst = err
    print("gradcheck:", model.n_params(), "parameters, worst relative error", worst, ",", bad, "above 0.01")
    if worst > 0.05:
        raise Error("gradcheck failed")
    print("gradcheck passed")


def main() raises:
    var raw = argv()
    var args = List[String]()
    for i in range(1, len(raw)):
        args.append(String(raw[i]))
    if len(args) == 0:
        usage()
    var cmd = args[0]
    var rest = List[String]()
    for i in range(1, len(args)):
        rest.append(args[i])
    if cmd == "init":
        cmd_init(rest)
    elif cmd == "info":
        cmd_info(rest)
    elif cmd == "train":
        cmd_train(rest)
    elif cmd == "predict":
        cmd_predict(rest)
    elif cmd == "gradcheck":
        cmd_gradcheck()
    else:
        usage()
