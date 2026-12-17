# Training: mini-batch Adam on class-weighted binary cross-entropy, early stopping on a
# validation split, decision threshold chosen on that split, quality reported on a third
# split the trainer never looked at.

from std.math import sqrt
from std.random import random_ui64

from data import Dataset, POSITIVE_AT
from mlp import MLP, sigmoid, softplus


struct TrainConfig(Copyable, Movable):
    var epochs: Int
    var batch: Int
    var lr: Float32
    var l2: Float32
    var patience: Int
    var val_fraction: Float64
    var test_fraction: Float64
    var pos_weight: Float32  # <= 0: balance the classes automatically
    var threshold: Float32  # > 0: use this decision threshold instead of tuning one
    var quiet: Bool

    def __init__(out self):
        self.epochs = 200
        self.batch = 32
        self.lr = 0.001
        self.l2 = 0.0001
        self.patience = 20
        self.val_fraction = 0.15
        self.test_fraction = 0.15
        self.pos_weight = 0.0
        self.threshold = 0.0
        self.quiet = False


struct Metrics(Copyable, Movable):
    var loss: Float64
    var tp: Int
    var fp: Int
    var tn: Int
    var fn_: Int

    def __init__(out self):
        self.loss = 0.0
        self.tp = 0
        self.fp = 0
        self.tn = 0
        self.fn_ = 0

    def precision(self) -> Float64:
        return Float64(self.tp) / Float64(self.tp + self.fp) if self.tp + self.fp > 0 else 0.0

    def recall(self) -> Float64:
        return Float64(self.tp) / Float64(self.tp + self.fn_) if self.tp + self.fn_ > 0 else 0.0

    def f1(self) -> Float64:
        var p = self.precision()
        var r = self.recall()
        return 2.0 * p * r / (p + r) if p + r > 0 else 0.0

    def text(self) -> String:
        return (
            "loss " + String(self.loss) + ", precision " + String(self.precision()) + ", recall "
            + String(self.recall()) + ", F1 " + String(self.f1()) + " (tp " + String(self.tp) + ", fp "
            + String(self.fp) + ", tn " + String(self.tn) + ", fn " + String(self.fn_) + ")"
        )


def shuffled(n: Int) -> List[Int]:
    var idx = List[Int](capacity=n)
    for i in range(n):
        idx.append(i)
    for i in range(n - 1, 0, -1):
        var j = Int(random_ui64(0, UInt64(i)))
        var t = idx[i]
        idx[i] = idx[j]
        idx[j] = t
    return idx^


def loss_and_grad(z: Float32, y: Float32, pos_weight: Float32) -> Tuple[Float32, Float32]:
    """Binary cross-entropy on a logit with the positive term weighted: (loss, d loss / d logit).
    y may be any probability (a soft label); for y = 0 or 1 this is plain weighted BCE."""
    var loss = pos_weight * y * softplus(-z) + (1.0 - y) * softplus(z)
    var grad = pos_weight * y * (sigmoid(z) - 1.0) + (1.0 - y) * sigmoid(z)
    return (loss, grad)


def evaluate(model: MLP, data: Dataset, rows: List[Int], threshold: Float32, pos_weight: Float32) -> Metrics:
    var m = Metrics()
    var ws = model.workspace()
    for r in rows:
        var z = model.forward(ws, data.x, r * data.cols)
        var y = data.y[r]
        m.loss += Float64(loss_and_grad(z, y, pos_weight)[0])
        var p = sigmoid(z)
        var predicted = p >= threshold
        var actual = y >= POSITIVE_AT
        if predicted and actual:
            m.tp += 1
        elif predicted:
            m.fp += 1
        elif actual:
            m.fn_ += 1
        else:
            m.tn += 1
    if len(rows) > 0:
        m.loss /= Float64(len(rows))
    return m^


def best_threshold(model: MLP, data: Dataset, rows: List[Int]) -> Float32:
    """The threshold with the best F1 on these rows. Ties go to higher precision (fewer false reports), then to the one nearest 0.5."""
    var best_t: Float32 = 0.5
    var best_f1 = -1.0
    var best_p = -1.0
    for step in range(5, 100):
        var t = Float32(step) / 100.0
        var m = evaluate(model, data, rows, t, 1.0)
        var f1 = m.f1()
        var p = m.precision()
        var tie = abs(f1 - best_f1) <= 1e-9
        var better_tie = tie and (p > best_p + 1e-9 or (abs(p - best_p) <= 1e-9 and abs(t - 0.5) < abs(best_t - 0.5)))
        if f1 > best_f1 + 1e-9 or better_tie:
            best_f1 = f1
            best_p = p
            best_t = t
    return best_t


def train(mut model: MLP, data: Dataset, cfg: TrainConfig) raises:
    if data.cols != model.sizes[0]:
        raise Error("dataset has " + String(data.cols) + " features, model wants " + String(model.sizes[0]))
    if data.rows < 10:
        raise Error("need at least 10 labelled chunks, have " + String(data.rows))

    # Three disjoint splits from one shuffle.
    var order = shuffled(data.rows)
    var n_test = Int(Float64(data.rows) * cfg.test_fraction)
    var n_val = Int(Float64(data.rows) * cfg.val_fraction)
    var test_rows = List[Int]()
    var val_rows = List[Int]()
    var train_rows = List[Int]()
    for k in range(data.rows):
        if k < n_test:
            test_rows.append(order[k])
        elif k < n_test + n_val:
            val_rows.append(order[k])
        else:
            train_rows.append(order[k])

    # Input normalisation from the training split only.
    var cols = data.cols
    for i in range(cols):
        var s = 0.0
        for r in train_rows:
            s += Float64(data.x[r * cols + i])
        var mean = s / Float64(len(train_rows))
        var v = 0.0
        for r in train_rows:
            var dlt = Float64(data.x[r * cols + i]) - mean
            v += dlt * dlt
        var sd = sqrt(v / Float64(len(train_rows)))
        model.mean[i] = Float32(mean)
        model.std[i] = Float32(sd) if sd > 1e-6 else 1.0

    var positives = 0
    for r in train_rows:
        if data.y[r] >= POSITIVE_AT:
            positives += 1
    var pos_weight = cfg.pos_weight
    if pos_weight <= 0:
        pos_weight = Float32(len(train_rows) - positives) / Float32(positives) if positives > 0 else 1.0
    if not cfg.quiet:
        print(
            "train", len(train_rows), "( bases", positives, ") val", len(val_rows), "test", len(test_rows),
            "| positive weight", pos_weight,
        )

    var n = model.n_params()
    var grad = List[Float32](length=n, fill=0.0)
    var m1 = List[Float32](length=n, fill=0.0)
    var m2 = List[Float32](length=n, fill=0.0)
    var decay = List[Bool](length=n, fill=False)
    for k in range(n):
        decay[k] = model.is_weight(k)
    var best = model.params.copy()
    var best_loss = Float64.max
    var since_best = 0
    var t = 0
    var b1: Float32 = 0.9
    var b2: Float32 = 0.999
    var ws = model.workspace()

    for epoch in range(cfg.epochs):
        var idx = shuffled(len(train_rows))
        var start = 0
        var train_loss = 0.0
        while start < len(idx):
            var end = min(start + cfg.batch, len(idx))
            for k in range(n):
                grad[k] = 0.0
            for k in range(start, end):
                var r = train_rows[idx[k]]
                var z = model.forward(ws, data.x, r * cols)
                var lg = loss_and_grad(z, data.y[r], pos_weight)
                train_loss += Float64(lg[0])
                model.backward(ws, lg[1], grad)
            var count = Float32(end - start)
            t += 1
            var c1 = 1.0 - b1 ** Float32(t)
            var c2 = 1.0 - b2 ** Float32(t)
            for k in range(n):
                var g = grad[k] / count
                if decay[k]:
                    g += cfg.l2 * model.params[k]
                m1[k] = b1 * m1[k] + (1.0 - b1) * g
                m2[k] = b2 * m2[k] + (1.0 - b2) * g * g
                model.params[k] -= cfg.lr * (m1[k] / c1) / (sqrt(m2[k] / c2) + 1e-8)
            start = end

        var val = evaluate(model, data, val_rows, 0.5, pos_weight)
        if val.loss < best_loss - 1e-6:
            best_loss = val.loss
            best = model.params.copy()
            since_best = 0
        else:
            since_best += 1
        if not cfg.quiet and (epoch % 10 == 0 or since_best == 0):
            print("epoch", epoch, "train loss", train_loss / Float64(len(train_rows)), "val loss", val.loss)
        if since_best >= cfg.patience:
            if not cfg.quiet:
                print("no better validation loss for", cfg.patience, "epochs, stopping at epoch", epoch)
            break

    model.params = best^
    if cfg.threshold > 0:
        model.threshold = cfg.threshold
        if not cfg.quiet:
            print("threshold (fixed):", model.threshold)
    else:
        model.threshold = best_threshold(model, data, val_rows)
        if not cfg.quiet:
            print("threshold (best F1 on validation):", model.threshold)
    if not cfg.quiet:
        print("validation:", evaluate(model, data, val_rows, model.threshold, pos_weight).text())
        print("test (never trained or tuned on):", evaluate(model, data, test_rows, model.threshold, pos_weight).text())
