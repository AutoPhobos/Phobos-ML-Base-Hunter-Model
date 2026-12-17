# The network: a small multilayer perceptron, ReLU hidden layers, one sigmoid output.
#
# All parameters live in one flat list (`params`), each layer's weights row-major
# [out][in] followed by its biases, so gradients and the Adam moments can use the
# same layout and the same index arithmetic.

from std.math import exp, log, sqrt
from std.random import randn_float64

from binio import Reader, put_f32, put_magic, put_u32, read_file, write_file

comptime MODEL_FORMAT = 1


def sigmoid(z: Float32) -> Float32:
    if z >= 0:
        return 1.0 / (1.0 + exp(-z))
    var e = exp(z)
    return e / (1.0 + e)


def softplus(z: Float32) -> Float32:
    """log(1 + e^z), without overflow."""
    var a = z if z > 0 else -z
    return (z if z > 0 else 0.0) + log(1.0 + exp(-a))


struct Workspace(Movable):
    """Per-sample scratch: activations, pre-activations and deltas for every layer."""

    var a: List[Float32]
    var z: List[Float32]
    var d: List[Float32]

    def __init__(out self, total: Int):
        self.a = List[Float32](length=total, fill=0.0)
        self.z = List[Float32](length=total, fill=0.0)
        self.d = List[Float32](length=total, fill=0.0)


struct MLP(Movable):
    var schema: Int
    var sizes: List[Int]
    var threshold: Float32
    var mean: List[Float32]
    var std: List[Float32]
    var params: List[Float32]
    var w_off: List[Int]
    var b_off: List[Int]
    var a_off: List[Int]

    def __init__(out self, sizes: List[Int], schema: Int):
        self.schema = schema
        self.sizes = sizes.copy()
        self.threshold = 0.5
        self.mean = List[Float32](length=sizes[0], fill=0.0)
        self.std = List[Float32](length=sizes[0], fill=1.0)
        self.w_off = List[Int]()
        self.b_off = List[Int]()
        self.a_off = List[Int]()
        var n = 0
        for l in range(len(sizes) - 1):
            self.w_off.append(n)
            n += sizes[l + 1] * sizes[l]
            self.b_off.append(n)
            n += sizes[l + 1]
        self.params = List[Float32](length=n, fill=0.0)
        var a = 0
        for l in range(len(sizes)):
            self.a_off.append(a)
            a += sizes[l]

    def layers(self) -> Int:
        return len(self.sizes) - 1

    def n_params(self) -> Int:
        return len(self.params)

    def workspace(self) -> Workspace:
        return Workspace(self.a_off[len(self.sizes) - 1] + self.sizes[len(self.sizes) - 1])

    def init_he(mut self):
        """He initialisation for the ReLU layers, a smaller scale for the output; biases zero.

        Draws from the global generator: call std.random.seed first for a reproducible model.
        """
        for l in range(self.layers()):
            var n_in = self.sizes[l]
            var n_out = self.sizes[l + 1]
            var scale = sqrt(2.0 / Float64(n_in)) if l < self.layers() - 1 else sqrt(1.0 / Float64(n_in))
            for k in range(n_out * n_in):
                self.params[self.w_off[l] + k] = Float32(randn_float64(0.0, scale))
            for o in range(n_out):
                self.params[self.b_off[l] + o] = 0.0

    def forward(self, mut ws: Workspace, x: List[Float32], start: Int) -> Float32:
        """The logit for the feature row x[start : start + sizes[0]]."""
        var n0 = self.sizes[0]
        for i in range(n0):
            ws.a[i] = (x[start + i] - self.mean[i]) / self.std[i]
        var last = self.layers() - 1
        for l in range(self.layers()):
            var n_in = self.sizes[l]
            var n_out = self.sizes[l + 1]
            var ain = self.a_off[l]
            var aout = self.a_off[l + 1]
            for o in range(n_out):
                var s = self.params[self.b_off[l] + o]
                var row = self.w_off[l] + o * n_in
                for i in range(n_in):
                    s += self.params[row + i] * ws.a[ain + i]
                ws.z[aout + o] = s
                ws.a[aout + o] = s if (l == last or s > 0) else 0.0
        return ws.a[self.a_off[self.layers()]]

    def backward(self, mut ws: Workspace, dlogit: Float32, mut grad: List[Float32]):
        """Adds d(loss)/d(params) to grad, given d(loss)/d(logit) and a forward pass in ws."""
        var last = self.layers() - 1
        ws.d[self.a_off[self.layers()]] = dlogit
        for step in range(self.layers()):
            var l = last - step
            var n_in = self.sizes[l]
            var n_out = self.sizes[l + 1]
            var ain = self.a_off[l]
            var aout = self.a_off[l + 1]
            for i in range(n_in):
                ws.d[ain + i] = 0.0
            for o in range(n_out):
                var d = ws.d[aout + o]
                if l < last and ws.z[aout + o] <= 0:
                    d = 0.0
                if d == 0.0:
                    continue
                grad[self.b_off[l] + o] += d
                var row = self.w_off[l] + o * n_in
                for i in range(n_in):
                    grad[row + i] += d * ws.a[ain + i]
                    ws.d[ain + i] += self.params[row + i] * d

    def is_weight(self, k: Int) -> Bool:
        """True for a weight, False for a bias: weight decay applies to weights only."""
        for l in range(self.layers()):
            if k >= self.w_off[l] and k < self.b_off[l]:
                return True
        return False

    # --- the .pbhm file -------------------------------------------------------

    def save(self, path: String) raises:
        var buf = List[UInt8]()
        put_magic(buf, "PBHM")
        put_u32(buf, UInt32(MODEL_FORMAT))
        put_u32(buf, UInt32(self.schema))
        put_u32(buf, UInt32(self.layers()))
        for s in self.sizes:
            put_u32(buf, UInt32(s))
        put_f32(buf, self.threshold)
        for v in self.mean:
            put_f32(buf, v)
        for v in self.std:
            put_f32(buf, v)
        for v in self.params:
            put_f32(buf, v)
        write_file(path, buf)


def load_model(path: String) raises -> MLP:
    var r = Reader(read_file(path), path)
    r.magic("PBHM")
    var fmt = Int(r.u32())
    if fmt != MODEL_FORMAT:
        raise Error(path + ": model format " + String(fmt) + ", this build reads " + String(MODEL_FORMAT))
    var schema = Int(r.u32())
    var layers = Int(r.u32())
    if layers < 1 or layers > 16:
        raise Error(path + ": implausible layer count " + String(layers))
    var sizes = List[Int]()
    for _ in range(layers + 1):
        sizes.append(Int(r.u32()))
    if sizes[layers] != 1:
        raise Error(path + ": the last layer must have one output")
    var m = MLP(sizes, schema)
    m.threshold = r.f32()
    for i in range(sizes[0]):
        m.mean[i] = r.f32()
    for i in range(sizes[0]):
        m.std[i] = r.f32()
    for k in range(m.n_params()):
        m.params[k] = r.f32()
    if not r.at_end():
        raise Error(path + ": bytes left over after the model")
    return m^
