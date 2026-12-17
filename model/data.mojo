# The .pbhd dataset written by `python -m phobos_ml build`.

from binio import Reader, read_file

comptime DATASET_FORMAT = 1

# A label at or above this counts as a base when counting and scoring. Labels may be
# probabilities (soft labels), not only 0 and 1; 0.65 is the report threshold the user chose
# (rule.REPORT_AT in phobos_ml; keep the two equal).
comptime POSITIVE_AT: Float32 = 0.65


struct Dataset(Movable):
    var schema: Int
    var rows: Int
    var cols: Int
    var x: List[Float32]  # row-major, rows * cols
    var y: List[Float32]  # probability of a base: 1 = base, 0 = not, or anything between

    def __init__(out self, schema: Int, rows: Int, cols: Int):
        self.schema = schema
        self.rows = rows
        self.cols = cols
        self.x = List[Float32](length=rows * cols, fill=0.0)
        self.y = List[Float32](length=rows, fill=0.0)

    def positives(self) -> Int:
        var n = 0
        for v in self.y:
            if v >= POSITIVE_AT:
                n += 1
        return n


def load_dataset(path: String) raises -> Dataset:
    var r = Reader(read_file(path), path)
    r.magic("PBHD")
    var fmt = Int(r.u32())
    if fmt != DATASET_FORMAT:
        raise Error(path + ": dataset format " + String(fmt))
    var schema = Int(r.u32())
    var rows = Int(r.u32())
    var cols = Int(r.u32())
    var d = Dataset(schema, rows, cols)
    for k in range(rows * cols):
        d.x[k] = r.f32()
    for k in range(rows):
        d.y[k] = r.f32()
    if not r.at_end():
        raise Error(path + ": bytes left over after the dataset")
    return d^
