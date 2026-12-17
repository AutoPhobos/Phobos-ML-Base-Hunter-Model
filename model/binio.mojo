# Little-endian reading and writing of the .pbhd and .pbhm files (see phobos_ml/formats.py).

from std.memory import bitcast


def put_u32(mut buf: List[UInt8], v: UInt32):
    for k in range(4):
        buf.append(UInt8((v >> UInt32(8 * k)) & 0xFF))


def put_f32(mut buf: List[UInt8], v: Float32):
    put_u32(buf, bitcast[DType.uint32](v))


def put_magic(mut buf: List[UInt8], magic: String):
    for b in magic.as_bytes():
        buf.append(b)


struct Reader(Movable):
    """Reads values in order from a byte list, failing on a short file."""

    var data: List[UInt8]
    var pos: Int
    var name: String

    def __init__(out self, var data: List[UInt8], name: String):
        self.data = data^
        self.pos = 0
        self.name = name

    def need(self, n: Int) raises:
        if self.pos + n > len(self.data):
            raise Error(self.name + ": file ends early")

    def magic(mut self, expected: String) raises:
        var bytes = expected.as_bytes()
        self.need(len(bytes))
        for k in range(len(bytes)):
            if self.data[self.pos + k] != bytes[k]:
                raise Error(self.name + ": not a " + expected + " file")
        self.pos += len(bytes)

    def u32(mut self) raises -> UInt32:
        self.need(4)
        var v = UInt32(0)
        for k in range(4):
            v |= UInt32(self.data[self.pos + k]) << UInt32(8 * k)
        self.pos += 4
        return v

    def f32(mut self) raises -> Float32:
        return bitcast[DType.float32](self.u32())

    def at_end(self) -> Bool:
        return self.pos == len(self.data)


def read_file(path: String) raises -> List[UInt8]:
    with open(path, "r") as f:
        return f.read_bytes()


def write_file(path: String, data: List[UInt8]) raises:
    with open(path, "w") as f:
        f.write_bytes(data)
