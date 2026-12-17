"""The two binary files Python and Mojo exchange. Little-endian throughout.

Dataset (``.pbhd``), written by Python, read by the Mojo trainer::

    "PBHD"  u32 format (1)  u32 schema  u32 rows  u32 cols
    f32 x[rows * cols]      row-major, one row per chunk
    f32 y[rows]             1 = base, 0 = not a base

Model (``.pbhm``), written by Mojo, read by Mojo, by ``model_ref.py`` and by the client::

    "PBHM"  u32 format (1)  u32 schema  u32 layers L  u32 sizes[L + 1]
    f32 threshold           a probability at or above this is reported as a base
    f32 mean[sizes[0]]      input normalisation: x' = (x - mean) / std
    f32 std[sizes[0]]
    for each layer l in 0..L-1:
        f32 w[sizes[l + 1] * sizes[l]]   row-major, w[out][in]
        f32 b[sizes[l + 1]]

Hidden layers are ReLU, the last layer is one logit through a sigmoid. Nothing about
the activations is stored, because there is nothing to choose: change them and the
format number changes.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass

DATASET_MAGIC = b"PBHD"
MODEL_MAGIC = b"PBHM"
DATASET_FORMAT = 1
MODEL_FORMAT = 1


def write_dataset(path: str, schema: int, rows: list[list[float]], labels: list[float]) -> None:
    cols = len(rows[0]) if rows else 0
    with open(path, "wb") as f:
        f.write(DATASET_MAGIC)
        f.write(struct.pack("<4I", DATASET_FORMAT, schema, len(rows), cols))
        for row in rows:
            if len(row) != cols:
                raise ValueError("rows of different lengths")
            f.write(struct.pack(f"<{cols}f", *row))
        f.write(struct.pack(f"<{len(labels)}f", *labels))


def read_dataset(path: str) -> tuple[int, list[list[float]], list[float]]:
    with open(path, "rb") as f:
        data = f.read()
    if data[:4] != DATASET_MAGIC:
        raise ValueError(f"{path}: not a dataset file")
    fmt, schema, rows, cols = struct.unpack_from("<4I", data, 4)
    if fmt != DATASET_FORMAT:
        raise ValueError(f"{path}: dataset format {fmt}")
    off = 20
    flat = struct.unpack_from(f"<{rows * cols}f", data, off)
    off += 4 * rows * cols
    labels = list(struct.unpack_from(f"<{rows}f", data, off))
    return schema, [list(flat[r * cols:(r + 1) * cols]) for r in range(rows)], labels


@dataclass
class Model:
    schema: int
    sizes: list[int]
    threshold: float
    mean: list[float]
    std: list[float]
    weights: list[list[float]]  # per layer, row-major [out][in]
    biases: list[list[float]]


def read_model(path: str) -> Model:
    with open(path, "rb") as f:
        data = f.read()
    if data[:4] != MODEL_MAGIC:
        raise ValueError(f"{path}: not a model file")
    fmt, schema, layers = struct.unpack_from("<3I", data, 4)
    if fmt != MODEL_FORMAT:
        raise ValueError(f"{path}: model format {fmt}")
    off = 16
    sizes = list(struct.unpack_from(f"<{layers + 1}I", data, off))
    off += 4 * (layers + 1)
    (threshold,) = struct.unpack_from("<f", data, off)
    off += 4

    def floats(n: int) -> list[float]:
        nonlocal off
        values = list(struct.unpack_from(f"<{n}f", data, off))
        off += 4 * n
        return values

    mean = floats(sizes[0])
    std = floats(sizes[0])
    weights, biases = [], []
    for l in range(layers):
        weights.append(floats(sizes[l + 1] * sizes[l]))
        biases.append(floats(sizes[l + 1]))
    if off != len(data):
        raise ValueError(f"{path}: {len(data) - off} bytes left over")
    return Model(schema, sizes, threshold, mean, std, weights, biases)
