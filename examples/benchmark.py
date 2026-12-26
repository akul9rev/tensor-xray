"""Measure local, warm-cache metadata reads over equivalent synthetic layouts."""

import json
import statistics
import struct
import tempfile
import time
from pathlib import Path

from tensor_xray import diff, inspect


def write_file(path, keys):
    header = {}
    for i, key in enumerate(keys):
        header[key] = {
            "shape": [64, 64],
            "dtype": "F32",
            "data_offsets": [i * 16384, (i + 1) * 16384],
        }
    raw = json.dumps(header).encode()
    raw += b" " * (-len(raw) % 8)
    with path.open("wb") as stream:
        stream.write(struct.pack("<Q", len(raw)))
        stream.write(raw)
        for _ in keys:
            stream.write(bytes(16384))


def measure(path):
    header = inspect(path)
    times = []
    for _ in range(31):
        start = time.perf_counter_ns()
        current = inspect(path)
        times.append((time.perf_counter_ns() - start) / 1e6)
        if current != header:
            raise RuntimeError("Inconsistent inspection")
    print(
        json.dumps(
            {
                "file": path.name,
                "tensors": len(header.tensors),
                "bytes_read": header.bytes_read,
                "file_bytes": header.file_bytes,
                "median_ms": round(statistics.median(times), 3),
                "p95_ms": round(sorted(times)[29], 3),
            }
        )
    )
    return header


def run(root):
    flat = root / "model.safetensors"
    index = root / "model.safetensors.index.json"
    names = [f"layer.{i}.weight" for i in range(1024)]
    write_file(flat, names)
    mapping = {}
    for i in range(4):
        shard = root / f"part-{i}.safetensors"
        keys = names[i::4]
        write_file(shard, keys)
        mapping.update(dict.fromkeys(keys, shard.name))
    index.write_text(json.dumps({"weight_map": mapping}), encoding="utf8")
    if diff(measure(flat), measure(index)):
        raise RuntimeError("Different tensor layouts")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as folder:
        run(Path(folder))
