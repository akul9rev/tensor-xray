"""Read one bounded Safetensors header without consuming the weight payload."""

import json
import math
import re
import struct
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

LIMIT = 16 * 1024 * 1024
WIDTH = {
    t: n
    for n, types in [
        (1, "BOOL U8 I8 F8_E4M3 F8_E5M2 F8_E8M0"),
        (2, "F16 BF16 I16 U16"),
        (4, "F32 I32 U32"),
        (8, "F64 I64 U64 C64"),
    ]
    for t in types.split()
}


@dataclass(frozen=True)
class Tensor:
    shape: tuple[int, ...]
    dtype: str

    @property
    def size(self):
        return math.prod(self.shape) * WIDTH[self.dtype]


@dataclass
class Header:
    tensors: dict[str, Tensor]
    file_bytes: int
    bytes_read: int


def _unique(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key {key!r}")
        result[key] = value
    return result


def _length(raw):
    if len(raw) != 8:
        raise ValueError("Truncated length prefix")
    length = struct.unpack("<Q", raw)[0]
    if not 2 <= length <= LIMIT:
        raise ValueError("Header outside 2-byte to 16-MiB limit")
    return length


def _range(url, start, end, tag=None):
    headers = {"Range": f"bytes={start}-{end}", "Accept-Encoding": "identity"}
    if tag and not tag.startswith("W/"):
        headers["If-Match"] = tag
    with urlopen(Request(url, headers=headers), timeout=15) as response:
        match = re.fullmatch(
            r"bytes (\d+)-(\d+)/(\d+)", response.headers.get("Content-Range", "")
        )
        if (
            response.status != 206
            or not match
            or tuple(map(int, match.groups()[:2])) != (start, end)
            or int(match[3]) <= end
            or response.headers.get("Content-Encoding", "identity") != "identity"
        ):
            raise ValueError("Server did not return the requested byte range")
        body = response.read(end - start + 2)
        if len(body) != end - start + 1:
            raise ValueError("Range length mismatch")
        return body, int(match[3]), response.headers.get("ETag")


def _natural(x):
    return type(x) is int and 0 <= x < 2**64


def is_index(path):
    if path.startswith(("https://", "http://")):
        path = urlsplit(path).path
    return path.endswith(".safetensors.index.json")


def inspect(source):
    """Inspect one file or an index. Index byte totals include the manifest."""
    path = str(source)
    if is_index(path):
        from .index import inspect_index

        return inspect_index(path, path.startswith(("https://", "http://")))
    return _inspect_file(path)


def _inspect_file(path):
    if path.startswith(("https://", "http://")):
        prefix, total, tag = _range(path, 0, 7)
        n = _length(prefix)
        if n + 8 > total:
            raise ValueError("Header extends past end of file")
        raw, size, new_tag = _range(path, 8, n + 7, tag)
        if (total, tag) != (size, new_tag):
            raise ValueError("File changed between requests")
    else:
        with Path(path).open("rb") as stream:
            total = stream.seek(0, 2)
            stream.seek(0)
            n = _length(stream.read(8))
            raw = stream.read(n)
    if len(raw) != n or not raw.startswith(b"{"):
        raise ValueError("Invalid or truncated header")
    try:
        data = json.loads(raw.decode("utf8"), object_pairs_hook=_unique)
    except RecursionError as exc:
        raise ValueError("Excessive header nesting") from exc
    meta = data.pop("__metadata__", {})
    if not isinstance(meta, dict) or not all(isinstance(v, str) for v in meta.values()):
        raise ValueError("Invalid metadata")
    tensors, spans = {}, []
    for name, item in data.items():
        if not isinstance(item, dict):
            raise ValueError(f"Invalid entry {name!r}")  # noqa: TRY004 - malformed file data
        shape, dtype, offsets = (
            item.get(k) for k in ("shape", "dtype", "data_offsets")
        )
        if (
            not isinstance(dtype, str)
            or dtype not in WIDTH
            or not isinstance(shape, list)
            or len(shape) > 128
            or not all(map(_natural, shape))
            or not isinstance(offsets, list)
            or len(offsets) != 2
            or not all(map(_natural, offsets))
        ):
            raise ValueError(f"Unsupported or malformed tensor {name!r}")
        t = Tensor(tuple(shape), dtype)
        start, end = offsets
        if end - start != t.size:
            raise ValueError(f"Byte count disagrees with shape for {name!r}")
        spans.append((start, end))
        tensors[name] = t
    cursor = 0
    for start, end in sorted(spans):
        if start != cursor:
            raise ValueError("Overlapping or non-contiguous tensor offsets")
        cursor = end
    if cursor + n + 8 != total:
        raise ValueError("Declared tensor sizes disagree with file length")
    return Header(tensors, total, n + 8)
