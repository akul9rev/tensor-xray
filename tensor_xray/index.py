"""Read bounded Safetensors indexes and verify each shard's tensor ownership."""

import json
import re
from pathlib import Path, PureWindowsPath
from urllib.parse import urljoin
from urllib.request import Request, urlopen

from .header import LIMIT, Header, _inspect_file, _unique

MAX_SHARDS = 256


def _read_index(source, remote):
    if remote:
        request = Request(source, headers={"Accept-Encoding": "identity"})
        with urlopen(request, timeout=15) as response:
            if (
                response.status != 200
                or response.headers.get("Content-Encoding", "identity") != "identity"
            ):
                raise ValueError("Expected an uncompressed index response")
            raw = response.read(LIMIT + 1)
    else:
        with Path(source).open("rb") as stream:
            raw = stream.read(LIMIT + 1)
    if len(raw) > LIMIT:
        raise ValueError("Index exceeds 16 MiB")
    try:
        data = json.loads(raw.decode("utf8"), object_pairs_hook=_unique)
    except RecursionError as exc:
        raise ValueError("Excessive index nesting") from exc
    mapping = data.get("weight_map") if isinstance(data, dict) else None
    if not isinstance(mapping, dict) or not mapping:
        raise ValueError("Expected a nonempty weight_map")
    return mapping, len(raw)


def _group(mapping):
    groups = {}
    for name, filename in mapping.items():
        if (
            not isinstance(filename, str)
            or not re.fullmatch(r"[A-Za-z0-9_-][A-Za-z0-9_.-]*\.safetensors", filename)
            or PureWindowsPath(filename).stem.split(".")[0].upper()
            in {"AUX", "CON", "NUL", "PRN"}
            or re.match(r"(?i)(com|lpt)[1-9]\.", filename)
        ):
            raise ValueError(f"Unsafe or unsupported shard filename {filename!r}")
        groups.setdefault(filename, set()).add(name)
        if len(groups) > MAX_SHARDS:
            raise ValueError(f"Index exceeds {MAX_SHARDS} shards")
    return groups


def inspect_index(source, remote):
    mapping, length = _read_index(source, remote)
    groups = _group(mapping)
    total = read = length
    tensors = {}
    if not remote:
        root = Path(source).parent.resolve(strict=True)
    for filename, expected in groups.items():
        if remote:
            location = urljoin(source, filename)
        else:
            location = (root / filename).resolve(strict=True)
            if location.parent != root or not location.is_file():
                raise ValueError(f"Unsafe local shard {filename!r}")
        try:
            part = _inspect_file(str(location))
        except (ValueError, OSError) as exc:
            raise ValueError(f"Cannot inspect shard {filename!r}: {exc}") from exc
        extra = part.tensors.keys() - expected
        missing = expected - part.tensors.keys()
        if extra:
            name = min(extra)
            reason = "duplicate or misplaced" if name in mapping else "unindexed"
            raise ValueError(f"{filename}: {reason} tensor {name!r}")
        if missing:
            raise ValueError(f"{filename}: missing tensor {min(missing)!r}")
        tensors.update(part.tensors)
        total += part.file_bytes
        read += part.bytes_read
    return Header(tensors, total, read)
