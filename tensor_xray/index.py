"""Read bounded Safetensors indexes and verify each shard's tensor ownership."""

from __future__ import annotations

import json
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PureWindowsPath
from urllib.parse import urljoin
from urllib.request import Request, urlopen

from .header import (
    LIMIT,
    Header,
    Tensor,
    _abort_response,
    _auth_headers,
    _content_encoding,
    _fetch_with_retry,
    _inspect_file,
    _reject_json_constant,
    _unique,
)

MAX_SHARDS = 256
_ORIG_URLOPEN = urlopen


def _read_index(source: str, remote: bool) -> tuple[dict[str, str], int]:
    if remote:
        headers = {**_auth_headers(source), "Accept-Encoding": "identity"}
        if urlopen is not _ORIG_URLOPEN:
            request = Request(source, headers=headers)
            with urlopen(request, timeout=15) as response:
                if (
                    response.status != 200
                    or _content_encoding(response.headers) != "identity"
                ):
                    raise ValueError("Expected an uncompressed index response")
                raw = response.read(LIMIT + 1)
        else:
            status, resp_headers, response = _fetch_with_retry(
                source, headers, timeout=15
            )
            completed = False
            try:
                if status != 200 or _content_encoding(resp_headers) != "identity":
                    raise ValueError("Expected an uncompressed index response")
                raw = response.read(LIMIT + 1)
                completed = len(raw) <= LIMIT
            finally:
                if completed:
                    response.close()
                else:
                    _abort_response(response)
    else:
        with Path(source).open("rb") as stream:
            raw = stream.read(LIMIT + 1)
    if len(raw) > LIMIT:
        raise ValueError("Index exceeds 16 MiB")
    try:
        data = json.loads(
            raw.decode("utf8"),
            object_pairs_hook=_unique,
            parse_constant=_reject_json_constant,
        )
    except RecursionError as exc:
        raise ValueError("Excessive index nesting") from exc
    mapping = data.get("weight_map") if isinstance(data, dict) else None
    if not isinstance(mapping, dict) or not mapping:
        raise ValueError("Expected a nonempty weight_map")
    return mapping, len(raw)


def _group(mapping: dict[str, str]) -> dict[str, set[str]]:
    groups: dict[str, set[str]] = {}
    for name, filename in mapping.items():
        # Many tensor names share a shard. Validate each distinct path once.
        if isinstance(filename, str) and filename in groups:
            groups[filename].add(name)
            continue
        if (
            not isinstance(filename, str)
            or not re.fullmatch(r"[A-Za-z0-9_-][A-Za-z0-9_.-]*\.safetensors", filename)
            or PureWindowsPath(filename).stem.split(".")[0].upper()
            in {"AUX", "CON", "CONIN$", "CONOUT$", "NUL", "PRN"}
            or re.match(r"(?i)(com|lpt)[0-9]\.", filename)
        ):
            raise ValueError(f"Unsafe or unsupported shard filename {filename!r}")
        groups[filename] = {name}
        if len(groups) > MAX_SHARDS:
            raise ValueError(f"Index exceeds {MAX_SHARDS} shards")
    return groups


def read_local_weight_map(source: str | Path) -> tuple[Path, dict[str, Path]]:
    """Validate a local Safetensors index and map tensor names to shard Paths."""
    index_path = Path(source)
    mapping, _ = _read_index(str(index_path), remote=False)
    groups = _group(mapping)
    root = index_path.parent.resolve(strict=True)
    shard_paths: dict[str, Path] = {}
    for filename in groups:
        try:
            location = (root / filename).resolve(strict=True)
        except OSError as exc:
            raise ValueError(f"Cannot inspect shard {filename!r}: {exc}") from exc
        if location.parent != root or not location.is_file():
            raise ValueError(f"Unsafe local shard {filename!r}")
        shard_paths[filename] = location
    return root, {name: shard_paths[filename] for name, filename in mapping.items()}


def _inspect_one_shard(
    source: str,
    remote: bool,
    root: Path | None,
    filename: str,
    expected: set[str],
    mapping: dict[str, str],
) -> Header:
    if remote:
        location = urljoin(source, filename)
    else:
        assert root is not None
        try:
            resolved = (root / filename).resolve(strict=True)
        except OSError as exc:
            raise ValueError(f"Cannot inspect shard {filename!r}: {exc}") from exc
        if resolved.parent != root or not resolved.is_file():
            raise ValueError(f"Unsafe local shard {filename!r}")
        location = str(resolved)
    try:
        part = _inspect_file(location)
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
    return part


def inspect_index(source: str, remote: bool, *, max_workers: int = 4) -> Header:
    mapping, length = _read_index(source, remote)
    groups = _group(mapping)
    total = read = length
    tensors: dict[str, Tensor] = {}
    root = None if remote else Path(source).parent.resolve(strict=True)
    items = list(groups.items())
    # Keep local reads sequential and deterministic; cap concurrent remote fetches at 32.
    workers = min(max(1, max_workers), 32, len(items)) if remote else 1
    if workers > 1:
        with ThreadPoolExecutor(max_workers=workers) as executor:
            futures = [
                executor.submit(
                    _inspect_one_shard,
                    source,
                    remote,
                    root,
                    filename,
                    expected,
                    mapping,
                )
                for filename, expected in items
            ]
            parts = [future.result() for future in futures]
    else:
        parts = [
            _inspect_one_shard(source, remote, root, filename, expected, mapping)
            for filename, expected in items
        ]
    for part in parts:
        tensors.update(part.tensors)
        total += part.file_bytes
        read += part.bytes_read
    return Header(tensors, total, read, shard_count=len(groups))
