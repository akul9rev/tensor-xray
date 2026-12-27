"""Read bounded Safetensors headers from local files, URLs, or Hugging Face repos."""

from __future__ import annotations

import http.client
import json
import math
import os
import re
import ssl
import struct
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urljoin, urlsplit
from urllib.request import Request, urlopen

VERSION = "0.1.0a7"
USER_AGENT = f"tensor-xray/{VERSION}"
LIMIT = 16 * 1024 * 1024
RETRY_STATUSES = {429, 502, 503, 504}
MAX_RETRIES = 2
MAX_REDIRECTS = 5
HF_HOSTS = {"huggingface.co", "hf.co"}
CANDIDATE_FILENAMES = (
    "model.safetensors.index.json",
    "model.safetensors",
    "adapter_model.safetensors.index.json",
    "adapter_model.safetensors",
    "diffusion_pytorch_model.safetensors.index.json",
    "diffusion_pytorch_model.safetensors",
)
WIDTH: dict[str, int] = {
    t: n
    for n, types in [
        (1, "BOOL U8 I8 F8_E4M3 F8_E5M2 F8_E8M0"),
        (2, "F16 BF16 I16 U16"),
        (4, "F32 I32 U32"),
        (8, "F64 I64 U64 C64"),
    ]
    for t in types.split()
}
_HF_REF_RE = re.compile(r"^([A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+)(?:@([A-Za-z0-9_./-]+))?$")
_thread_local = threading.local()
_pool_lock = threading.Lock()
_tracked_conns: set[http.client.HTTPConnection] = set()
_tracked_pools: list[dict[tuple[str, str, int], http.client.HTTPConnection]] = []
_active_scopes = 0
_DRAIN_LIMIT = 64 * 1024


@dataclass(frozen=True)
class Tensor:
    shape: tuple[int, ...]
    dtype: str

    @property
    def numel(self) -> int:
        return math.prod(self.shape)

    @property
    def size(self) -> int:
        return self.numel * WIDTH[self.dtype]


@dataclass(frozen=True)
class Header:
    tensors: dict[str, Tensor]
    file_bytes: int
    bytes_read: int
    shard_count: int = 1

    @property
    def total_params(self) -> int:
        return sum(t.numel for t in self.tensors.values())

    @property
    def payload_bytes(self) -> int:
        return sum(t.size for t in self.tensors.values())

    @property
    def savings_pct(self) -> float:
        if self.file_bytes <= 0:
            return 0.0
        saved = max(0, self.file_bytes - self.bytes_read)
        pct = 100.0 * saved / self.file_bytes
        if self.bytes_read > 0 and pct > 99.99:
            return 99.99
        return round(pct, 2)

    def dtype_breakdown(self) -> dict[str, dict[str, int]]:
        summary: dict[str, dict[str, int]] = {}
        for tensor in self.tensors.values():
            bucket = summary.setdefault(
                tensor.dtype, {"count": 0, "params": 0, "bytes": 0}
            )
            bucket["count"] += 1
            bucket["params"] += tensor.numel
            bucket["bytes"] += tensor.size
        return dict(sorted(summary.items()))

    def estimate_memory_gb(self) -> dict[str, float]:
        """Rough lower-bound memory estimates (GiB) from tensor parameter count."""
        params = self.total_params
        gib = 1024**3
        return {
            "weights_on_disk_gib": round(self.payload_bytes / gib, 2),
            "bf16_fp16_gib": round(params * 2 / gib, 2),
            "int8_approx_gib": round(params * 1.1 / gib, 2),
            "int4_approx_gib": round(params * 0.6 / gib, 2),
            "fp32_adamw_train_gib": round(params * 16 / gib, 2),
        }


def _has_control_chars(text: str) -> bool:
    return any(ord(ch) < 0x20 or 0x7F <= ord(ch) <= 0x9F for ch in text)


def is_url(path: str | Path) -> bool:
    """Return True if path uses an HTTP or HTTPS URL scheme without control characters."""
    text = str(path)
    if not text or text != text.strip() or _has_control_chars(text):
        return False
    scheme = urlsplit(text).scheme.lower()
    return scheme in {"http", "https"}


def is_index(path: str | Path) -> bool:
    """Return True if path targets a Safetensors index JSON file."""
    text = str(path)
    if is_url(text):
        text = urlsplit(text).path
    return text.endswith(".safetensors.index.json")


def is_hf_spec(source: str | Path) -> bool:
    """Return True for explicit hf:org/repo[@rev] shorthand."""
    return str(source).startswith("hf:")


def _reject_json_constant(token: str) -> Any:
    raise ValueError(f"Non-standard JSON constant {token!r}")


def _unique(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key {key!r}")
        result[key] = value
    return result


def _length(raw: bytes) -> int:
    if len(raw) != 8:
        raise ValueError("Truncated length prefix")
    length: int = struct.unpack("<Q", raw)[0]
    if not 2 <= length <= LIMIT:
        raise ValueError("Header outside 2-byte to 16-MiB limit")
    return length


def _natural(x: Any) -> bool:
    return type(x) is int and 0 <= x < 2**64


def _auth_headers(url: str) -> dict[str, str]:
    headers = {"User-Agent": USER_AGENT}
    if _has_control_chars(url):
        return headers
    parts = urlsplit(url)
    if parts.username is not None or parts.password is not None:
        return headers
    try:
        port = parts.port
    except ValueError:
        return headers
    scheme = parts.scheme.lower()
    host = (parts.hostname or "").lower()
    raw_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    token = raw_token.strip() if raw_token else ""
    if token and any(ch in token for ch in ("\r", "\n")):
        raise ValueError("HF_TOKEN must not contain newline characters")
    # RFC 6750: bearer tokens must only ever be sent over HTTPS on default port 443.
    if token and scheme == "https" and host in HF_HOSTS and port in (None, 443):
        headers["Authorization"] = f"Bearer {token}"
    return headers


def _get_pool() -> dict[tuple[str, str, int], http.client.HTTPConnection]:
    pool = getattr(_thread_local, "http_pool", None)
    if pool is None:
        pool = {}
        _thread_local.http_pool = pool
        with _pool_lock:
            _tracked_pools.append(pool)
    return pool


def _close_conn(conn: http.client.HTTPConnection) -> None:
    try:
        conn.close()
    except OSError:
        pass
    with _pool_lock:
        _tracked_conns.discard(conn)


def _close_pooled(key: tuple[str, str, int]) -> None:
    pool = _get_pool()
    conn = pool.pop(key, None)
    if conn is not None:
        _close_conn(conn)


def _detach_all_pooled_locked() -> list[http.client.HTTPConnection]:
    """Detach all tracked connections while holding _pool_lock."""
    conns = list(_tracked_conns)
    _tracked_conns.clear()
    for pool in _tracked_pools:
        pool.clear()
    _tracked_pools.clear()
    return conns


def _close_all_pooled() -> None:
    """Close all tracked keep-alive HTTP connections cleanly."""
    with _pool_lock:
        conns = _detach_all_pooled_locked()
    for conn in conns:
        try:
            conn.close()
        except OSError:
            pass


@contextmanager
def _connection_scope() -> Iterator[None]:
    """Reuse keep-alive connections across active calls; detach atomically on exit."""
    global _active_scopes
    with _pool_lock:
        _active_scopes += 1
    try:
        yield
    finally:
        conns: list[http.client.HTTPConnection] = []
        with _pool_lock:
            _active_scopes -= 1
            if _active_scopes == 0:
                conns = _detach_all_pooled_locked()
        for conn in conns:
            try:
                conn.close()
            except OSError:
                pass


def _abort_response(resp: Any) -> None:
    """Close an unread/failed response and evict its pooled keep-alive socket."""
    pool_key = getattr(resp, "_txray_pool_key", None)
    try:
        resp.close()
    finally:
        if pool_key is not None:
            _close_pooled(pool_key)


def _drain_and_close(resp: Any, *, key: tuple[str, str, int] | None = None) -> None:
    """Drain up to _DRAIN_LIMIT bytes and evict pooled socket if truncated or closing."""
    drained = resp.read(_DRAIN_LIMIT + 1)
    will_close = bool(getattr(resp, "will_close", False))
    resp.close()
    if will_close or len(drained) > _DRAIN_LIMIT:
        pool_key = key if key is not None else getattr(resp, "_txray_pool_key", None)
        if pool_key is not None:
            _close_pooled(pool_key)


def _redact_url(url: str) -> str:
    """Strip userinfo, query string, and fragment from URLs before logging or error messages."""
    try:
        parts = urlsplit(url)
        port_num = parts.port
    except ValueError:
        return "<invalid-url>"
    if not parts.scheme or not parts.hostname:
        return parts.path or "<url>"
    host = parts.hostname
    port = f":{port_num}" if port_num is not None else ""
    return f"{parts.scheme}://{host}{port}{parts.path}"


def _pooled_request(
    url: str,
    headers: dict[str, str],
    *,
    method: str = "GET",
    timeout: float = 15.0,
) -> http.client.HTTPResponse:
    """Issue an HTTP(S) request reusing thread-local keep-alive connections."""
    current = url
    for _ in range(MAX_REDIRECTS + 1):
        parts = urlsplit(current)
        scheme = parts.scheme.lower()
        if scheme not in {"http", "https"} or not parts.hostname:
            raise ValueError(f"Unsupported URL {_redact_url(current)!r}")
        port = parts.port or (443 if scheme == "https" else 80)
        key = (scheme, parts.hostname.lower(), port)
        target = parts.path or "/"
        if parts.query:
            target = f"{target}?{parts.query}"
        req_headers = dict(headers)
        if scheme != "https" or key[1] not in HF_HOSTS or port != 443:
            req_headers = {
                k: v for k, v in req_headers.items() if k.lower() != "authorization"
            }
        sent_auth = any(k.lower() == "authorization" for k in req_headers)
        pool = _get_pool()
        conn = pool.get(key)
        for attempt in range(2):
            try:
                if conn is None:
                    if scheme == "https":
                        conn = http.client.HTTPSConnection(
                            parts.hostname,
                            port,
                            timeout=timeout,
                            context=ssl.create_default_context(),
                        )
                    else:
                        conn = http.client.HTTPConnection(
                            parts.hostname, port, timeout=timeout
                        )
                    pool[key] = conn
                    with _pool_lock:
                        _tracked_conns.add(conn)
                conn.request(method, target, headers=req_headers)
                resp = conn.getresponse()
                break
            except (OSError, http.client.HTTPException):
                _close_pooled(key)
                conn = None
                if attempt == 1:
                    raise
        if resp.status in {301, 302, 303, 307, 308}:
            location = resp.getheader("Location")
            if not location:
                resp._txray_pool_key = key  # type: ignore[attr-defined]
                return resp
            _drain_and_close(resp, key=key)
            if _has_control_chars(location):
                raise ValueError("Refusing redirect containing control characters")
            next_url = urljoin(current, location)
            if _has_control_chars(next_url):
                raise ValueError("Refusing redirect containing control characters")
            next_scheme = urlsplit(next_url).scheme.lower()
            if next_scheme not in {"http", "https"}:
                raise ValueError(f"Refusing redirect to {_redact_url(next_url)!r}")
            if sent_auth and next_scheme != "https":
                raise ValueError(
                    "Refusing insecure HTTPS-to-HTTP redirect for authenticated request"
                )
            current = next_url
            continue
        resp._txray_pool_key = key  # type: ignore[attr-defined]
        return resp
    raise ValueError("Too many HTTP redirects")


def _urlopen_is_patched() -> bool:
    """Respect unittest.mock.patch('tensor_xray.header.urlopen', ...)."""
    return urlopen is not _ORIG_URLOPEN


_ORIG_URLOPEN = urlopen


def _fetch_with_retry(
    url: str, headers: dict[str, str], *, method: str = "GET", timeout: float = 15.0
) -> tuple[int, Any, Any]:
    """Return (status, headers, response_context) with bounded transient retries."""
    full_headers = {**_auth_headers(url), **headers}
    use_urllib = _urlopen_is_patched()
    for attempt in range(MAX_RETRIES + 1):
        try:
            if use_urllib:
                req = Request(url, headers=full_headers, method=method)
                resp = urlopen(req, timeout=timeout)
                status = resp.status
                resp_headers = resp.headers
            else:
                resp = _pooled_request(
                    url, full_headers, method=method, timeout=timeout
                )
                status = resp.status
                resp_headers = resp.headers
        except HTTPError as exc:
            if exc.code in RETRY_STATUSES and attempt < MAX_RETRIES:
                exc.close()
                time.sleep(0.25 * (2**attempt))
                continue
            raise
        except URLError:
            if attempt < MAX_RETRIES and not use_urllib:
                time.sleep(0.25 * (2**attempt))
                continue
            raise
        if status in RETRY_STATUSES and attempt < MAX_RETRIES:
            _drain_and_close(resp)
            time.sleep(0.25 * (2**attempt))
            continue
        return status, resp_headers, resp
    raise RuntimeError("Unreachable retry loop exit")


def _content_encoding(headers: Any) -> str:
    return str(headers.get("Content-Encoding", "identity")).strip().lower()


def _range(
    url: str, start: int, end: int, tag: str | None = None
) -> tuple[bytes, int, str | None]:
    headers = {"Range": f"bytes={start}-{end}", "Accept-Encoding": "identity"}
    if tag and not tag.startswith("W/"):
        headers["If-Match"] = tag
    status, resp_headers, response = _fetch_with_retry(url, headers)
    completed = False
    try:
        content_range = str(resp_headers.get("Content-Range", "")).strip()
        match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", content_range)
        if (
            status != 206
            or not match
            or tuple(map(int, match.groups()[:2])) != (start, end)
            or int(match[3]) <= end
            or _content_encoding(resp_headers) != "identity"
        ):
            raise ValueError("Server did not return the requested byte range")
        length = resp_headers.get("Content-Length")
        if length is not None and str(length).strip() != str(end - start + 1):
            raise ValueError("Range length mismatch")
        body = response.read(end - start + 2)
        if len(body) != end - start + 1:
            raise ValueError("Range length mismatch")
        completed = True
        return body, int(match[3]), resp_headers.get("ETag")
    finally:
        if completed:
            response.close()
        else:
            _abort_response(response)


def _probe_url_status(url: str) -> int:
    try:
        status, _, resp = _fetch_with_retry(url, {}, method="HEAD")
        _drain_and_close(resp)
        if status == 405:
            status2, _, resp2 = _fetch_with_retry(
                url, {"Range": "bytes=0-0", "Accept-Encoding": "identity"}
            )
            _drain_and_close(resp2)
            return int(status2)
        return int(status)
    except HTTPError as exc:
        status = exc.code
        exc.close()
        if status == 405:
            status2, _, resp2 = _fetch_with_retry(
                url, {"Range": "bytes=0-0", "Accept-Encoding": "identity"}
            )
            _drain_and_close(resp2)
            return int(status2)
        return int(status)


def _url_exists(url: str) -> bool:
    return _probe_url_status(url) in {200, 206}


def _resolve_hf_url(spec: str) -> str:
    if _has_control_chars(spec):
        raise ValueError(f"Invalid Hugging Face shorthand {spec!r}")
    raw = spec.removeprefix("hf:").strip()
    match = _HF_REF_RE.fullmatch(raw)
    if not match:
        raise ValueError(
            f"Invalid Hugging Face shorthand {spec!r}; expected hf:org/repo or hf:org/repo@revision"
        )
    repo, revision = match[1], match[2] or "main"
    if any(seg in {"", ".", ".."} for seg in repo.split("/")) or any(
        seg in {"", ".", ".."} for seg in revision.split("/")
    ):
        raise ValueError(f"Invalid Hugging Face shorthand {spec!r}")
    encoded_rev = quote(revision, safe="/")
    base = f"https://huggingface.co/{repo}/resolve/{encoded_rev}/"
    for filename in CANDIDATE_FILENAMES:
        candidate = urljoin(base, filename)
        status = _probe_url_status(candidate)
        if status in {200, 206}:
            return candidate
        if status == 401:
            raise ValueError(
                f"Authentication required for {repo!r} (HTTP 401). Set HF_TOKEN and retry."
            )
        if status == 403:
            raise ValueError(
                f"Access denied for {repo!r} (HTTP 403). Verify repository permissions or gated-model access."
            )
        if status == 429 or status >= 500:
            raise ValueError(
                f"Hugging Face temporarily unavailable for {repo!r} (HTTP {status}). Try again later."
            )
    raise ValueError(
        f"No Safetensors file or index found in {repo!r} at revision {revision!r}"
    )


def resolve_source(source: str | Path) -> str:
    """Resolve local directories or hf:org/repo[@rev] shorthand to a file or index."""
    text = str(source)
    if is_hf_spec(text):
        return _resolve_hf_url(text)
    if is_url(text):
        return text
    path = Path(text)
    if path.is_dir():
        for filename in CANDIDATE_FILENAMES:
            candidate = path / filename
            if candidate.is_file():
                return str(candidate)
        found = sorted(
            p.name
            for p in path.iterdir()
            if p.is_file()
            and (
                p.name.endswith(".safetensors.index.json")
                or p.name.endswith(".safetensors")
            )
        )
        if len(found) == 1:
            return str(path / found[0])
        if found:
            raise ValueError(
                f"Multiple Safetensors files in {path}: {', '.join(found[:5])}; pass one explicitly"
            )
        raise ValueError(f"No Safetensors file or index found in directory {path}")
    return text


def inspect(source: str | Path, *, max_workers: int = 4) -> Header:
    """Inspect a file, directory, URL, index, or hf:org/repo[@rev] shorthand."""
    with _connection_scope():
        path = resolve_source(source)
        remote = is_url(path)
        if is_index(path):
            from .index import inspect_index

            return inspect_index(path, remote, max_workers=max_workers)
        return _inspect_file(path)


def _inspect_file(path: str) -> Header:
    if is_url(path):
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
        data = json.loads(
            raw.decode("utf8"),
            object_pairs_hook=_unique,
            parse_constant=_reject_json_constant,
        )
    except RecursionError as exc:
        raise ValueError("Excessive header nesting") from exc
    meta = data.pop("__metadata__", {})
    if not isinstance(meta, dict) or not all(isinstance(v, str) for v in meta.values()):
        raise ValueError("Invalid metadata")
    tensors: dict[str, Tensor] = {}
    spans: list[tuple[int, int]] = []
    for name, item in data.items():
        if not isinstance(item, dict):
            raise ValueError(f"Invalid entry {name!r}")  # noqa: TRY004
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
        start, end = offsets
        payload_limit = total - n - 8
        if end < start or end - start > payload_limit:
            raise ValueError(f"Byte range out of bounds for {name!r}")
        expected_bytes = WIDTH[dtype]
        for dim in shape:
            if dim == 0:
                expected_bytes = 0
                break
            expected_bytes *= dim
            if expected_bytes > payload_limit:
                raise ValueError(f"Byte count disagrees with shape for {name!r}")
        if end - start != expected_bytes:
            raise ValueError(f"Byte count disagrees with shape for {name!r}")
        tensor = Tensor(tuple(shape), dtype)
        spans.append((start, end))
        tensors[name] = tensor
    cursor = 0
    for start, end in sorted(spans):
        if start != cursor:
            raise ValueError("Overlapping or non-contiguous tensor offsets")
        cursor = end
    if cursor + n + 8 != total:
        raise ValueError("Declared tensor sizes disagree with file length")
    return Header(tensors, total, n + 8, shard_count=1)
