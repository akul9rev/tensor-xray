"""Command-line interface for Tensor X-Ray (`txray`)."""

from __future__ import annotations

import argparse
import fnmatch
import json
import math
import re
import sys
from collections.abc import Iterable
from dataclasses import asdict
from http.client import HTTPException
from typing import Any, NoReturn

from . import (
    __version__,
    check_lora,
    diff,
    discover_adapter_config,
    inspect,
    load_adapter_config,
    verify_merge,
)
from .header import Header

_CTRL_RE = re.compile(r"[\x00-\x1f\x7f-\x9f\u200e\u200f\u202a-\u202e\u2066-\u2069]")


def _safe_text(text: str) -> str:
    """Escape ASCII/C1 and Unicode BiDi control characters without quoting normal text."""
    return _CTRL_RE.sub(
        lambda m: f"\\x{ord(m[0]):02x}" if ord(m[0]) <= 0xFF else f"\\u{ord(m[0]):04x}",
        text,
    )


def _fmt_bytes(n: int) -> str:
    value = float(n)
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if value < 1024 or unit == "TiB":
            return f"{int(value):,} B" if unit == "B" else f"{value:.2f} {unit}"
        value /= 1024
    return f"{n:,} B"


def _fmt_params(n: int) -> str:
    if n >= 1_000_000_000_000:
        return f"{n / 1_000_000_000_000:.2f}T"
    if n >= 1_000_000_000:
        return f"{n / 1_000_000_000:.2f}B"
    if n >= 1_000_000:
        return f"{n / 1_000_000:.2f}M"
    if n >= 1_000:
        return f"{n / 1_000:.2f}K"
    return str(n)


def _header_summary(header: Header) -> dict[str, Any]:
    return {
        "tensor_count": len(header.tensors),
        "shard_count": header.shard_count,
        "total_params": header.total_params,
        "payload_bytes": header.payload_bytes,
        "savings_pct": header.savings_pct,
        "dtype_breakdown": header.dtype_breakdown(),
        "estimated_memory_gib": header.estimate_memory_gb(),
    }


def _transfer_stats(*headers: Header) -> dict[str, int | float]:
    file_bytes = sum(h.file_bytes for h in headers)
    bytes_read = sum(h.bytes_read for h in headers)
    if file_bytes > 0:
        pct = 100.0 * max(0, file_bytes - bytes_read) / file_bytes
        savings = 99.99 if (bytes_read > 0 and pct > 99.99) else round(pct, 2)
    else:
        savings = 0.0
    return {
        "bytes_read": bytes_read,
        "file_bytes": file_bytes,
        "savings_pct": savings,
    }


def _filter_tensors(
    tensors: dict[str, Any], pattern: str | None, limit: int | None
) -> tuple[dict[str, Any], int]:
    items: Iterable[tuple[str, Any]] = tensors.items()
    if pattern:
        has_glob = any(ch in pattern for ch in "*?[]")
        items = (
            (name, info)
            for name, info in items
            if (fnmatch.fnmatchcase(name, pattern) if has_glob else pattern in name)
        )
    matched = dict(items)
    total_matched = len(matched)
    if limit is not None and limit >= 0:
        matched = dict(list(matched.items())[:limit])
    return matched, total_matched


def _sanitize_json(value: Any) -> Any:
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {k: _sanitize_json(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_sanitize_json(v) for v in value]
    return value


def render(
    report: dict[str, Any],
    machine: bool,
    *,
    summary_only: bool = False,
    show_all: bool = False,
    pattern: str | None = None,
    limit: int | None = None,
) -> None:
    if "tensors" in report and (
        summary_only or pattern is not None or limit is not None
    ):
        report = dict(report)
        if summary_only:
            report.pop("tensors", None)
        else:
            filtered, total_matched = _filter_tensors(report["tensors"], pattern, limit)
            report["tensors"] = filtered
            report["matched_tensors"] = total_matched
    if machine:
        print(json.dumps(_sanitize_json(report), ensure_ascii=True, allow_nan=False))
        return
    try:
        from rich.console import Console
        from rich.table import Table
    except ImportError:
        print(json.dumps(_sanitize_json(report), indent=2, allow_nan=False))
        return
    console = Console(markup=False, highlight=False)
    state = report["status"]
    color = (
        "green"
        if state == "ok"
        else "yellow"
        if state in {"warnings", "differences"}
        else "red"
    )
    console.print(f"Tensor X-Ray {__version__}  /  {state}", style=f"bold {color}")
    if "error" in report:
        console.print(_safe_text(str(report["error"])))
        return
    if "summary" in report and ("tensors" in report or summary_only):
        summary = report.get("summary", {})
        shard_label = (
            f" across {report['shard_count']} shards"
            if report.get("shard_count", 1) > 1
            else ""
        )
        tensor_total = summary.get("tensor_count", len(report.get("tensors", {})))
        console.print(
            f"{tensor_total} tensors{shard_label} | "
            f"{_fmt_params(summary.get('total_params', 0))} params | "
            f"{report['bytes_read']:,} of {report['file_bytes']:,} bytes read "
            f"({summary.get('savings_pct', 0.0):.2f}% avoided)"
        )
        breakdown = summary.get("dtype_breakdown") or {}
        if breakdown:
            dtype_table = Table("Dtype", "Tensors", "Params", "Size")
            for dtype, info in breakdown.items():
                dtype_table.add_row(
                    dtype,
                    str(info["count"]),
                    _fmt_params(info["params"]),
                    _fmt_bytes(info["bytes"]),
                )
            console.print(dtype_table)
        mem = summary.get("estimated_memory_gib") or {}
        if mem:
            console.print(
                f"Est. memory: BF16/FP16 ~{mem['bf16_fp16_gib']:.2f} GiB | "
                f"INT8 ~{mem['int8_approx_gib']:.2f} GiB | "
                f"INT4 ~{mem['int4_approx_gib']:.2f} GiB | "
                f"FP32 AdamW train ~{mem['fp32_adamw_train_gib']:.2f} GiB"
            )
        if summary_only:
            return
        matched = report["tensors"]
        total_matched = report.get("matched_tensors", len(matched))
        auto_capped = False
        if not show_all and pattern is None and limit is None and len(matched) > 50:
            matched = dict(list(matched.items())[:20])
            auto_capped = True
        table = Table("Tensor", "Shape", "Dtype")
        for name, t in matched.items():
            table.add_row(_safe_text(name), str(t["shape"]), t["dtype"])
        console.print(table)
        if auto_capped:
            console.print(
                f"Showing 20 of {total_matched} tensors. Pass --all to list every tensor or --filter PATTERN."
            )
        elif limit is not None and len(matched) < total_matched:
            console.print(
                f"Showing {len(matched)} of {total_matched} matching tensors."
            )
        return

    console.print(_safe_text(str(report["scope"])))
    if "transfer" in report:
        tr = report["transfer"]
        console.print(
            f"Metadata read: {tr['bytes_read']:,} of {tr['file_bytes']:,} bytes "
            f"({tr['savings_pct']:.2f}% avoided)"
        )
    findings = report["findings"]
    if not findings:
        console.print("No issues found.")
        return
    table = Table("Severity", "Code", "Tensor", "Detail")
    table.columns[0].no_wrap = True
    table.columns[1].no_wrap = True
    for entry in findings:
        sev = str(entry.get("severity", "error"))
        table.add_row(
            sev,
            _safe_text(str(entry["code"])),
            _safe_text(str(entry["tensor"])),
            _safe_text(str(entry["detail"])),
        )
    console.print(table)


def _wants_json(argv: list[str]) -> bool:
    for token in argv:
        if token == "--":
            break
        if token == "--json":
            return True
    return False


class _TxrayParser(argparse.ArgumentParser):
    _json_mode: bool = False

    def error(self, message: str) -> NoReturn:
        if self._json_mode:
            print(json.dumps({"status": "error", "error": message}, ensure_ascii=True))
            raise SystemExit(2)
        super().error(message)


def _nonnegative_int(raw: str) -> int:
    value = int(raw)
    if value < 0:
        raise argparse.ArgumentTypeError("must be >= 0")
    return value


def _positive_int(raw: str) -> int:
    value = int(raw)
    if value < 1:
        raise argparse.ArgumentTypeError("must be >= 1")
    return value


def _add_subparser(
    commands: Any, name: str, json_mode: bool, **kwargs: Any
) -> _TxrayParser:
    sub = commands.add_parser(name, **kwargs)
    assert isinstance(sub, _TxrayParser)
    sub._json_mode = json_mode
    return sub


def _build_parser(json_mode: bool = False) -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument(
        "--json",
        action="store_true",
        default=argparse.SUPPRESS,
        help="Emit machine-readable JSON output",
    )
    parser = _TxrayParser(
        prog="txray",
        description="Inspect Safetensors headers, check LoRA compatibility, and verify merges.",
        parents=[common],
    )
    parser._json_mode = json_mode
    parser.add_argument("--version", action="version", version=f"txray {__version__}")
    commands = parser.add_subparsers(
        dest="cmd", required=True, parser_class=_TxrayParser
    )

    p_inspect = _add_subparser(
        commands,
        "inspect",
        json_mode,
        parents=[common],
        help="Read Safetensors headers from a file, directory, index, URL, or hf:org/repo",
    )
    p_inspect.add_argument("file")
    p_inspect.add_argument("--summary", action="store_true", help="Show summary only")
    p_inspect.add_argument("--all", action="store_true", help="List every tensor")
    p_inspect.add_argument("--filter", dest="pattern", help="Substring or glob filter")
    p_inspect.add_argument(
        "--limit", type=_nonnegative_int, help="Maximum tensor rows to display"
    )
    p_inspect.add_argument(
        "--workers", type=_positive_int, default=4, help="Remote shard workers"
    )

    p_diff = _add_subparser(
        commands,
        "diff",
        json_mode,
        parents=[common],
        help="Compare tensor names, shapes, and dtypes",
    )
    p_diff.add_argument("before")
    p_diff.add_argument("after")
    p_diff.add_argument(
        "--workers", type=_positive_int, default=4, help="Remote shard workers"
    )

    p_lora = _add_subparser(
        commands,
        "lora",
        json_mode,
        parents=[common],
        help="Check linear LoRA compatibility (auto-reads adapter_config.json if present)",
    )
    p_lora.add_argument("base")
    p_lora.add_argument("adapter")
    p_lora.add_argument(
        "--adapter-config",
        dest="adapter_config",
        help="Explicit path or URL to adapter_config.json",
    )
    p_lora.add_argument(
        "--strict", action="store_true", help="Exit 1 on warnings as well as errors"
    )
    p_lora.add_argument(
        "--workers", type=_positive_int, default=4, help="Remote shard workers"
    )

    p_merge = _add_subparser(
        commands,
        "merge",
        json_mode,
        parents=[common],
        help="Verify merged values in local single-file or sharded checkpoints",
    )
    p_merge.add_argument("base")
    p_merge.add_argument("adapter")
    p_merge.add_argument("merged")
    p_merge.add_argument(
        "--scale",
        type=float,
        help="Uniform alpha/rank override (auto-read from adapter_config.json when omitted)",
    )
    p_merge.add_argument("--rtol", type=float, help="Relative tolerance override")
    p_merge.add_argument("--atol", type=float, help="Absolute tolerance override")
    p_merge.add_argument(
        "--adapter-config",
        dest="adapter_config",
        help="Explicit path to adapter_config.json",
    )
    p_merge.add_argument(
        "--strict", action="store_true", help="Exit 1 on warnings as well as errors"
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    raw_argv = sys.argv[1:] if argv is None else argv
    json_mode = _wants_json(raw_argv)
    parser = _build_parser(json_mode=json_mode)
    args = parser.parse_args(raw_argv)
    machine = bool(getattr(args, "json", False)) or json_mode
    try:
        if args.cmd == "inspect":
            header = inspect(args.file, max_workers=args.workers)
            report: dict[str, Any] = {
                "status": "ok",
                **asdict(header),
                "summary": _header_summary(header),
            }
            render(
                report,
                machine,
                summary_only=args.summary,
                show_all=args.all,
                pattern=args.pattern,
                limit=args.limit,
            )
            return 0

        transfer: dict[str, int | float] | None = None
        if args.cmd == "diff":
            before = inspect(args.before, max_workers=args.workers)
            after = inspect(args.after, max_workers=args.workers)
            findings = diff(before, after)
            transfer = _transfer_stats(before, after)
            scope = "Structural differences only"
        elif args.cmd == "lora":
            base = inspect(args.base, max_workers=args.workers)
            adapter = inspect(args.adapter, max_workers=args.workers)
            cfg = (
                load_adapter_config(args.adapter_config)
                if args.adapter_config
                else discover_adapter_config(args.adapter)
            )
            findings = check_lora(base, adapter, config=cfg)
            transfer = _transfer_stats(base, adapter)
            scope = "Standard linear LoRA compatibility" + (
                " (with adapter_config.json)" if cfg is not None else " (shapes only)"
            )
        else:
            findings = verify_merge(
                args.base,
                args.adapter,
                args.merged,
                scale=args.scale,
                rtol=args.rtol,
                atol=args.atol,
                adapter_config=args.adapter_config,
            )
            scale_label = (
                f"scale {args.scale:g}" if args.scale is not None else "config scale"
            )
            scope = f"Local merge values at {scale_label}"

        has_errors = any(f.severity == "error" for f in findings)
        has_warnings = any(f.severity == "warning" for f in findings)
        if has_errors:
            status = "differences" if args.cmd == "diff" else "issues"
        elif has_warnings:
            status = "warnings"
        else:
            status = "ok"
        report = {
            "status": status,
            "scope": scope,
            "findings": [f.to_dict() for f in findings],
        }
        if transfer is not None:
            report["transfer"] = transfer
    except (
        ValueError,
        OSError,
        RuntimeError,
        ImportError,
        OverflowError,
        HTTPException,
    ) as exc:
        render({"status": "error", "error": str(exc)}, machine)
        return 2
    render(report, machine)
    if status in {"issues", "differences"}:
        return 1
    if status == "warnings" and bool(getattr(args, "strict", False)):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
