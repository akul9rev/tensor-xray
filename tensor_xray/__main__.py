import argparse
import json
from dataclasses import asdict

from . import check_lora, diff, inspect, verify_merge


def render(report, machine):
    if machine:
        print(json.dumps(report, ensure_ascii=True))
        return
    try:
        from rich.console import Console
        from rich.table import Table
    except ImportError:
        print(json.dumps(report, indent=2))
        return
    console = Console(markup=False, highlight=False)
    state = report["status"]
    console.print(
        "Tensor X-Ray  /  " + state,
        style="bold " + ("green" if state == "ok" else "yellow"),
    )
    if "error" in report:
        console.print(ascii(report["error"]))
        return
    if "tensors" in report:
        console.print(
            f"{len(report['tensors'])} tensors | {report['bytes_read']:,} of {report['file_bytes']:,} bytes read"
        )
        table = Table("Tensor", "Shape", "Dtype")
        for name, t in report["tensors"].items():
            table.add_row(ascii(name)[1:-1], str(t["shape"]), t["dtype"])
        console.print(table)
    else:
        console.print(report["scope"])
        for entry in report["findings"]:
            console.print(entry["code"], ascii(entry["tensor"]), ascii(entry["detail"]))


def main():
    parser = argparse.ArgumentParser(prog="txray")
    commands = parser.add_subparsers(dest="cmd", required=True)
    for name, args, help_text in [
        (
            "inspect",
            ["file"],
            "Read Safetensors headers from a file or index (local or HTTP/S)",
        ),
        ("diff", ["before", "after"], "Compare names, shapes and dtypes"),
        ("lora", ["base", "adapter"], "Check linear LoRA shapes only"),
        ("merge", ["base", "adapter", "merged"], "Verify merged values in local files"),
    ]:
        sub = commands.add_parser(name, help=help_text)
        for arg in args:
            sub.add_argument(arg)
        sub.add_argument("--json", action="store_true")
        if name == "merge":
            sub.add_argument(
                "--scale", type=float, required=True, help="Uniform alpha/rank"
            )
    args = parser.parse_args()
    try:
        if args.cmd == "inspect":
            report = {"status": "ok", **asdict(inspect(args.file))}
        else:
            if args.cmd == "diff":
                findings = diff(inspect(args.before), inspect(args.after))
                scope = "Structural differences only"
            elif args.cmd == "lora":
                findings = check_lora(inspect(args.base), inspect(args.adapter))
                scope = "Standard linear LoRA shapes only"
            else:
                findings = verify_merge(
                    args.base, args.adapter, args.merged, scale=args.scale
                )
                scope = f"Local merge values at scale {args.scale}"
            report = {
                "status": ("differences" if args.cmd == "diff" else "issues")
                if findings
                else "ok",
                "scope": scope,
                "findings": [asdict(f) for f in findings],
            }
    except (ValueError, OSError, RuntimeError, ImportError, OverflowError) as exc:
        render({"status": "error", "error": str(exc)}, args.json)
        return 2
    render(report, args.json)
    return int(report["status"] != "ok")


if __name__ == "__main__":
    raise SystemExit(main())
