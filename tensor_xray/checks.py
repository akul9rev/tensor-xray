"""Structural comparisons. No tensor values are read here."""

import re
from dataclasses import dataclass

from .header import Header


@dataclass(frozen=True)
class Finding:
    code: str
    tensor: str
    detail: str


def diff(before: Header, after: Header):
    changes = []
    for name in sorted(before.tensors.keys() | after.tensors.keys()):
        old, new = before.tensors.get(name), after.tensors.get(name)
        if old != new:
            code = "added" if old is None else "removed" if new is None else "changed"
            changes.append(Finding(code, name, f"{old} -> {new}"))
    return changes


def _plan(base, adapter):
    pairs = {}
    issues = []
    plan = {}
    for name in sorted(adapter.tensors):
        match = re.fullmatch(r"(.+)\.lora_([AB])\.weight", name)
        if not match:
            issues.append(
                Finding(
                    "unsupported", name, "Expected standard linear LoRA A/B weights"
                )
            )
            continue
        pairs.setdefault(match[1], {})[match[2]] = name
    if not pairs:
        issues.append(Finding("no_pairs", "adapter", "No standard LoRA matrices found"))
    for module, pair in pairs.items():
        if len(pair) != 2:
            issues.append(Finding("incomplete", module, "Both A and B are required"))
            continue
        targets = {
            m + ".weight" for m in (module, module.removeprefix("base_model.model."))
        }
        matches = targets.intersection(base.tensors)
        if len(matches) != 1:
            issues.append(
                Finding(
                    "target", module, f"Expected one base weight, got {len(matches)}"
                )
            )
            continue
        name = matches.pop()
        a, b = (adapter.tensors[pair[k]] for k in "AB")
        w = base.tensors[name]
        if any(t.dtype not in {"F16", "BF16", "F32", "F64"} for t in (a, b, w)):
            issues.append(
                Finding("dtype", name, "Only dense floating-point matrices supported")
            )
        elif (
            any(len(t.shape) != 2 or min(t.shape) == 0 for t in (a, b, w))
            or a.shape[0] != b.shape[1]
            or (b.shape[0], a.shape[1]) != w.shape
        ):
            issues.append(
                Finding("shape", name, f"B{b.shape} @ A{a.shape} must match W{w.shape}")
            )
        elif name in plan:
            issues.append(
                Finding("duplicate_target", name, "Multiple pairs target this weight")
            )
        else:
            plan[name] = (pair["A"], pair["B"])
    return plan, issues


def check_lora(base: Header, adapter: Header):
    return _plan(base, adapter)[1]
