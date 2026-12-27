"""Structural comparisons and LoRA compatibility checks. No tensor values read."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import TYPE_CHECKING

from .header import Header

if TYPE_CHECKING:
    from .config import AdapterConfig

_FLOATING = {"F16", "BF16", "F32", "F64"}
_QUANT_SUFFIXES = (
    ".qweight",
    ".qzeros",
    ".quant_state",
    ".absmax",
    ".quant_map",
    ".weight_scale_inv",
    ".weight_packed",
)
_LORA_AB_RE = re.compile(r"(.+)\.lora_([AB])\.weight")
_NAMED_LORA_RE = re.compile(r"(.+)\.lora_([AB])\.([^.]+)\.weight")
_EMBED_LORA_RE = re.compile(r"(.+)\.lora_embedding_([AB])")
_DIFFUSERS_LORA_RE = re.compile(r"(.+)\.lora_(down|up)\.weight")


@dataclass(frozen=True)
class Finding:
    code: str
    tensor: str
    detail: str
    severity: str = "error"
    metrics: dict[str, int | float | str | None] | None = None

    def to_dict(self) -> dict[str, object]:
        data: dict[str, object] = {
            "code": self.code,
            "tensor": self.tensor,
            "detail": self.detail,
        }
        if self.severity != "error":
            data["severity"] = self.severity
        if self.metrics is not None:
            data["metrics"] = self.metrics
        return data


def diff(before: Header, after: Header) -> list[Finding]:
    changes: list[Finding] = []
    for name in sorted(before.tensors.keys() | after.tensors.keys()):
        old, new = before.tensors.get(name), after.tensors.get(name)
        if old != new:
            code = "added" if old is None else "removed" if new is None else "changed"
            changes.append(Finding(code, name, f"{old} -> {new}"))
    return changes


def _has_quantized_markers(base: Header) -> bool:
    return any(name.endswith(_QUANT_SUFFIXES) for name in base.tensors)


def _prefix_hint(base: Header, module: str) -> str:
    clean = module.removeprefix("base_model.model.")
    alt_candidates = {
        clean.removeprefix("model.") + ".weight",
        "model." + clean + ".weight",
    }
    found = alt_candidates.intersection(base.tensors)
    if found:
        sample = min(found)
        return f" (did you mean {sample!r}? Prefix mismatch detected)"
    if _has_quantized_markers(base):
        return " (quantized base checkpoint detected — dequantize before merging)"
    return ""


def _plan(
    base: Header, adapter: Header, config: AdapterConfig | None = None
) -> tuple[dict[str, tuple[str, str]], list[Finding]]:
    pairs: dict[str, dict[str, str]] = {}
    issues: list[Finding] = []
    plan: dict[str, tuple[str, str]] = {}
    fan_in_fan_out = bool(config.fan_in_fan_out) if config else False

    if config and config.use_dora:
        issues.append(
            Finding(
                "dora_unsupported",
                "adapter",
                "adapter_config.json sets use_dora=true; DoRA magnitude scaling is not supported for linear merge checks",
            )
        )

    for name in sorted(adapter.tensors):
        match = _LORA_AB_RE.fullmatch(name)
        if match:
            pairs.setdefault(match[1], {})[match[2]] = name
            continue
        clean_name = name.removeprefix("base_model.model.")
        is_saved_module = "modules_to_save" in name or (
            config is not None
            and any(
                clean_name in {f"{m}.weight", f"{m}.bias"}
                or clean_name.startswith(f"{m}.")
                or clean_name.endswith((f".{m}.weight", f".{m}.bias"))
                for m in config.modules_to_save
                if m
            )
        )
        if name.endswith(".lora_magnitude_vector"):
            issues.append(
                Finding(
                    "dora_unsupported",
                    name,
                    "DoRA magnitude vector detected; standard linear LoRA merge math does not apply",
                )
            )
        elif is_saved_module:
            issues.append(
                Finding(
                    "modules_to_save",
                    name,
                    "Non-LoRA saved module detected (modules_to_save); verify_merge checks linear LoRA A/B pairs only",
                    severity="warning",
                )
            )
        elif config is not None and config.bias != "none" and name.endswith(".bias"):
            issues.append(
                Finding(
                    "bias_unsupported",
                    name,
                    f"Trained bias tensor detected (adapter_config.json bias={config.bias!r}); Tensor X-Ray verifies linear LoRA A/B weights only",
                    severity="warning",
                )
            )
        elif _NAMED_LORA_RE.fullmatch(name):
            issues.append(
                Finding(
                    "named_adapter",
                    name,
                    "Named adapter key detected (e.g. .default.weight); save single adapter with PEFT save_pretrained()",
                )
            )
        elif _EMBED_LORA_RE.fullmatch(name):
            issues.append(
                Finding(
                    "embedding_lora",
                    name,
                    "Embedding LoRA matrix detected; only standard linear LoRA A/B weights are verified",
                    severity="warning",
                )
            )
        elif _DIFFUSERS_LORA_RE.fullmatch(name):
            issues.append(
                Finding(
                    "diffusers_format",
                    name,
                    "Diffusers/Kohya lora_down/lora_up format detected; only PEFT linear lora_A/lora_B weights are supported",
                )
            )
        else:
            issues.append(
                Finding(
                    "unsupported", name, "Expected standard linear LoRA A/B weights"
                )
            )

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
            hint = _prefix_hint(base, module) if not matches else ""
            issues.append(
                Finding(
                    "target",
                    module,
                    f"Expected one base weight, got {len(matches)}{hint}",
                )
            )
            continue
        name = matches.pop()
        a, b = (adapter.tensors[pair[k]] for k in "AB")
        w = base.tensors[name]
        if any(t.dtype not in _FLOATING for t in (a, b, w)):
            extra = (
                " (quantized base weight — dequantize to FP16/BF16 before merging)"
                if w.dtype not in _FLOATING
                else ""
            )
            issues.append(
                Finding(
                    "dtype",
                    name,
                    f"Only dense floating-point matrices supported (got W={w.dtype}, A={a.dtype}, B={b.dtype}){extra}",
                )
            )
            continue
        if any(len(t.shape) != 2 or min(t.shape) == 0 for t in (a, b, w)):
            issues.append(
                Finding(
                    "shape",
                    name,
                    f"Expected 2D non-empty matrices (got W{w.shape}, A{a.shape}, B{b.shape})",
                )
            )
            continue
        expected_w_shape = (
            (a.shape[1], b.shape[0]) if fan_in_fan_out else (b.shape[0], a.shape[1])
        )
        if a.shape[0] != b.shape[1] or expected_w_shape != w.shape:
            orient = " (fan_in_fan_out=true)" if fan_in_fan_out else ""
            issues.append(
                Finding(
                    "shape",
                    name,
                    f"B{b.shape} @ A{a.shape} must match W{w.shape}{orient}",
                )
            )
            continue
        if name in plan:
            issues.append(
                Finding("duplicate_target", name, "Multiple pairs target this weight")
            )
            continue
        plan[name] = (pair["A"], pair["B"])
        if len({a.dtype, b.dtype, w.dtype}) > 1:
            issues.append(
                Finding(
                    "mixed_dtype",
                    name,
                    f"Mixed dtypes (W={w.dtype}, A={a.dtype}, B={b.dtype}); merge will cast during accumulation",
                    severity="warning",
                )
            )
        if config is not None:
            expected_rank = config.expected_rank(module)
            if expected_rank is not None and a.shape[0] != expected_rank:
                issues.append(
                    Finding(
                        "rank_mismatch",
                        name,
                        f"adapter_config.json specifies rank {expected_rank}, but tensor has rank {a.shape[0]}",
                        severity="warning",
                    )
                )

    if config is not None and isinstance(config.target_modules, tuple) and pairs:
        for target in config.target_modules:
            if not any(config.matches_target(target, module) for module in pairs):
                issues.append(
                    Finding(
                        "missing_target_module",
                        target,
                        f"target_modules entry {target!r} matched zero saved LoRA pairs (possible silent PEFT skip)",
                        severity="warning",
                    )
                )
    return plan, issues


def check_lora(
    base: Header, adapter: Header, *, config: AdapterConfig | None = None
) -> list[Finding]:
    """Validate structural LoRA compatibility, optionally using adapter_config.json."""
    return _plan(base, adapter, config=config)[1]
