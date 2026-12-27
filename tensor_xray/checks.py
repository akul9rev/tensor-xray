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


def _matches_saved_module(name: str, module: str) -> bool:
    """Return True if tensor key `name` belongs to saved module `module` at dot boundaries."""
    if not module:
        return False
    clean = name.removeprefix("base_model.model.")
    return (
        clean == module
        or clean.startswith(f"{module}.")
        or f".{module}." in clean
        or clean.endswith(f".{module}")
    )


def _is_original_module_backup(name: str) -> bool:
    """Return True for PEFT ModulesToSaveWrapper frozen original_module backup keys."""
    return ".original_module." in name or name.startswith("original_module.")


def _resolve_saved_target(base: Header, name: str) -> str | None:
    """Map a PEFT saved module or trained bias key to a unique base tensor key."""
    clean = name.removeprefix("base_model.model.")
    candidates: set[str] = {name, clean}
    # PEFT wraps LoRA linear layers' original bias under `.base_layer.bias`.
    candidates.add(clean.replace(".base_layer.", "."))
    # Handle both `.modules_to_save.<adapter>.` and `.modules_to_save.` wrappers.
    candidates.add(re.sub(r"\.modules_to_save\.[^.]+\.", ".", clean))
    candidates.add(clean.replace(".modules_to_save.", "."))
    # Also handle combined `.modules_to_save.` + `.base_layer.`.
    candidates |= {item.replace(".base_layer.", ".") for item in candidates}
    matches = candidates.intersection(base.tensors)
    return matches.pop() if len(matches) == 1 else None


def _plan_merge(
    base: Header, adapter: Header, config: AdapterConfig | None = None
) -> tuple[
    dict[str, tuple[str, str]],
    dict[str, str],
    dict[str, list[str]],
    list[Finding],
]:
    pairs: dict[str, dict[str, str]] = {}
    copy_plan: dict[str, str] = {}
    copy_aliases: dict[str, list[str]] = {}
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
        if _is_original_module_backup(name):
            # Frozen PEFT original_module backup saved alongside trained modules_to_save.
            issues.append(
                Finding(
                    "modules_to_save_backup",
                    name,
                    "PEFT original_module backup tensor detected (frozen base copy, skipped in favor of trained copy)",
                    severity="warning",
                )
            )
            continue
        is_saved_module = ".modules_to_save." in name or (
            config is not None
            and any(_matches_saved_module(name, m) for m in config.modules_to_save if m)
        )
        is_trained_bias = (
            config is not None and config.bias != "none" and name.endswith(".bias")
        )
        if name.endswith(".lora_magnitude_vector"):
            issues.append(
                Finding(
                    "dora_unsupported",
                    name,
                    "DoRA magnitude vector detected; standard linear LoRA merge math does not apply",
                )
            )
        elif is_saved_module or is_trained_bias:
            code = "modules_to_save" if is_saved_module else "bias_override"
            label = (
                "modules_to_save tensor"
                if is_saved_module
                else f"trained bias tensor (bias={config.bias!r})"
                if config is not None
                else "trained bias tensor"
            )
            target = _resolve_saved_target(base, name)
            if target is None:
                issues.append(
                    Finding(
                        "target",
                        name,
                        f"Could not map {label} to a unique base checkpoint tensor",
                    )
                )
                continue
            src_info = adapter.tensors[name]
            dst_info = base.tensors[target]
            if src_info.shape != dst_info.shape or src_info.dtype != dst_info.dtype:
                issues.append(
                    Finding(
                        "layout",
                        target,
                        f"{label} {name!r} ({src_info.shape} {src_info.dtype}) does not match base ({dst_info.shape} {dst_info.dtype})",
                    )
                )
                continue
            if target in copy_plan:
                existing = copy_plan[target]
                is_wrapper_alias = (".modules_to_save." in name) != (
                    ".modules_to_save." in existing
                )
                if not is_wrapper_alias:
                    issues.append(
                        Finding(
                            "duplicate_target",
                            target,
                            f"Multiple saved tensors target {target!r}",
                        )
                    )
                    continue
                # PEFT emits both canonical (`head.bias`) and wrapper (`head.modules_to_save.bias`)
                # keys when combining modules_to_save with bias="all"; prefer the canonical key
                # and retain aliases so verify_merge checks consistency across both.
                if ".modules_to_save." in existing and ".modules_to_save." not in name:
                    copy_aliases.setdefault(target, []).append(existing)
                    copy_plan[target] = name
                else:
                    copy_aliases.setdefault(target, []).append(name)
                issues.append(
                    Finding(
                        code,
                        name,
                        f"Saved {label} alias maps to {target!r} (verified alongside primary copy during verify_merge)",
                        severity="warning",
                    )
                )
                continue
            copy_plan[target] = name
            issues.append(
                Finding(
                    code,
                    name,
                    f"Saved {label} maps to {target!r} (verified directly against adapter tensor during verify_merge)",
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

    expects_lora = config is not None and (
        bool(config.target_modules)
        or (config.peft_type or "").upper() == "LORA"
        or config.r is not None
    )
    if not pairs and (not copy_plan or expects_lora):
        issues.append(
            Finding(
                "no_pairs",
                "adapter",
                "No standard LoRA A/B matrices found in adapter"
                + (" despite LoRA configuration" if expects_lora else ""),
            )
        )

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
        if name in plan or name in copy_plan:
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
            for field_name, conflict_matches in config.pattern_conflicts(module):
                desc = ", ".join(f"{p!r}={v}" for p, v in conflict_matches)
                issues.append(
                    Finding(
                        "ambiguous_pattern",
                        name,
                        f"Overlapping {field_name} keys match with conflicting values ({desc}); PEFT save_pretrained() can reorder keys and change scaling. Use non-overlapping keys or pass --scale explicitly",
                        severity="warning",
                    )
                )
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

    # Check bidirectional per-layer target coverage when concrete target_modules/layers/exclude are known.
    if (
        config is not None
        and pairs
        and config.target_modules
        and config.target_modules != "all-linear"
    ):
        for key, info in sorted(base.tensors.items()):
            if not key.endswith(".weight") or info.dtype not in _FLOATING:
                continue
            if len(info.shape) != 2 or min(info.shape) == 0:
                continue
            if key in plan or key in copy_plan:
                continue
            module_name = key.removesuffix(".weight")
            if any(_matches_saved_module(key, m) for m in config.modules_to_save if m):
                continue
            cov = config.lora_coverage_status(module_name)
            if cov is True:
                issues.append(
                    Finding(
                        "missing_target_layer",
                        key,
                        "Layer matches adapter_config.json target_modules but has no saved LoRA A/B pair (set layers_to_transform/exclude_modules if intentional)",
                        severity="warning",
                    )
                )
            elif cov is None:
                issues.append(
                    Finding(
                        "inconclusive_coverage",
                        key,
                        "Cannot determine layer index to verify layers_to_transform coverage for this layer",
                        severity="warning",
                    )
                )

        # Report saved LoRA pairs that contradict target_modules, exclude_modules, or layers_to_transform.
        for key in sorted(plan):
            module_name = key.removesuffix(".weight")
            if config.is_excluded_module(module_name):
                issues.append(
                    Finding(
                        "unexpected_target_layer",
                        key,
                        "Adapter contains LoRA pair for a layer excluded by adapter_config.json exclude_modules",
                        severity="warning",
                    )
                )
            elif not config._matches_module_spec(config.target_modules, module_name):
                issues.append(
                    Finding(
                        "unexpected_target_layer",
                        key,
                        "Adapter contains LoRA pair that does not match adapter_config.json target_modules",
                        severity="warning",
                    )
                )
            elif not config.is_exact_target_module(module_name):
                sel = config._layer_selected_status(module_name)
                if sel is False:
                    issues.append(
                        Finding(
                            "unexpected_target_layer",
                            key,
                            "Adapter contains LoRA pair outside adapter_config.json layers_to_transform selection",
                            severity="warning",
                        )
                    )
                elif sel is None:
                    issues.append(
                        Finding(
                            "inconclusive_coverage",
                            key,
                            "Cannot determine layer index to verify layers_to_transform selection for this saved LoRA pair",
                            severity="warning",
                        )
                    )

    # Verify adapter completeness when adapter_config.json declares modules_to_save or bias="all".
    if config is not None and base.tensors:
        for module in config.modules_to_save:
            if not module:
                continue
            expected_keys = sorted(
                k for k in base.tensors if _matches_saved_module(k, module)
            )
            if not expected_keys:
                issues.append(
                    Finding(
                        "missing_saved_module",
                        module,
                        f"modules_to_save entry {module!r} matched zero tensors in base checkpoint",
                        severity="warning",
                    )
                )
                continue
            for key in expected_keys:
                if key not in copy_plan:
                    issues.append(
                        Finding(
                            "incomplete_adapter",
                            key,
                            f"Expected saved modules_to_save tensor for {module!r} is missing from adapter",
                        )
                    )
        if config.bias == "all":
            expected_biases = sorted(k for k in base.tensors if k.endswith(".bias"))
            for key in expected_biases:
                if key not in copy_plan:
                    issues.append(
                        Finding(
                            "incomplete_adapter",
                            key,
                            "Expected trained bias tensor (adapter_config.json bias='all') is missing from adapter",
                        )
                    )
    return plan, copy_plan, copy_aliases, issues


def _plan(
    base: Header, adapter: Header, config: AdapterConfig | None = None
) -> tuple[dict[str, tuple[str, str]], list[Finding]]:
    plan, _, _, issues = _plan_merge(base, adapter, config=config)
    return plan, issues


def check_lora(
    base: Header, adapter: Header, *, config: AdapterConfig | None = None
) -> list[Finding]:
    """Validate structural LoRA compatibility, optionally using adapter_config.json."""
    return _plan(base, adapter, config=config)[1]
