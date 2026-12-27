"""Optional PyTorch checks. Callers retain ownership of the model and optimizer."""

from __future__ import annotations

import math
from collections import OrderedDict
from collections.abc import Callable
from pathlib import Path
from typing import Any

from .checks import Finding, _plan_merge, diff
from .config import AdapterConfig, discover_adapter_config, load_adapter_config
from .header import inspect, is_index, is_url, resolve_source
from .index import read_local_weight_map


def _is_real_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _validate_tolerances(rtol: float | None, atol: float | None) -> None:
    for label, value in (("rtol", rtol), ("atol", atol)):
        if value is None:
            continue
        if not _is_real_number(value) or not math.isfinite(value) or value < 0:
            raise ValueError("Tolerances must be finite and nonnegative")


def _validate_scale(scale: float) -> float:
    if not _is_real_number(scale) or not math.isfinite(scale) or scale <= 0:
        raise ValueError("Supply a finite positive scale (alpha / rank)")
    return float(scale)


def dtype_default_tolerances(dtype: Any) -> tuple[float, float]:
    """Return sensible dtype-aware (rtol, atol) defaults for merged floating weights."""
    import torch

    if dtype == torch.float64:
        return (1e-12, 1e-12)
    if dtype == torch.float32:
        return (1e-5, 1e-6)
    if dtype == torch.float16:
        # ~2 ULP relative spacing in FP16 (eps = 9.7656e-4)
        return (2.0 * torch.finfo(torch.float16).eps, 1e-4)
    if dtype == torch.bfloat16:
        # ~2 ULP relative spacing in BF16 (eps = 7.8125e-3)
        return (2.0 * torch.finfo(torch.bfloat16).eps, 1e-3)
    return (1e-5, 1e-6)


def _safe_float(value: float) -> float | None:
    return value if math.isfinite(value) else None


def _stable_norm(tensor: Any) -> float:
    """Overflow-safe Euclidean norm (scales by max absolute entry in float64)."""
    import torch

    if tensor.numel() == 0:
        return 0.0
    t64 = tensor.to(torch.float64)
    peak = float(t64.abs().max().item())
    if peak == 0.0:
        return 0.0
    if not math.isfinite(peak):
        return float("inf")
    scaled = t64 / peak
    return float(peak * scaled.norm().item())


def _safe_round(value: float, digits: int = 4) -> float | None:
    return round(value, digits) if math.isfinite(value) else None


def _safe_sigfig(value: float) -> float | None:
    return float(f"{value:.4g}") if math.isfinite(value) else None


def _compute_diff_metrics(
    expected: Any,
    actual: Any,
    rtol: float,
    atol: float,
    base_weight: Any | None = None,
) -> dict[str, int | float | str | None]:
    import torch

    metrics: dict[str, int | float | str | None] = {}
    if not (expected.is_floating_point() or expected.is_complex()):
        mismatch = (actual != expected).sum().item()
        total = expected.numel()
        metrics["mismatched_pct"] = round(100.0 * mismatch / max(total, 1), 4)
        return metrics

    if expected.is_complex() or actual.is_complex():
        exp_c = expected.to(torch.complex128)
        act_c = actual.to(torch.complex128)
        abs_diff = (act_c - exp_c).abs()
        max_abs = float(abs_diff.max().item()) if abs_diff.numel() else 0.0
        denom = exp_c.abs().clamp_min(1e-12)
        max_rel = float((abs_diff / denom).max().item()) if abs_diff.numel() else 0.0
        tol = atol + rtol * exp_c.abs()
        mismatched = int((abs_diff > tol).sum().item()) if abs_diff.numel() else 0
        metrics["max_abs_diff"] = _safe_sigfig(max_abs)
        metrics["max_rel_diff"] = _safe_sigfig(max_rel)
        metrics["mismatched_pct"] = round(
            100.0 * mismatched / max(abs_diff.numel(), 1), 4
        )
        return metrics

    exp_f = expected.to(torch.float64)
    act_f = actual.to(torch.float64)
    abs_diff = (act_f - exp_f).abs()
    max_abs = float(abs_diff.max().item()) if abs_diff.numel() else 0.0
    denom = exp_f.abs().clamp_min(1e-12)
    max_rel = float((abs_diff / denom).max().item()) if abs_diff.numel() else 0.0
    tol = atol + rtol * exp_f.abs()
    mismatched = int((abs_diff > tol).sum().item()) if abs_diff.numel() else 0
    metrics["max_abs_diff"] = _safe_sigfig(max_abs)
    metrics["max_rel_diff"] = _safe_sigfig(max_rel)
    metrics["mismatched_pct"] = round(100.0 * mismatched / max(abs_diff.numel(), 1), 4)
    if expected.is_floating_point() and abs_diff.numel():
        eps = torch.finfo(expected.dtype).eps
        nonzero = exp_f.abs() > 0
        if nonzero.any().item():
            ulp = exp_f[nonzero].abs() * eps
            metrics["max_ulp"] = _safe_sigfig(
                float((abs_diff[nonzero] / ulp).max().item())
            )
    if base_weight is not None and abs_diff.numel():
        base_f = base_weight.detach().to(torch.float64)
        exp_delta = exp_f - base_f
        act_delta = act_f - base_f
        exp_delta_norm = _stable_norm(exp_delta)
        act_delta_norm = _stable_norm(act_delta)
        if exp_delta_norm > 0 and math.isfinite(exp_delta_norm):
            ratio = (
                act_delta_norm / exp_delta_norm
                if math.isfinite(act_delta_norm)
                else float("inf")
            )
            metrics["update_ratio"] = _safe_round(ratio, 4)
            if (
                act_delta_norm > 0
                and math.isfinite(act_delta_norm)
                and math.isfinite(exp_delta_norm)
            ):
                dot = float(
                    ((exp_delta / exp_delta_norm) * (act_delta / act_delta_norm))
                    .sum()
                    .item()
                )
                if math.isfinite(dot):
                    metrics["update_cosine"] = round(max(-1.0, min(1.0, dot)), 4)
            exp_changed = exp_delta != 0
            n_changed = int(exp_changed.sum().item())
            if n_changed > 0:
                n_lost = int((exp_changed & (act_delta == 0)).sum().item())
                if n_lost > 0:
                    metrics["lost_update_fraction"] = round(n_lost / n_changed, 4)
                n_rev = int(
                    (exp_changed & (act_delta != 0) & ((exp_delta * act_delta) < 0))
                    .sum()
                    .item()
                )
                if n_rev > 0:
                    metrics["reversed_update_fraction"] = round(n_rev / n_changed, 4)
                n_over = int(
                    (
                        exp_changed
                        & (act_delta != 0)
                        & ((exp_delta * act_delta) > 0)
                        & (act_delta.abs() > exp_delta.abs() * 1.25)
                    )
                    .sum()
                    .item()
                )
                if n_over > 0:
                    metrics["overapplied_update_fraction"] = round(
                        n_over / n_changed, 4
                    )
                n_under = int(
                    (
                        exp_changed
                        & (act_delta != 0)
                        & ((exp_delta * act_delta) > 0)
                        & (act_delta.abs() < exp_delta.abs() * 0.75)
                    )
                    .sum()
                    .item()
                )
                if n_under > 0:
                    metrics["underapplied_update_fraction"] = round(
                        n_under / n_changed, 4
                    )
            n_unexp = int(((exp_delta == 0) & (act_delta != 0)).sum().item())
            if n_unexp > 0:
                metrics["unexpected_update_fraction"] = round(
                    n_unexp / max(exp_delta.numel(), 1), 4
                )
    return metrics


def _format_metrics(metrics: dict[str, int | float | str | None]) -> str:
    parts = [f"{k}={v}" for k, v in metrics.items()]
    note = ""
    ratio = metrics.get("update_ratio")
    cosine = metrics.get("update_cosine")
    lost = metrics.get("lost_update_fraction")
    rev = metrics.get("reversed_update_fraction")
    over = metrics.get("overapplied_update_fraction")
    under = metrics.get("underapplied_update_fraction")
    unexp = metrics.get("unexpected_update_fraction")
    if isinstance(cosine, (int, float)) and cosine < 0.0:
        note = " (update direction reversed)"
    elif isinstance(cosine, (int, float)) and cosine < 0.85:
        note = " (update direction disagrees with adapter)"
    elif isinstance(ratio, (int, float)) and ratio < 0.05:
        note = " (merge appears skipped)"
    elif isinstance(ratio, (int, float)) and abs(ratio - 1.0) > 0.15:
        note = " (check LoRA scale / rsLoRA)"
    elif isinstance(lost, (int, float)) and lost > 0.0:
        note = " (partial update missing)"
    elif isinstance(rev, (int, float)) and rev > 0.0:
        note = " (localized reversed update)"
    elif isinstance(over, (int, float)) and over > 0.0:
        note = " (localized overapplied update)"
    elif isinstance(under, (int, float)) and under > 0.0:
        note = " (localized underapplied update)"
    elif isinstance(unexp, (int, float)) and unexp > 0.0:
        note = " (unexpected update outside target)"
    return ", ".join(parts) + note


def _is_native_rounding(
    expected: Any,
    actual: Any,
    base_weight: Any,
    raw_delta_scaled: Any,
) -> bool:
    """Return True if a low-precision mismatch is bounded by native-dtype rounding."""
    import torch

    if expected.dtype not in {torch.float16, torch.bfloat16}:
        return False
    eps = torch.finfo(expected.dtype).eps
    exp_f = expected.to(torch.float32)
    act_f = actual.to(torch.float32)
    abs_diff = (act_f - exp_f).abs()
    # Higham summand error bound covers catastrophic cancellation in W + s*(B@A).
    operand_scale = base_weight.to(torch.float32).abs() + raw_delta_scaled.abs()
    bound = (
        4.0 * eps * operand_scale
        + 2.0 * eps * exp_f.abs()
        + torch.finfo(expected.dtype).tiny
    )
    return bool((abs_diff <= bound).all().item())


def _is_vanished_to_rounding(
    expected: Any,
    base_weight: Any,
    raw_delta_scaled: Any,
) -> bool:
    """Return True if an update erased in actual==base is within ~1 ULP rounding."""
    import torch

    if expected.dtype not in {torch.float16, torch.bfloat16}:
        return False
    eps = torch.finfo(expected.dtype).eps
    subnormal_step = float(
        torch.nextafter(
            torch.tensor(0.0, dtype=expected.dtype),
            torch.tensor(1.0, dtype=expected.dtype),
        ).item()
    )
    exp_f = expected.to(torch.float32)
    base_f = base_weight.to(torch.float32)
    abs_diff = (exp_f - base_f).abs()
    one_ulp = (base_f.abs() + raw_delta_scaled.abs()) * eps + subnormal_step
    return bool((abs_diff <= one_ulp).all().item()) and bool(
        (raw_delta_scaled.abs() <= one_ulp).all().item()
    )


def _is_lazy_tensor(tensor: Any) -> bool:
    import torch

    lazy_fn = getattr(getattr(torch.nn, "parameter", None), "is_lazy", None)
    return bool(lazy_fn(tensor)) if callable(lazy_fn) else False


def _compare(
    name: str,
    expected: Any,
    actual: Any,
    rtol: float,
    atol: float,
    *,
    base_weight: Any | None = None,
    raw_delta_factory: Callable[[], Any] | None = None,
    allow_rounding_warning: bool = False,
    respect_explicit_tol: bool = False,
) -> Finding | None:
    import torch

    if not isinstance(expected, torch.Tensor) or not isinstance(actual, torch.Tensor):
        if type(expected) is not type(actual):
            return Finding(
                "layout",
                name,
                f"State entry type differs from checkpoint (expected {type(expected).__name__}, got {type(actual).__name__})",
            )
        return Finding(
            "unsupported_state",
            name,
            f"Non-tensor state entry ({type(actual).__name__}) is not supported for numerical verification",
            severity="warning",
        )
    exp_lazy = _is_lazy_tensor(expected)
    act_lazy = _is_lazy_tensor(actual)
    if exp_lazy or act_lazy:
        if exp_lazy != act_lazy:
            return Finding(
                "uninitialized",
                name,
                "Uninitialized lazy parameter/buffer cannot be compared against a materialized tensor",
            )
        return Finding(
            "uninitialized",
            name,
            "Uninitialized lazy parameter/buffer has no shape or values yet",
            severity="warning",
        )
    if expected.is_nested or actual.is_nested:
        if expected.is_nested != actual.is_nested:
            return Finding(
                "layout",
                name,
                "Nested tensor structure differs from checkpoint",
            )
        return Finding(
            "unsupported_layout",
            name,
            "Nested tensors are not supported for numerical verification",
            severity="warning",
        )
    if expected.shape != actual.shape or expected.dtype != actual.dtype:
        return Finding(
            "layout",
            name,
            f"Shape or dtype differs from checkpoint (expected {tuple(expected.shape)} {expected.dtype}, got {tuple(actual.shape)} {actual.dtype})",
        )
    if expected.layout != actual.layout:
        return Finding(
            "layout",
            name,
            f"Tensor layout differs from checkpoint (expected {expected.layout}, got {actual.layout})",
        )
    if actual.layout != torch.strided:
        return Finding(
            "unsupported_layout",
            name,
            f"Tensor layout {actual.layout} is not supported for numerical verification (only dense strided tensors are supported)",
            severity="warning",
        )
    if expected.is_quantized != actual.is_quantized:
        return Finding(
            "layout",
            name,
            "Quantized state differs from checkpoint",
        )
    if actual.is_quantized:
        return Finding(
            "unsupported_quantized",
            name,
            f"Quantized tensor dtype {actual.dtype} is not supported for numerical verification",
            severity="warning",
        )
    if actual.is_meta or expected.is_meta:
        return Finding("meta", name, "Tensor has no materialized values")
    expected = expected.detach().to(actual.device)
    actual_det = actual.detach()
    is_fp8 = expected.is_floating_point() and expected.element_size() == 1
    if is_fp8:
        fin_actual = torch.isfinite(actual_det.to(torch.float32)).all().item()
        fin_expected = torch.isfinite(expected.to(torch.float32)).all().item()
    else:
        fin_actual = torch.isfinite(actual_det).all().item()
        fin_expected = torch.isfinite(expected).all().item()
    if not fin_actual or not fin_expected:
        return Finding("nonfinite", name, "Found NaN or infinity")
    if base_weight is not None:
        base_dev = base_weight.detach().to(actual.device)
        if torch.equal(actual_det, expected):
            return None
        # Bypass the sensitive per-element delta/anomaly checks only when the caller
        # explicitly supplied BOTH non-zero tolerances (or called _compare directly).
        if not respect_explicit_tol:
            if not torch.equal(expected, base_dev) and torch.equal(
                actual_det, base_dev
            ):
                metrics = _compute_diff_metrics(
                    expected, actual_det, rtol, atol, base_weight=base_dev
                )
                if (
                    allow_rounding_warning
                    and raw_delta_factory is not None
                    and _is_vanished_to_rounding(
                        expected,
                        base_dev,
                        raw_delta_factory().to(actual.device),
                    )
                ):
                    return Finding(
                        "rounding",
                        name,
                        f"Weight equals base; small update is within native {expected.dtype} rounding bound ({_format_metrics(metrics)})",
                        severity="warning",
                        metrics=metrics,
                    )
                return Finding(
                    "values",
                    name,
                    f"Weight is identical to base despite representable update ({_format_metrics(metrics)})",
                    metrics=metrics,
                )
            # Compute independent delta buffers in float64 to avoid both FP32/FP64
            # input mutation and norm overflow on large finite weights.
            exp_f = expected.to(torch.float64)
            act_f = actual_det.to(torch.float64)
            base_f = base_dev.to(torch.float64)
            exp_delta = exp_f - base_f
            act_delta = act_f - base_f
            exp_norm = _stable_norm(exp_delta)
            act_norm = _stable_norm(act_delta)
            eps = (
                torch.finfo(expected.dtype).eps if expected.is_floating_point() else 0.0
            )
            subnormal_step = (
                float(
                    torch.nextafter(
                        torch.tensor(0.0, dtype=expected.dtype),
                        torch.tensor(1.0, dtype=expected.dtype),
                    ).item()
                )
                if expected.is_floating_point()
                else 0.0
            )
            exp_changed = exp_delta != 0
            act_changed = act_delta != 0
            lost_mask = exp_changed & ~act_changed
            reversed_mask = exp_changed & act_changed & ((exp_delta * act_delta) < 0)
            over_mask = (
                exp_changed
                & act_changed
                & ((exp_delta * act_delta) > 0)
                & (act_delta.abs() > exp_delta.abs() * 1.25)
            )
            under_mask = (
                exp_changed
                & act_changed
                & ((exp_delta * act_delta) > 0)
                & (act_delta.abs() < exp_delta.abs() * 0.75)
            )
            unexp_mask = ~exp_changed & act_changed
            anomaly_mask = (
                lost_mask | reversed_mask | over_mask | under_mask | unexp_mask
            )
            has_lost = bool(lost_mask.any().item())
            has_anomaly = bool(anomaly_mask.any().item())
            unexplained_anomaly = has_anomaly
            if has_anomaly and allow_rounding_warning:
                diff_abs = (exp_delta - act_delta).abs()
                if expected.dtype in {torch.float16, torch.bfloat16}:
                    if raw_delta_factory is not None:
                        raw_d = raw_delta_factory().to(actual.device).to(torch.float64)
                        one_ulp = (base_f.abs() + raw_d.abs()) * eps + subnormal_step
                        explainable = (
                            bool(raw_d.any().item())
                            and bool(
                                ((diff_abs <= one_ulp) | ~anomaly_mask).all().item()
                            )
                            and bool(
                                ((raw_d.abs() <= one_ulp) | ~lost_mask).all().item()
                            )
                        )
                        unexplained_anomaly = not explainable
                elif expected.is_floating_point():
                    # Allow tiny (~1.5 ULP) FP32/FP64 accumulation-order noise
                    # while still catching deliberate 2*eps missing/reversed/doubled errors.
                    acc_ulp = (
                        torch.maximum(base_f.abs(), exp_f.abs()) * (1.5 * eps)
                        + subnormal_step
                    )
                    unexplained_anomaly = not bool(
                        ((diff_abs <= acc_ulp) | ~anomaly_mask).all().item()
                    )
            del exp_f, act_f, base_f
            if exp_norm > 0 and math.isfinite(exp_norm):
                ratio = act_norm / exp_norm if math.isfinite(act_norm) else float("inf")
                cosine = (
                    float(
                        ((exp_delta / exp_norm) * (act_delta / act_norm)).sum().item()
                    )
                    if act_norm > 0 and math.isfinite(act_norm)
                    else 0.0
                )
                bad_delta = (
                    cosine < 0.85 or abs(ratio - 1.0) > 0.15 or unexplained_anomaly
                )
            elif exp_norm > 0:
                bad_delta = unexplained_anomaly
            else:
                bad_delta = act_norm > 0
            del exp_delta, act_delta
            if bad_delta:
                metrics = _compute_diff_metrics(
                    expected, actual_det, rtol, atol, base_weight=base_dev
                )
                if allow_rounding_warning and raw_delta_factory is not None:
                    raw_delta = raw_delta_factory().to(actual.device)
                    has_nonzero_raw = bool(raw_delta.any().item())
                    if (
                        has_nonzero_raw
                        and _is_vanished_to_rounding(expected, base_dev, raw_delta)
                        and _is_native_rounding(
                            expected, actual_det, base_dev, raw_delta
                        )
                    ):
                        return Finding(
                            "rounding",
                            name,
                            f"Small update differs within native {expected.dtype} rounding bound ({_format_metrics(metrics)})",
                            severity="warning",
                            metrics=metrics,
                        )
                if exp_norm == 0:
                    detail_msg = f"Unexpected change where expected update is zero ({_format_metrics(metrics)})"
                elif unexplained_anomaly and has_lost:
                    detail_msg = f"Partial or missing LoRA update detected ({_format_metrics(metrics)})"
                else:
                    detail_msg = f"Merged update disagrees with expected LoRA delta ({_format_metrics(metrics)})"
                return Finding("values", name, detail_msg, metrics=metrics)
    if is_fp8:
        equal = (
            torch.allclose(
                actual_det.to(torch.float32),
                expected.to(torch.float32),
                rtol=rtol,
                atol=atol,
            )
            if (rtol or atol)
            else torch.equal(actual_det.view(torch.uint8), expected.view(torch.uint8))
        )
    else:
        equal = (
            torch.allclose(actual_det, expected, rtol=rtol, atol=atol)
            if (rtol or atol)
            and (expected.is_floating_point() or expected.is_complex())
            else torch.equal(actual_det, expected)
        )
    if not equal:
        metrics = _compute_diff_metrics(
            expected.to(torch.float32) if is_fp8 else expected,
            actual_det.to(torch.float32) if is_fp8 else actual_det,
            rtol,
            atol,
            base_weight=base_weight.to(actual.device)
            if base_weight is not None
            else None,
        )
        if (
            allow_rounding_warning
            and base_weight is not None
            and raw_delta_factory is not None
            and _is_native_rounding(
                expected,
                actual.detach(),
                base_weight.to(actual.device),
                raw_delta_factory().to(actual.device),
            )
        ):
            return Finding(
                "rounding",
                name,
                f"Matches within native {expected.dtype} rounding bound ({_format_metrics(metrics)})",
                severity="warning",
                metrics=metrics,
            )
        return Finding(
            "values",
            name,
            f"Values disagree with expected tensor ({_format_metrics(metrics)})",
            metrics=metrics,
        )
    return None


def verify_load(
    model: Any,
    expected: dict[str, Any],
    optimizer: Any = None,
    *,
    tied: Any = (),
    rtol: float = 0.0,
    atol: float = 0.0,
) -> list[Finding]:
    """Audit a live PyTorch model and optimizer against an independent snapshot."""
    _validate_tolerances(rtol, atol)
    actual = model.state_dict(keep_vars=True)
    issues: list[Finding] = []
    for key in sorted(expected.keys() | actual.keys()):
        if key not in expected or key not in actual:
            issues.append(
                Finding(
                    "key",
                    key,
                    "Missing in checkpoint" if key in actual else "Missing in model",
                )
            )
        elif issue := _compare(key, expected[key], actual[key], rtol, atol):
            issues.append(issue)
    import torch

    params = dict(model.named_parameters(remove_duplicate=False))
    for a, b in tied:
        pa, pb = params.get(a), params.get(b)
        if pa is None or pa is not pb:
            extra = ""
            if pa is not None and pb is not None:
                if _is_lazy_tensor(pa) or _is_lazy_tensor(pb):
                    extra = " (uninitialized lazy parameter; cannot inspect shape or storage)"
                elif pa.is_meta or pb.is_meta:
                    extra = " (meta-device tensor; no materialized storage)"
                elif pa.is_nested or pb.is_nested:
                    extra = " (nested tensor; storage check unsupported)"
                elif pa.layout != torch.strided or pb.layout != torch.strided:
                    extra = " (non-strided layout; storage pointer unavailable)"
                elif (
                    pa.shape == pb.shape
                    and pa.numel() > 0
                    and pa.data_ptr() != 0
                    and pa.data_ptr() == pb.data_ptr()
                ):
                    extra = (
                        " (tensors share storage but are distinct Parameter objects)"
                    )
            issues.append(
                Finding(
                    "untied",
                    a,
                    f"Expected to share a Parameter with {b}{extra}",
                )
            )
    if optimizer is not None:
        live = {id(p) for p in params.values()}
        seen_in_groups: set[int] = set()
        for group_index, group in enumerate(optimizer.param_groups):
            for index, p in enumerate(group["params"]):
                pid = id(p)
                if pid not in live:
                    issues.append(
                        Finding(
                            "stale_optimizer",
                            f"group[{group_index}].params[{index}]",
                            "Parameter is absent from current model",
                        )
                    )
                elif pid in seen_in_groups:
                    issues.append(
                        Finding(
                            "duplicate_optimizer_param",
                            f"group[{group_index}].params[{index}]",
                            "Parameter appears multiple times in optimizer param_groups",
                        )
                    )
                else:
                    seen_in_groups.add(pid)
        state = getattr(optimizer, "state", None)
        if isinstance(state, dict):
            for index, param in enumerate(state.keys()):
                if id(param) not in live:
                    issues.append(
                        Finding(
                            "orphaned_optimizer_state",
                            f"state[{index}]",
                            "Optimizer state holds buffers for a parameter absent from current model",
                        )
                    )
    return issues


class _CheckpointReader:
    """Lazy tensor reader supporting single files and sharded indexes with bounded open handles."""

    def __init__(self, path: str | Path, *, max_open: int = 8) -> None:
        from safetensors import safe_open

        self._safe_open = safe_open
        self._max_open = max(1, max_open)
        self._handles: OrderedDict[Path, Any] = OrderedDict()
        resolved = resolve_source(path)
        self._path = Path(resolved)
        self._weight_map: dict[str, Path] | None = None
        self._single: Any = None
        if is_index(resolved):
            _, self._weight_map = read_local_weight_map(self._path)
        else:
            self._single = self._safe_open(str(self._path), framework="pt")

    def __enter__(self) -> _CheckpointReader:  # noqa: PYI034 - keep stdlib-only on Python 3.10
        return self

    def __exit__(self, *args: object) -> None:
        self._handles.clear()
        self._single = None

    def get_tensor(self, name: str) -> Any:
        if self._single is not None:
            return self._single.get_tensor(name)
        assert self._weight_map is not None
        shard = self._weight_map[name]
        handle = self._handles.get(shard)
        if handle is None:
            if len(self._handles) >= self._max_open:
                self._handles.popitem(last=False)
            handle = self._safe_open(str(shard), framework="pt")
            self._handles[shard] = handle
        else:
            self._handles.move_to_end(shard)
        return handle.get_tensor(name)


def _resolve_local_path(path: str | Path, label: str) -> str:
    text = str(path)
    if text.startswith("hf:") or is_url(text):
        raise ValueError(
            f"Merge verification requires local files or indexes ({label} is remote)"
        )
    resolved = resolve_source(path)
    if is_url(resolved):
        raise ValueError(
            f"Merge verification requires local files or indexes ({label} is remote)"
        )
    return resolved


def verify_merge(
    base: str | Path,
    adapter: str | Path,
    merged: str | Path,
    *,
    scale: float | None = None,
    rtol: float | None = None,
    atol: float | None = None,
    adapter_config: str | Path | AdapterConfig | None = None,
) -> list[Finding]:
    """Verify local single-file or sharded LoRA merge against base + scale * (B @ A)."""
    base_path = _resolve_local_path(base, "base")
    adapter_path = _resolve_local_path(adapter, "adapter")
    merged_path = _resolve_local_path(merged, "merged")
    if scale is not None:
        scale = _validate_scale(scale)
    _validate_tolerances(rtol, atol)

    config: AdapterConfig | None
    if isinstance(adapter_config, AdapterConfig):
        config = adapter_config
    elif adapter_config is not None:
        config = load_adapter_config(adapter_config)
    else:
        config = discover_adapter_config(adapter_path)

    if scale is None:
        if config is None:
            raise ValueError(
                "Supply a finite positive scale (alpha / rank), or place adapter_config.json beside the adapter"
            )
        has_pattern_scale = bool(config.rank_pattern and config.alpha_pattern)
        if (config.lora_alpha is None or config.r is None) and not has_pattern_scale:
            raise ValueError(
                "adapter_config.json lacks r/lora_alpha; supply an explicit scale"
            )

    try:
        from safetensors import SafetensorError
    except ImportError as exc:
        raise ImportError(
            'Numerical verification requires optional dependencies. Install them with: pip install "tensor-xray[verify]"'
        ) from exc

    try:
        return _verify_files(
            base_path,
            adapter_path,
            merged_path,
            scale,
            rtol,
            atol,
            config,
        )
    except SafetensorError as exc:
        raise ValueError(str(exc)) from exc


def _verify_files(
    base: str,
    adapter: str,
    merged: str,
    scale: float | None,
    rtol: float | None,
    atol: float | None,
    config: AdapterConfig | None,
) -> list[Finding]:
    original = inspect(base)
    adapter_hdr = inspect(adapter)
    plan, copy_plan, copy_aliases, raw_issues = _plan_merge(
        original, adapter_hdr, config=config
    )
    mapped_sources = set(copy_plan.values())
    issues: list[Finding] = []
    for item in raw_issues:
        # Suppress preflight-only notes for tensors verified directly (or backup copies).
        if item.code == "modules_to_save_backup":
            continue
        if item.code in {"modules_to_save", "bias_override"} and (
            item.tensor in mapped_sources or ".modules_to_save." in item.tensor
        ):
            continue
        # Explicit --scale disambiguates alpha_pattern conflicts.
        if (
            scale is not None
            and item.code == "ambiguous_pattern"
            and "alpha_pattern" in item.detail
        ):
            continue
        issues.append(item)
    for change in diff(original, inspect(merged)):
        if change.code == "added" and ".lora_" in change.tensor:
            change = Finding(
                change.code,
                change.tensor,
                f"{change.detail} (leftover unmerged LoRA tensor in merged checkpoint)",
            )
        issues.append(change)
    errors = [i for i in issues if i.severity == "error"]
    if errors:
        return issues

    per_layer_scale: dict[str, float] = {}
    for target_key, (a_key, _) in plan.items():
        actual_rank = adapter_hdr.tensors[a_key].shape[0]
        module_name = a_key.removesuffix(".lora_A.weight")
        cfg_scale = (
            config.scale_for(module_name, actual_rank=actual_rank)
            if config is not None
            else None
        )
        if scale is not None:
            per_layer_scale[target_key] = scale
            if (
                config is not None
                and cfg_scale is not None
                and not math.isclose(scale, cfg_scale, rel_tol=1e-6, abs_tol=1e-9)
            ):
                hint = (
                    " (use_rslora=true -> alpha / sqrt(r))" if config.use_rslora else ""
                )
                issues.append(
                    Finding(
                        "scale_mismatch",
                        target_key,
                        f"Explicit scale {scale:g} differs from adapter_config.json scale {cfg_scale:g}{hint}",
                        severity="warning",
                    )
                )
        else:
            if cfg_scale is None:
                raise ValueError(
                    f"Cannot determine LoRA scale for {target_key!r}; supply --scale explicitly"
                )
            per_layer_scale[target_key] = cfg_scale

    with (
        _CheckpointReader(base) as src,
        _CheckpointReader(adapter) as update,
        _CheckpointReader(merged) as out,
    ):
        issues.extend(
            _verify_values(
                original.tensors,
                plan,
                src.get_tensor,
                update.get_tensor,
                out.get_tensor,
                per_layer_scale
                if len(set(per_layer_scale.values())) > 1
                else next(iter(per_layer_scale.values()), 1.0),
                rtol,
                atol,
                fan_in_fan_out=bool(config.fan_in_fan_out) if config else False,
                copy_plan=copy_plan,
                copy_aliases=copy_aliases,
            )
        )
    return issues


def _verify_values(
    keys: Any,
    plan: dict[str, tuple[str, str]],
    source: Callable[[str], Any],
    update: Callable[[str], Any],
    output: Callable[[str], Any],
    scale: float | dict[str, float],
    rtol: float | None,
    atol: float | None,
    *,
    fan_in_fan_out: bool = False,
    copy_plan: dict[str, str] | None = None,
    copy_aliases: dict[str, list[str]] | None = None,
) -> list[Finding]:
    import torch

    issues: list[Finding] = []
    direct_copies = copy_plan or {}
    alias_map = copy_aliases or {}
    for key in sorted(keys):
        if key in direct_copies:
            expected = update(direct_copies[key])
            tol = (0.0 if rtol is None else rtol, 0.0 if atol is None else atol)
            for alias_key in alias_map.get(key, ()):
                if issue := _compare(
                    alias_key,
                    expected,
                    update(alias_key),
                    0.0,
                    0.0,
                    allow_rounding_warning=False,
                    respect_explicit_tol=False,
                ):
                    issues.append(
                        Finding(
                            "values",
                            key,
                            f"Adapter alias {alias_key!r} disagrees with primary saved tensor {direct_copies[key]!r} ({issue.detail})",
                        )
                    )
            if issue := _compare(
                key,
                expected,
                output(key),
                *tol,
                allow_rounding_warning=False,
                respect_explicit_tol=bool(rtol or atol),
            ):
                issues.append(issue)
            continue
        w = source(key)
        base_for_diag = None
        raw_delta_factory: Callable[[], Any] | None = None
        auto_tol = False
        if key in plan:
            a_key, b_key = plan[key]
            layer_scale = scale[key] if isinstance(scale, dict) else scale
            precision = torch.float64 if w.dtype == torch.float64 else torch.float32
            # Accumulate in-place to minimize peak per-layer RAM.
            delta = update(b_key).to(precision) @ update(a_key).to(precision)
            if fan_in_fan_out:
                delta = delta.t().contiguous()
            delta.mul_(layer_scale)
            auto_tol = rtol is None and atol is None
            explicit_both_nonzero = (
                rtol is not None and atol is not None and (rtol > 0 or atol > 0)
            )
            if auto_tol and w.dtype in {torch.float16, torch.bfloat16}:
                # Compute lazily only if a low-precision mismatch is actually hit.
                def _recompute_delta(
                    _a: str = a_key,
                    _b: str = b_key,
                    _s: float = layer_scale,
                    _p: Any = precision,
                ) -> Any:
                    d = update(_b).to(_p) @ update(_a).to(_p)
                    if fan_in_fan_out:
                        d = d.t().contiguous()
                    return d.mul_(_s)

                raw_delta_factory = _recompute_delta
            delta.add_(w.to(precision))
            expected = delta.to(w.dtype)
            del delta
            base_for_diag = w
            default_rtol, default_atol = dtype_default_tolerances(w.dtype)
            tol = (
                default_rtol if rtol is None else rtol,
                default_atol if atol is None else atol,
            )
        else:
            expected = w
            tol = (0.0, 0.0)
            explicit_both_nonzero = False
        if issue := _compare(
            key,
            expected,
            output(key),
            *tol,
            base_weight=base_for_diag,
            raw_delta_factory=raw_delta_factory,
            allow_rounding_warning=auto_tol,
            respect_explicit_tol=explicit_both_nonzero,
        ):
            issues.append(issue)
    return issues
