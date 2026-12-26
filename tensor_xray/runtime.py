"""Optional PyTorch checks. Callers retain ownership of the model and optimizer."""

import math

from .checks import Finding, _plan, diff
from .header import inspect, is_index


def _compare(name, expected, actual, rtol, atol):
    import torch

    if expected.shape != actual.shape or expected.dtype != actual.dtype:
        return Finding("layout", name, "Shape or dtype differs from checkpoint")
    if actual.is_meta or expected.is_meta:
        return Finding("meta", name, "Tensor has no materialized values")
    expected = expected.detach().to(actual.device)
    if (
        not torch.isfinite(actual).all().item()
        or not torch.isfinite(expected).all().item()
    ):
        return Finding("nonfinite", name, "Found NaN or infinity")
    equal = (
        torch.allclose(actual.detach(), expected, rtol=rtol, atol=atol)
        if (rtol or atol) and (expected.is_floating_point() or expected.is_complex())
        else torch.equal(actual.detach(), expected)
    )
    if not equal:
        return Finding("values", name, "Values disagree with expected tensor")


def verify_load(model, expected, optimizer=None, *, tied=(), rtol=0.0, atol=0.0):
    """Pass an independent snapshot, not a state_dict sharing live storage."""
    actual = model.state_dict()
    issues = []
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
    params = dict(model.named_parameters(remove_duplicate=False))
    for a, b in tied:
        if a not in params or params[a] is not params.get(b):
            issues.append(
                Finding("untied", a, f"Expected to share a Parameter with {b}")
            )
    if optimizer is not None:
        live = {id(p) for p in params.values()}
        for group_index, group in enumerate(optimizer.param_groups):
            for index, p in enumerate(group["params"]):
                if id(p) not in live:
                    issues.append(
                        Finding(
                            "stale_optimizer",
                            f"group[{group_index}].params[{index}]",
                            "Parameter is absent from current model",
                        )
                    )
    return issues


def verify_merge(base, adapter, merged, *, scale, rtol=1e-5, atol=1e-6):
    """Local standard linear LoRA, uniform scale. Check every tensor, including untouched ones."""
    from safetensors import SafetensorError

    if any(
        is_index(str(path)) or str(path).startswith(("http://", "https://"))
        for path in (base, adapter, merged)
    ):
        raise ValueError("Merge verification needs three local single files")
    try:
        return _verify_files(base, adapter, merged, scale, rtol, atol)
    except SafetensorError as exc:
        raise ValueError(str(exc)) from exc


def _verify_files(base, adapter, merged, scale, rtol, atol):
    import torch
    from safetensors import safe_open

    if not math.isfinite(scale) or scale <= 0:
        raise ValueError("Supply a finite positive scale (alpha / rank)")
    original = inspect(base)
    plan, issues = _plan(original, inspect(adapter))
    issues.extend(diff(original, inspect(merged)))
    if issues:
        return issues
    with (
        safe_open(str(base), framework="pt") as src,
        safe_open(str(adapter), framework="pt") as update,
        safe_open(str(merged), framework="pt") as out,
    ):
        for key in sorted(original.tensors):
            w = src.get_tensor(key)
            if key in plan:
                a, b = plan[key]
                precision = torch.float64 if w.dtype == torch.float64 else torch.float32
                delta = update.get_tensor(b).to(precision) @ update.get_tensor(a).to(
                    precision
                )
                w = (w.to(precision) + scale * delta).to(w.dtype)
            tol = (rtol, atol) if key in plan else (0.0, 0.0)
            if issue := _compare(key, w, out.get_tensor(key), *tol):
                issues.append(issue)
    return issues
